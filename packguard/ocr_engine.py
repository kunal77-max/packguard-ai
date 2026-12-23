"""
ocr_engine.py
-------------
Wraps the OCR engines (RapidOCR by default, PaddleOCR optional) so both pipeline branches (PDF text-layer extraction and
OCR-fallback on images) produce the same output shape for the downstream
"structured information" stage to consume.

Default engine: rapidocr-onnxruntime (`pip install rapidocr-onnxruntime`): PP-OCR models run through onnxruntime,
bundled in the package (no download, no Paddle runtime). On the project's own test photos it took seconds per image
where PaddleOCR on CPU took 25-170 s, with better field results.
Optional engine: paddleocr + paddlepaddle. Choose with PACKGUARD_OCR=rapidocr|paddle|auto
(default auto: RapidOCR first; PaddleOCR only if RapidOCR is not installed or fails while reading).
"""

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from .structurer import Field
import numpy as np

log = logging.getLogger("packguard.ocr")



# ---------------------------------------------------------------------------
# Output shape (shared contract with the text-layer path)
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    text: str
    confidence: float
    # Bounding box as 4 corner points (x, y), in image pixel coordinates.
    # None for text that came from a PDF text layer rather than OCR, since
    # a real text layer gives logical position, not pixel boxes, unless we
    # later pull that from page.get_text("dict") in pdf_input.py.
    bbox: Tuple[Tuple[float, float], ...] = None


@dataclass
class PageOCRResult:
    page_number: int
    source: str  # "text_layer" or "ocr_fallback" — carried over from PageResult
    blocks: List[TextBlock]
    label: str = ""       # e.g. "Page 1 of fudge_it.pdf" (used in notes and by tools/diagnose.py)
    frame: int = 0        # 0 = the page as read; >0 = an extra reading of the same page (see ocr_escalation)
    frame_note: str = ""  # how that extra reading was made, e.g. "rotated 90° clockwise"
    seconds: float = 0.0  # wall-clock time the OCR engine took for this reading (0 for text-layer pages)

    front_title: Optional["Field"] = None  # title read with the original full front panel in view

    stamp_fields: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Convenience: all block text joined, reading order as returned."""
        return "\n".join(b.text for b in self.blocks)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class PackagingOCR:
    """
    Thin wrapper around PaddleOCR, configured for packaging text (mixed
    font sizes, dense nutrition tables, English by default).

    Instantiate once and reuse — PaddleOCR loads model weights on init,
    which is expensive to repeat per call.
    """

    def __init__(self, lang: str = "en", use_angle_cls: bool = True, enable_mkldnn: bool = None):
        """
        enable_mkldnn: oneDNN speed-up for CPU inference. Default OFF because Paddle 3.x on Windows
        crashes in it ("ConvertPirAttribute2RuntimeAttribute not support ..."). Plain CPU mode is a
        little slower but reliable. Set PACKGUARD_MKLDNN=1 (or pass True) to try the fast path.
        """
        import os
        from paddleocr import PaddleOCR   # lazy: the rest of the package works without PaddleOCR installed
        if enable_mkldnn is None:
            enable_mkldnn = os.environ.get("PACKGUARD_MKLDNN") == "1"

        # PaddleOCR 3.x: use_textline_orientation / .predict(). The page-orientation and page-unwarping
        # models are built for photographed paper documents; packaging artwork is flat (or a pouch they
        # cannot model), so they only add time and crash risk. Keep just the text-line classifier.
        v3_options = dict(use_textline_orientation=use_angle_cls, lang=lang,
                          use_doc_orientation_classify=False, use_doc_unwarping=False,
                          enable_mkldnn=enable_mkldnn)
        # Try the full option set, then drop optional ones one by one: 3.x raises ValueError/TypeError
        # for an option it does not know, and that must NOT silently send us down the 2.x path.
        for optional in ((), ("enable_mkldnn",), ("enable_mkldnn", "use_doc_orientation_classify", "use_doc_unwarping")):
            opts = {k: v for k, v in v3_options.items() if k not in optional}
            try:
                self._ocr = PaddleOCR(**opts)
                self._api = 3
                return
            except (TypeError, ValueError) as exc:
                last = exc
                if "use_textline_orientation" in str(exc):      # genuinely a 2.x install
                    break
        # PaddleOCR 2.x
        self._ocr = PaddleOCR(use_angle_cls=use_angle_cls, lang=lang, enable_mkldnn=enable_mkldnn)
        self._api = 2

    def run(self, image: np.ndarray, page_number: int = 0) -> PageOCRResult:
        """
        Run OCR on a single preprocessed image (BGR or grayscale numpy
        array). Returns a PageOCRResult with source="ocr_fallback".
        """
        image = ensure_bgr(image)       # PaddleOCR models expect 3 channels; preprocessing returns grayscale
        blocks = []
        if self._api == 3:
            # 3.x: list of result objects; each exposes rec_texts / rec_scores / rec_polys
            for res in self._ocr.predict(image):
                polys = res.get("rec_polys") if res.get("rec_polys") is not None else res.get("dt_polys", [])
                for text, conf, poly in zip(res["rec_texts"], res["rec_scores"], polys):
                    blocks.append(TextBlock(text=text, confidence=float(conf),
                                            bbox=tuple((float(x), float(y)) for x, y in poly)))
        else:
            # 2.x: list (per image) of [bbox, (text, confidence)] entries
            raw_result = self._ocr.ocr(image, cls=True)
            for line in raw_result[0] if raw_result and raw_result[0] else []:
                bbox, (text, confidence) = line
                blocks.append(TextBlock(text=text, confidence=confidence,
                                        bbox=tuple(tuple(point) for point in bbox)))

        return PageOCRResult(page_number=page_number, source="ocr_fallback", blocks=blocks)

    def run_from_text_layer(self, text: str, page_number: int = 0, lines: list = None) -> PageOCRResult:
        return wrap_text_layer(text, page_number, lines)


class RapidOCREngine:
    """Alternative backend with the same interface as PackagingOCR (see the module docstring)."""

    name = "rapidocr"

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR      # lazy: optional dependency
        self._ocr = RapidOCR()

    def run(self, image: np.ndarray, page_number: int = 0) -> PageOCRResult:
        result, _ = self._ocr(ensure_bgr(image))
        blocks = [TextBlock(text=t, confidence=float(c), bbox=tuple((float(x), float(y)) for x, y in box))
                  for box, t, c in (result or [])]
        return PageOCRResult(page_number=page_number, source="ocr_fallback", blocks=blocks)


class AutoEngine:
    """
    RapidOCR first (fast, no model download); if it is not installed or raises while reading, switch to PaddleOCR
    for the rest of the process. If PaddleOCR is not installed either, the original RapidOCR error is raised, so the
    cause stays visible.
    """

    name = "auto"

    def __init__(self, primary_factory=None, backup_factory=None):
        self._primary_factory = primary_factory or RapidOCREngine
        self._backup_factory = backup_factory or PackagingOCR
        self._engine = None
        self._using_backup = False
        try:
            self._engine = self._primary_factory()
        except Exception as exc:
            log.warning("Primary OCR engine could not start (%s: %s); trying the backup", type(exc).__name__, exc)
            self._switch(exc)

    def _switch(self, original: Exception):
        try:
            self._engine = self._backup_factory()
        except Exception as backup_exc:
            raise original from backup_exc
        self._using_backup = True
        log.warning("Using the backup OCR engine (PaddleOCR). Install rapidocr-onnxruntime for the faster default.")

    @property
    def active(self) -> str:
        return "paddle" if self._using_backup else "rapidocr"

    def run(self, image: np.ndarray, page_number: int = 0) -> PageOCRResult:
        try:
            return self._engine.run(image, page_number)
        except Exception as exc:
            if self._using_backup:
                raise
            log.warning("Primary OCR engine failed while reading (%s: %s); switching to the backup", type(exc).__name__, exc)
            self._switch(exc)
            return self._engine.run(image, page_number)


def make_engine(name: str = None):
    """OCR engine by name: 'paddle', 'rapidocr' or 'auto' (default; env PACKGUARD_OCR overrides the default)."""
    name = (name or os.environ.get("PACKGUARD_OCR") or "auto").strip().lower()
    if name == "paddle":
        return PackagingOCR()
    if name in ("rapid", "rapidocr"):
        return RapidOCREngine()
    if name == "auto":
        return AutoEngine()
    raise ValueError(f"Unknown OCR engine '{name}'. Use paddle, rapidocr or auto.")


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Grayscale (H, W) or single-channel (H, W, 1) or BGRA -> 3-channel BGR uint8."""
    import cv2
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def wrap_text_layer(text: str, page_number: int = 0, lines: list = None) -> PageOCRResult:
    """
    Wrap PDF text-layer output into the same PageOCRResult shape as OCR, so downstream code does
    not care where the text came from. `lines` = [(text, (x0, y0, x1, y1)), ...] gives each line
    a bounding box (needed to rebuild nutrition-table rows); confidence is 1.0 because this is
    exact extracted text, not a model prediction. No OCR engine needed.
    """
    if lines:
        blocks = [TextBlock(text=t, confidence=1.0, bbox=((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
                  for t, (x0, y0, x1, y1) in lines]
    else:
        blocks = [TextBlock(text=text, confidence=1.0, bbox=((0, 0), (1, 0), (1, 1), (0, 1)))]
    return PageOCRResult(page_number=page_number, source="text_layer", blocks=blocks)


# ---------------------------------------------------------------------------
# Pipeline glue — ties pdf_input.py + preprocess.py + this file together
# ---------------------------------------------------------------------------

def process_document(file_path: str, is_pdf: bool = True) -> List[PageOCRResult]:
    """
    End-to-end: load input -> branch per page on text-layer vs OCR-fallback
    -> preprocess (fallback path only) -> OCR (fallback path only) -> wrap
    text-layer pages into the same result shape.

    This is the function the "structured information" stage (point 5 in
    the project overview) should call.
    """
    from .pdf_input import process_pdf, load_image_input
    from .preprocess import preprocess_for_ocr

    engine = PackagingOCR()
    results: List[PageOCRResult] = []

    if is_pdf:
        doc_result = process_pdf(file_path)
        for page in doc_result.pages:
            if page.source == "text_layer":
                results.append(wrap_text_layer(page.text, page.page_number, page.lines))
            else:
                preprocessed = preprocess_for_ocr(page.image)
                results.append(engine.run(preprocessed, page.page_number))
    else:
        # Direct image upload (front.jpg / back.jpg), always goes through
        # preprocessing + OCR — no text layer possible.
        image = load_image_input(file_path)
        preprocessed = preprocess_for_ocr(image)
        results.append(engine.run(preprocessed, page_number=0))

    return results
