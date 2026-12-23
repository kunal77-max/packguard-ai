"""
pdf_input.py
------------
Entry point for PDF/soft-copy packaging input.

Two possible sources for a given PDF page:
  1. A real, extractable text layer (e.g. exported directly from a design
     tool like Illustrator/InDesign/Figma as a "text PDF"). In this case
     we get 100% accurate text for free — no OCR needed.
  2. A flattened/rasterized page (e.g. exported as a scanned image, or a
     PDF produced by printing-to-PDF from a raster source). In this case
     there is no text layer to extract, so we fall back to rendering the
     page as an image and sending it through the OCR pipeline.

Strategy: try (1) first per page. If the extracted text is empty or far
below a reasonable length threshold, assume the page is image-only and
fall back to (2).

Dependencies: PyMuPDF (`pip install pymupdf`), which is imported as `fitz`.
"""

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # older installs
    import fitz
import numpy as np
from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# If extracted text length is below this, treat the page as "image-only"
# rather than trusting a near-empty/garbage text layer.
MIN_TEXT_LENGTH_THRESHOLD = 20

# DPI to render pages at when falling back to the image/OCR path.
# 300 is a safe default for small print (nutrition tables); push to 400+
# if testing shows OCR still missing fine print.
RENDER_DPI = 300


@dataclass
class PageResult:
    """Result for a single PDF page, regardless of which path produced it."""
    page_number: int
    source: str              # "text_layer" or "ocr_fallback"
    text: str = ""            # populated immediately if source == "text_layer"
    image: np.ndarray = None  # populated (as a BGR numpy array) if source == "ocr_fallback"
    lines: list = field(default_factory=list)  # text_layer only: [(text, (x0, y0, x1, y1)), ...]


@dataclass
class DocumentResult:
    pages: List[PageResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def extract_text_layer(page: "fitz.Page") -> str:
    """
    Attempt to extract a real text layer from a PDF page.

    Returns the extracted text (possibly empty string if none exists).
    """
    # "text" mode gives plain reading-order text; "blocks"/"dict" modes
    # are available later if we need bounding boxes for text-layer pages
    # too (useful for keeping front-of-pack vs. nutrition-table spatial
    # context consistent with the OCR path's output format).
    return page.get_text("text").strip()


def extract_text_layer_lines(page: "fitz.Page") -> list:
    """
    Text-layer lines WITH bounding boxes, in PDF points: [(text, (x0, y0, x1, y1)), ...].
    The structurer rebuilds nutrition-table rows from geometry, so the text-layer path must
    provide coordinates too (a table cell normally comes out as its own line).
    """
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(sp["text"].strip() for sp in line["spans"] if sp["text"].strip())
            if text:
                out.append((text, tuple(line["bbox"])))
    return out


def render_page_as_image(page: "fitz.Page", dpi: int = RENDER_DPI) -> np.ndarray:
    """
    Rasterize a PDF page to a BGR numpy image (OpenCV-compatible) for the
    OCR fallback path.
    """
    zoom = dpi / 72  # PDF default is 72 DPI
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

    # Convert RGB -> BGR for OpenCV convention
    if pix.n == 4:  # RGBA
        img = img[:, :, [2, 1, 0, 3]]
    else:  # RGB
        img = img[:, :, [2, 1, 0]]

    return img


def process_pdf(file_path: str) -> DocumentResult:
    """
    Process a packaging PDF page-by-page, choosing text-layer extraction
    or OCR-fallback rendering per page.

    TODO: for multi-page packaging PDFs (e.g. front on page 1, back on
    page 2), decide whether page order is assumed fixed or whether pages
    need to be classified (front/back) before being handed to the rule
    engine. Flagging this rather than assuming — depends on how manufacturers
    actually submit files.
    """
    doc = fitz.open(file_path)
    result = DocumentResult()

    for page_number in range(len(doc)):
        page = doc[page_number]
        text = extract_text_layer(page)

        if len(text) >= MIN_TEXT_LENGTH_THRESHOLD:
            result.pages.append(
                PageResult(page_number=page_number, source="text_layer", text=text,
                           lines=extract_text_layer_lines(page))
            )
        else:
            image = render_page_as_image(page)
            result.pages.append(
                PageResult(page_number=page_number, source="ocr_fallback", image=image)
            )

    doc.close()
    return result


# ---------------------------------------------------------------------------
# Image input (front.jpg / back.jpg uploads, not PDF)
# ---------------------------------------------------------------------------

def load_image_input(file_path: str) -> np.ndarray:
    """
    For direct image uploads (not PDF), load straight into a BGR numpy
    array so it enters the same pipeline shape as the OCR-fallback PDF path.
    """
    import cv2
    img = cv2.imread(file_path)
    if img is None:
        raise ValueError(f"Could not read image file: {file_path}")
    return img
