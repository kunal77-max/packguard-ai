"""
pipeline.py
-----------
One call from uploaded files to a finished verification: used by the web app and the CLI.

    result = analyze(["front.jpg", "back.jpg"])        # or ["label.pdf"]
    result.report, result.explanations, result.pkg

`engine` (OCR) is created lazily and only when an image / image-only PDF page needs it, so
text-layer PDFs work without PaddleOCR installed. Pass your own `engine` (anything with
.run(image, page_number) -> PageOCRResult) to test without OCR models.

Adaptive OCR: pages are read once; if the DOCUMENT then reads badly (few of the expected label fields
found), the badly-read pages are retried with extra passes (zoomed tiles, rotations) - see
ocr_escalation.py. Set PACKGUARD_ESCALATE=0 to disable.
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

from .structurer import structure_document, StructuredPackage, read_coverage
from .rule_engine import run_rules, VerificationReport, DEFAULT_RULES
from .explainer import explain_report, TemplateExplainer, Explanation
from .ocr_escalation import improve_page, sideways_share, SIDEWAYS_THRESHOLD, TARGET_COVERAGE

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PDF_EXT = {".pdf"}
MAX_PAGES = 12
DEFAULT_OCR_BUDGET_S = 120.0     # total time allowed for the EXTRA OCR passes of one analysis (env PACKGUARD_OCR_BUDGET)


@dataclass
class AnalysisResult:
    pkg: StructuredPackage
    report: VerificationReport
    explanations: dict
    from_ocr: bool
    page_sources: List[str]
    files: List[str]
    ocr_notes: List[str] = field(default_factory=list)
    pages: list = field(default_factory=list)          # the PageOCRResult list the fields were extracted from
    gemini_reading: Optional[dict] = None
    ocr_comparison: dict = field(default_factory=dict)
    preprint: bool = False


def _coverage(pages) -> float:
    """
    Fraction of the expected label fields that were read (0..1). A label with NO nutrition rows at all is
    capped just below the target: that table is the hardest thing to read (it needs horizontal text lines) and
    the most important, so its absence should trigger the extra passes even when every other field was read.
    """
    pkg = structure_document([p.blocks for p in pages])
    n, total, _ = read_coverage(pkg)
    score = n / total
    if not pkg.nutrition:
        score = min(score, TARGET_COVERAGE - 0.01)
    # a back panel whose ingredient list could not be read is just as worth another try: it is what the allergen and
    # claim checks depend on (the page can score 8/11 elsewhere and still hide this one field)
    if "back" in pkg.page_roles and not (pkg.ingredients.found and pkg.ingredients.reliable):
        score = min(score, TARGET_COVERAGE - 0.01)
    return score


MAX_OCR_SIDE = 2200      # px: a 4000 px phone photo costs ~4x the OCR time of a 2000 px one and reads no better

log = logging.getLogger("packguard.pipeline")


def _cap_size(img):
    import cv2
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= MAX_OCR_SIDE:
        return img
    f = MAX_OCR_SIDE / longest
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def _timed_read(engine, img, page_number, label):
    t0 = time.monotonic()
    res = engine.run(img, page_number)
    res.seconds = round(time.monotonic() - t0, 1)
    log.warning("OCR read of %s (%dx%d) took %.1f s, %d text blocks", label, img.shape[1], img.shape[0],
                res.seconds, len(res.blocks))
    return res


def extract_pages(paths: List[str], engine=None, notes: Optional[list] = None, escalate: Optional[bool] = None,
                  debug: Optional[dict] = None):
    """debug: optional dict that receives {"images": {page label: the image handed to the OCR engine}}."""
    from .pdf_input import process_pdf, load_image_input
    from .preprocess import preprocess_for_ocr
    from .ocr_engine import wrap_text_layer

    if escalate is None:
        escalate = os.environ.get("PACKGUARD_ESCALATE", "1") != "0"

    def get_engine():
        nonlocal engine
        if engine is None:
            from .ocr_engine import make_engine
            engine = make_engine()
        return engine

    pages, ocr_jobs = [], []          # ocr_jobs: (index into pages, preprocessed image, label)
    for path in paths:
        ext = os.path.splitext(path)[1].lower()
        name = os.path.basename(path)
        if ext in PDF_EXT:
            for pg in process_pdf(path).pages:
                label = f"Page {pg.page_number + 1} of {name}"
                if pg.source == "text_layer":
                    res = wrap_text_layer(pg.text, pg.page_number, pg.lines)
                    res.label = label
                    pages.append(res)
                else:
                    img = _cap_size(preprocess_for_ocr(pg.image))
                    res = _timed_read(get_engine(), img, pg.page_number, label)
                    res.label = label
                    pages.append(res)
                    ocr_jobs.append((len(pages) - 1, img, label))
                    if debug is not None:
                        debug.setdefault("images", {})[label] = img
        elif ext in IMAGE_EXT:
            img = _cap_size(preprocess_for_ocr(load_image_input(path)))
            res = _timed_read(get_engine(), img, 0, name)
            res.label = name
            pages.append(res)
            ocr_jobs.append((len(pages) - 1, img, name))
            if debug is not None:
                debug.setdefault("images", {})[name] = img
        else:
            raise ValueError(f"Unsupported file type: {ext or path}")
        if len(pages) > MAX_PAGES:
            raise ValueError(f"Too many pages (limit {MAX_PAGES}).")

    if escalate and ocr_jobs:
        from .paragraph_ocr import recover_declarations
        from .stamp import verify_stamp
        for idx, img, label in ocr_jobs:
            pages[idx].stamp_fields = verify_stamp(get_engine(), img, pages[idx])
            extra = recover_declarations(img, pages[idx].blocks)
            if extra:
                # Prefer the recovered section heading in a tie with a partial primary heading.
                pages[idx].blocks = extra + pages[idx].blocks
                if notes is not None:
                    notes.append(f"{label}: re-read small-print declarations using local English OCR.")

    if escalate and ocr_jobs and _coverage(pages) < TARGET_COVERAGE:
        # Prioritize back panels and keep sideways pages eligible even if their first read
        # lacked enough upright text to classify the panel.
        from .structurer import classify_page, extract_product_name, Blk
        from .ocr_engine import PageOCRResult
        roles = {i: classify_page([Blk(b) for b in pages[i].blocks if b.text.strip()]) for i, _, _ in ocr_jobs}
        jobs = [
            job for job in ocr_jobs
            if roles[job[0]] == "back" or sideways_share(pages[job[0]].blocks) >= SIDEWAYS_THRESHOLD
        ] or ocr_jobs
        try:
            budget = float(os.environ.get("PACKGUARD_OCR_BUDGET", DEFAULT_OCR_BUDGET_S))
        except ValueError:
            budget = DEFAULT_OCR_BUDGET_S
        deadline = time.monotonic() + budget
        # highest index first: a retried page may become several frames, which shifts later indices only
        for idx, img, label in sorted(jobs, key=lambda j: -j[0]):
            def goal(frames, idx=idx):
                src, no = pages[idx].source, pages[idx].page_number
                trial = pages[:idx] + [PageOCRResult(no, src, fr) for fr in frames] + pages[idx + 1:]
                return _coverage(trial)
            base = pages[idx]
            frames = improve_page(get_engine(), img, base, goal, notes=notes, label=label, deadline=deadline)
            # Tiles help recover small fields, but can cut a brand or heading in half.
            # Use the full front-panel layout for a title that was already legible.
            # If the upright frame was discarded as sideways, use the rotated reading.
            if roles[idx] == "front" and any(not frame.frame_note for frame in frames):
                title = extract_product_name([Blk(b) for b in base.blocks if b.text.strip()])
                if title.seen:
                    for frame in frames:
                        frame.front_title = title
            if base.stamp_fields and any(not frame.frame_note for frame in frames):
                frames[0].stamp_fields = base.stamp_fields
            pages[idx:idx + 1] = frames
            if _coverage(pages) >= TARGET_COVERAGE:
                break
    if escalate and ocr_jobs:
        from .ocr_escalation import recover_nutrition_values
        imgs = {label: img for _, img, label in ocr_jobs}
        for pg in pages:
            if pg.source == "text_layer" or pg.frame_note or pg.label not in imgs:
                continue                                  # (rotated frames would need the rotated image)
            pg.blocks, n = recover_nutrition_values(get_engine(), imgs[pg.label], pg.blocks, pg.page_number)
            if n and notes is not None:
                notes.append(f"{pg.label}: {n} nutrition value(s) that the first read missed were recovered by "
                             f"re-reading the table rows.")
    return pages


def analyze(paths: List[str], engine=None, explainer=None, rules_path: str = DEFAULT_RULES,
            escalate: Optional[bool] = None, debug: Optional[dict] = None,
            animal_fat: str = "unknown", preprint: bool = False) -> AnalysisResult:
    if not paths:
        raise ValueError("No files to analyze.")
    ocr_notes: List[str] = []
    pages = extract_pages(paths, engine, notes=ocr_notes, escalate=escalate, debug=debug)
    pkg = structure_document([p.blocks for p in pages], front_titles=[p.front_title for p in pages])
    panels = [p.stamp_fields for p in pages if p.stamp_fields]
    if len(panels) == 1:
        for name, reading in panels[0].items():
            setattr(pkg, name, reading)
    from_ocr = any(p.source != "text_layer" for p in pages)
    report = run_rules(pkg, rules_path=rules_path, from_ocr=from_ocr, animal_fat=animal_fat, preprint=preprint)
    report.notes = ocr_notes + report.notes
    explanations = explain_report(report, explainer or TemplateExplainer())
    return AnalysisResult(pkg, report, explanations, from_ocr, [p.source for p in pages],
                          [os.path.basename(p) for p in paths], ocr_notes, pages, preprint=preprint)
