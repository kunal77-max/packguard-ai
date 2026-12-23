"""
app/main.py - PackGuard AI web app (FastAPI).

    uvicorn app.main:app --reload        ->  http://127.0.0.1:8000

POST /api/analyze   multipart files[] (images and/or a PDF) -> JSON result (+ id)
GET  /api/report/{id}.pdf                                   -> the PDF report
GET  /api/health

Design notes
  * The heavy OCR engine is created once, lazily, on the first image upload (text-layer PDFs never need it).
  * Uploads are validated (type, size, count), saved under random names, and deleted right after analysis.
  * Generated PDFs are kept in a temp folder; only the most recent MAX_KEPT are retained.
  * Set PACKGUARD_LLM=1 (and ANTHROPIC_API_KEY) for LLM-worded explanations; otherwise deterministic templates.
"""

from contextlib import asynccontextmanager
from dataclasses import asdict
from pydantic import BaseModel, Field as ValidatedField, ConfigDict
from packguard.review import EDITABLE, revise

import logging
import os
import time
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from typing import List, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from packguard.explainer import LLMExplainer, TemplateExplainer, anthropic_complete
from packguard.gemini_ocr import GeminiUnavailable, analyze_with_gemini
from packguard.pipeline import IMAGE_EXT, PDF_EXT, analyze
from packguard.report import build_pdf_report
from packguard.structurer import nutrition_columns

MAX_FILES = 4
MAX_BYTES = 15 * 1024 * 1024
MAX_KEPT = 50
ALLOWED = IMAGE_EXT | PDF_EXT
STATIC = os.path.join(os.path.dirname(__file__), "static")

log = logging.getLogger("packguard")
@asynccontextmanager
async def lifespan(app):
    _preload_ocr()
    yield

app = FastAPI(title="PackGuard AI", docs_url=None, redoc_url=None, lifespan=lifespan)


def _preload_ocr():
    """Load the OCR models in the background at server start, so the first upload does not pay for it
    (set PACKGUARD_PRELOAD=0 to skip, e.g. if you only check text-layer PDFs)."""
    if os.environ.get("PACKGUARD_PRELOAD", "1") == "0" or os.environ.get("GEMINI_API_KEY", "").strip():
        return

    def go():
        t0 = time.monotonic()
        try:
            get_engine()
            logging.getLogger("packguard.app").warning("OCR engine ready after %.1f s", time.monotonic() - t0)
        except Exception as exc:
            logging.getLogger("packguard.app").warning("OCR preload failed: %s", exc)
    threading.Thread(target=go, daemon=True).start()


@app.exception_handler(Exception)
async def unexpected_error(request, exc):
    """Never send the browser a bare 500: say what failed (the full traceback is in the server terminal)."""
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": f"Internal error ({type(exc).__name__}: {str(exc)[:200]}). "
                                   "The full details are in the terminal window running the server."}, status_code=500)

_work = tempfile.mkdtemp(prefix="packguard_")
_reports: "OrderedDict[str, str]" = OrderedDict()
_lock = threading.Lock()
_results = OrderedDict()
_analysis_lock = threading.Lock()
_engine = None
_engine_lock = threading.Lock()
_results = OrderedDict()
_analysis_lock = threading.Lock()


class OCRUnavailable(RuntimeError):
    pass


def get_engine():
    """Shared OCR engine (model loading is slow, so create it once)."""
    global _engine
    with _engine_lock:
        if _engine is None:
            try:
                from packguard.ocr_engine import make_engine
                _engine = make_engine()
            except Exception as exc:                     # not installed / models could not be downloaded
                raise OCRUnavailable(f"The OCR engine could not be started ({type(exc).__name__}). "
                                     "Install rapidocr-onnxruntime (pip install rapidocr-onnxruntime; see README), or upload a PDF that has a text layer.") from exc
        return _engine


def get_explainer():
    if os.environ.get("PACKGUARD_LLM") == "1":
        try:
            return LLMExplainer(anthropic_complete())
        except Exception:
            pass                                          # missing SDK/key -> deterministic explanations
    return TemplateExplainer()


class LazyEngine:
    """Passed to the pipeline so the OCR engine only starts if a page actually needs OCR."""
    def run(self, image, page_number=0):
        return get_engine().run(image, page_number)


def serialize(result, report_id: str) -> dict:
    pkg, rep = result.pkg, result.report
    return {
        "id": report_id,
        "fields": {name: asdict(getattr(pkg, name)) for name in EDITABLE},
        "evidence": [{"page": i + 1, "source": p.source, "text": "\n".join(b.text for b in p.blocks)} for i, p in enumerate(result.pages)],
        "gemini_reading": result.gemini_reading,
        "preprint": result.preprint,
        "ocr_comparison": result.ocr_comparison,
        "overall": rep.overall,
        "counts": rep.counts,
        "from_ocr": result.from_ocr,
        "files": result.files,
        "product_name": pkg.product_name.value if pkg.product_name.found else None,
        "findings": [{
            "rule_id": f.rule_id, "category": f.category, "title": f.title, "status": f.status, "message": f.message, "kind": f.kind, "evidence": f.evidence,
            "explanation": (result.explanations[f.rule_id].explanation if f.rule_id in result.explanations else None),
            "recommendation": (result.explanations[f.rule_id].recommendation if f.rule_id in result.explanations else None),
            "explanation_source": (result.explanations[f.rule_id].source if f.rule_id in result.explanations else None),
        } for f in rep.findings],
        "claims": pkg.claims,
        "nutrition": pkg.nutrition,
        "nutrition_columns": nutrition_columns(pkg.nutrition),
        "notes": rep.notes,
        "coverage": rep.coverage,
    }


def _remember(report_id: str, path: str):
    with _lock:
        _reports[report_id] = path
        while len(_reports) > MAX_KEPT:
            old_id, old = _reports.popitem(last=False)
            _results.pop(old_id, None)
            try:
                os.remove(old)
            except OSError:
                pass


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/features")
def features():
    return {"gemini_ocr": bool(os.environ.get("GEMINI_API_KEY", "").strip())}


@app.post("/api/analyze")
def analyze_upload(files: List[UploadFile] = File(...),
                   animal_fat: Literal["unknown", "present", "absent"] = Form("unknown"),
                   animal_fat_reference: str = Form("", max_length=250),
                   preprint: bool = Form(False),
                   gemini_ocr: bool = Form(False)):
    if not files or len(files) > MAX_FILES:
        raise HTTPException(400, f"Upload between 1 and {MAX_FILES} files.")
    job = tempfile.mkdtemp(dir=_work)
    try:
        paths = []
        for i, up in enumerate(files):
            ext = os.path.splitext(up.filename or "")[1].lower()
            if ext not in ALLOWED:
                raise HTTPException(400, f"Unsupported file type '{ext or up.filename}'. Use JPG, PNG, WEBP, TIFF or PDF.")
            data = up.file.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise HTTPException(413, f"{up.filename} is larger than {MAX_BYTES // (1024 * 1024)} MB.")
            if not data:
                raise HTTPException(400, f"{up.filename} is empty.")
            path = os.path.join(job, f"{i}{ext}")         # random-free, server-chosen name: never trust the client's
            with open(path, "wb") as fh:
                fh.write(data)
            paths.append(path)

        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() if gemini_ocr else ""
        if gemini_ocr and not gemini_key:
            raise HTTPException(503, "Gemini OCR requires GEMINI_API_KEY on the server.")
        try:
            if gemini_key:
                result = analyze_with_gemini(paths, gemini_key, get_explainer(), animal_fat, preprint=preprint)
            else:
                with _analysis_lock:
                    result = analyze(paths, engine=LazyEngine(), explainer=get_explainer(),
                                     animal_fat=animal_fat, preprint=preprint)
        except GeminiUnavailable as exc:
            raise HTTPException(502, str(exc))
        except OCRUnavailable as exc:
            raise HTTPException(503, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            log.exception("analysis failed")
            raise HTTPException(422, f"These files could not be read ({type(exc).__name__}: {str(exc)[:160]}). "
                                     "Try a clearer image or a different PDF.")
        result.files = [os.path.basename(u.filename or "file") for u in files]     # show the user's names, not ours
        reference = animal_fat_reference.strip()
        if animal_fat != "unknown" and reference:
            result.report.notes.append(f"Formulation reference supplied by the reviewer. {reference}")

        report_id = uuid.uuid4().hex
        pdf_path = os.path.join(_work, f"{report_id}.pdf")
        try:
            build_pdf_report(pdf_path, result.report, result.explanations, pkg=result.pkg,
                             sources=result.files, from_ocr=result.from_ocr)
            _remember(report_id, pdf_path)
            pdf_ok = True
        except Exception:                       # the findings are still valuable even if the PDF layout fails
            log.exception("PDF report generation failed")
            pdf_ok = False
        with _lock:
            _results[report_id] = (result, [], animal_fat)
            while len(_results) > MAX_KEPT:
                _results.popitem(last=False)
        out = serialize(result, report_id)
        out["audit"] = []
        out["animal_fat"] = animal_fat
        out["report_available"] = pdf_ok
        return JSONResponse(out)
    finally:
        shutil.rmtree(job, ignore_errors=True)            # uploads are never kept


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    changes: dict[str, str]
    reason: str = ValidatedField(min_length=3, max_length=500)


@app.post("/api/review/{report_id}")
def review_result(report_id: str, request: ReviewRequest):
    with _lock:
        saved = _results.get(report_id)
    if not saved:
        raise HTTPException(404, "Analysis expired. Upload the artwork again.")
    original, history, animal_fat = saved
    allowed = set(EDITABLE) | original.ocr_comparison.keys()
    if not request.changes or not request.changes.keys() <= allowed or any(len(v) > 4000 for v in request.changes.values()) or len(request.reason.strip()) < 3:
        raise HTTPException(400, "Provide changed fields and a short review reason (maximum 4000 characters per field).")
    try:
        result, audit = revise(original, request.changes, request.reason.strip(), animal_fat)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    new_id = uuid.uuid4().hex
    path = os.path.join(_work, new_id + ".pdf")
    build_pdf_report(path, result.report, result.explanations, pkg=result.pkg,
                     sources=result.files, from_ocr=result.from_ocr)
    _remember(new_id, path)
    with _lock:
        _results[new_id] = (result, history + audit, animal_fat)
        while len(_results) > MAX_KEPT:
            _results.popitem(last=False)
    out = serialize(result, new_id)
    out.update(audit=history + audit, parent_id=report_id, animal_fat=animal_fat, report_available=True)
    return out


@app.get("/api/report/{report_id}.pdf")
def get_report(report_id: str):
    path = _reports.get(report_id) if report_id.isalnum() else None
    if not path or not os.path.exists(path):
        raise HTTPException(404, "Report not found (reports are kept only for a short time). Run the analysis again.")
    return FileResponse(path, media_type="application/pdf", filename="packguard_report.pdf")


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
