# PackGuard AI submission build

This continues the supplied project. Existing extraction, rules and reports are preserved.

## Start on Windows (Python 3.12 recommended)
Extract the ZIP into a new folder. In that folder:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Subsequent launches can use START_WINDOWS.bat.
Use a single server worker. No API key is needed for default template explanations.
For development only, append --reload. For a presentation, omit reload.
Optional Tesseract fine-print recovery still needs a separately installed English Tesseract binary; see README.

## What changed
- Dashboard layout, image previews, responsive styling and keyboard focus treatment.
- Extracted-field editor with mandatory correction reason and deterministic rechecking.
- Immutable parent results, sequential correction history, timestamps and before/after states.
- Corrected PDFs record manual transcriptions. JSON export includes full structured fields, evidence and audit records.
- Source text and per-finding evidence are visible in the dashboard.
- Nutrition wording such as “not more than” stays an upper bound; it is not used as an exact amount.
- Lifespan startup replaces the deprecated event handler; shared OCR requests are serialized.
- Upload-list early-return and optional diagnostics-notes bugs fixed.
- Reproducible sample evaluation and additional regression tests.

## Five-minute demonstration
1. Upload samples/crosscheck/A_biscuit.pdf: show the no-issues result and nutrition columns.
2. Upload samples/crosscheck/B_juice.pdf: inspect the preservative claim warning.
3. Upload samples/powerfuel_bar.pdf: show a missing batch number FLAG.
4. Open “Inspect and correct extracted fields”. For demonstration, transcribe a batch value only if it is present in your actual proof. If using TEST123 as a simulated correction, explicitly say it is simulated; do not claim the sample contains it. Explain why rechecking differs from approving a label.
5. Enter a reason, rerun checks, export the revised PDF and JSON. Show before/after audit values.
6. Upload both puffs photos: show 12 nutrition rows, fat inconsistency, recovered allergens/dates and remaining uncertainty. Keep fat source Unknown unless the formulation has been verified.
7. Explain that a PASS is limited to the implemented check, not legal approval.

## Validation and results
See test-results.txt and browser-check.txt for actual validation logs.
Run `python tools/evaluate.py --out evaluation-new` to reproduce the sample run. The included evaluation/summary.json records versions and counts; per-case JSON records input SHA-256 hashes. These are 11 input cases from 7 designs, not 11 independent products. Timing is one run per case, excludes PDF generation, and is not a performance guarantee.

## Remaining limits
- Nutrition-cell and marketing-claim correction are not implemented. Supported textual fields can be corrected.
- No bounding-box overlay or PDF preview in the dashboard; original OCR text is exposed.
- Difficult ingredients, batch identifiers and price readings still need human review.
- Sparse text-PDF pages may invoke OCR and conservatively change missing-field FLAGs to REVIEW across the document.
- Reports and review histories are temporary, bounded to 50 retained entries, and expire on restart/eviction. Export before closing.
- Local academic demonstration only: no authenticated users, persistent database or multi-worker coordination.
- Regulatory checklist is partial. The cited compilation, effective dates, exemptions and category-specific rules require independent review. No legal certification claim is made.
- No independent held-out benchmark or general extraction-accuracy claim is available yet.
