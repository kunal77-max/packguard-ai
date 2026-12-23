# Submission update

See SUBMISSION_GUIDE.md for changes, validation and current limitations. Current suite: 166 passing tests. The historical handoff below describes the supplied baseline; the deprecated startup handler has now been replaced. No claim of complete regulatory coverage or held-out OCR accuracy is made.

# PackGuard AI: handoff document

Read this first, then README.md. It says what the project is, how it is built, what has been decided, what is
verified, what is known to be weak, and what to do next. Do not rebuild anything that is listed under "Built".

## 1. What the project is
AI-assisted PRE-PRINT food packaging verification. Input: front/back images or a PDF proof (soft copy, not
photos of printed packs, though photos are supported). Output: a PASS / FLAG / REVIEW report with explanations,
as a web dashboard and a PDF report. It is decision support with a human in the loop, NOT a legal or regulatory
approval tool.

Pipeline: upload -> text-layer extraction or OCR -> structured fields -> deterministic rule engine -> AI/NLP
explanations (never final decisions) -> PDF report -> FastAPI dashboard.

Owner: Kunal, Computer Engineering student (VIT Pune). Academic use: an IEEE-format research paper and SRS /
UML diagrams are also required, so results must be measurable and reproducible.

## 2. Built (all working, 158 tests passing: `python -m pytest -q`)
| Module | Role |
| --- | --- |
| `packguard/pdf_input.py` | PDF/image loading; per page: text layer if present, else render for OCR |
| `packguard/preprocess.py` | Light preprocessing: colour kept, deskew only (grayscale + CLAHE LOST text on coloured panels) |
| `packguard/ocr_engine.py` | `RapidOCREngine` (DEFAULT), `PackagingOCR` (PaddleOCR, optional), `AutoEngine` (primary then fallback), `make_engine()`, `PageOCRResult`, `wrap_text_layer` |
| `packguard/ocr_escalation.py` | Extra OCR passes only when coverage is low or ingredients are missing on a back panel: zoomed tiles, WIDE zoom (x1.5 stretch for condensed fonts, text-only results), rotate 90 CW/CCW, tile de-duplication, sideways-page detection, `recover_nutrition_values` (re-reads the strip beside nutrient labels with no number), time budget |
| `packguard/structurer.py` | Blocks -> fields (`Field`: value, confidence, reliable, found, label_seen). Geometry-based nutrition rows, inline "label: value" segments, ingredients/allergen paragraphs, claims, product name, `read_coverage()` |
| `packguard/rule_engine.py` + `rules.yaml` | Deterministic checks. Statuses PASS/FLAG/REVIEW; overall NEEDS CORRECTION / NEEDS REVIEW / NO ISSUES DETECTED / COULD NOT READ RELIABLY. Findings carry `kind` (not_detected, blank_label). Rules R01.. (presence, dates, formats), A.. (allergens), C.. (claims vs ingredients, nutrition self-consistency) |
| `packguard/explainer.py` | TemplateExplainer (default, offline). Optional LLM explainer (anthropic). Explanations only, never decisions |
| `packguard/report.py` | reportlab PDF report |
| `packguard/pipeline.py` | `analyze(paths, ...) -> AnalysisResult` (pkg, report, explanations, pages...), `extract_pages`, 2200 px size cap, per-read timing log |
| `app/main.py`, `app/static/index.html` | FastAPI + plain HTML dashboard; OCR models preloaded at startup |
| `tools/diagnose.py` | Per-file diagnostic: fields table, coverage, findings, `debug_out/*_blocks.json`, overlay PNGs |
| `samples/` | Noice front/back photos, PowerFuel text PDF, `samples/crosscheck/` (4 synthetic labels x text + image PDFs, known answers) |
| `tests/` | 158 tests (`test_robustness.py` holds the regression tests for every bug listed in section 5) |

Run: `pip install -r requirements.txt`, then `uvicorn app.main:app --reload` (http://127.0.0.1:8000).
Diagnose: `python tools/diagnose.py FILE... [--engine auto|paddle|rapidocr] [--no-escalate] [--out debug_out]`.
Env vars: `PACKGUARD_OCR` (auto|rapidocr|paddle, default auto = RapidOCR first), `PACKGUARD_OCR_BUDGET` (s, 120),
`PACKGUARD_ESCALATE` (0 disables extra passes), `PACKGUARD_PRELOAD` (0 skips model preload), `PACKGUARD_MKLDNN`.

## 3. Decisions already made (do not reopen without a reason)
- Rule engine decides; AI only explains. Never let an LLM make the compliance call.
- Two PDF paths: text-layer extraction (exact) with OCR fallback per page.
- RapidOCR is the default engine. On the owner's Windows CPU, PaddleOCR 3.x took 25-170 s per photo and read
  worse; RapidOCR takes seconds. PaddleOCR stays optional.
- Absent field: FLAG on exact text-layer input, REVIEW when OCR was involved (it may just be unread).
- "Blank is not missing": batch/MFD/use-by/MRP are often inkjet-printed at packing, so a printed label with no value
  is REVIEW ("normal if applied at packing"), via `variable_data: true` in rules.yaml.
- COULD NOT READ RELIABLY when OCR was used and read coverage < 50%.
- Keep preprocessing light; input is mostly soft-copy PDFs.
- Stack: Python, PyMuPDF, OpenCV, RapidOCR, rapidfuzz, PyYAML, reportlab, FastAPI, pytest. Windows + VS Code, plain
  Python 3.12 (no venv).

## 4. Evidence so far

- SVVAD Protein Puffs nutrition update: the printed table has 12 rows. The parser preserves separate
  per-100-g, per-serving and %RDA cells, blank cells and the printed trans-fat bound (<0.10).
  The revised R03 requests fat-source confirmation for cholesterol. Confirming that the formulation
  has no animal-origin fat gives a row-completeness PASS. The fat arithmetic still requires REVIEW.
  General food, fat thresholds and the scope of this check are described in README.md.
  A separate consistency check compares saturated, monounsaturated and polyunsaturated fat with total
  fat when all four exact values are available. On this pack they sum to 12.45 g versus 8.79 g total.
  The annotated nutrition-only OCR fixture and regression tests are in tests/.

- SVVAD stamp and allergen update. The dashboard recovered the manufacturing date (18/06/26),
  expiry (17/12/26) and the facility declaration. The batch candidate and conflicting MRP readings
  require visual review. Ingredient consistency remains under review because the ingredients were
  only partially legible. The English Tesseract fallback used for this photo is optional (see README).
  Its search region is above the nutrition heading. Other layouts may still require a reviewer.
  The offset stamp matcher uses two calendar dates in the same column; see tests/test_stamp_panel.py.

- December title-extraction update: on the supplied Noice front/back pair, RapidOCR 1.4.4 returned
  DRYFRUIT DATE BITES in the API and exported report (14 PASS, 1 REVIEW for quantity). The title extractor
  groups adjacent aligned lines and sends competing prominent headings to R01 REVIEW when a single-word
  heading could be the brand. The following Noice numbers are from the earlier environment.
- Noice front+back photos: 13 PASS, 2 REVIEW (MFD, net weight low confidence), name "DRYFRUIT DATE BITES",
  ingredients and 9-10 nutrition rows read, claim "No palm oil" found. Runs in seconds with RapidOCR.
- PowerFuel text-layer PDF: 12 PASS, 1 FLAG, 3 REVIEW (expected).
- Cross-check labels (`samples/crosscheck`): text PDFs A and C = NO ISSUES, B = one REVIEW (claim "No added
  preservatives" vs "Preservative (211)", deliberate). Image versions are slightly weaker (see section 5).
- Owner's own `fudge_it.pdf` was NEVER seen by the assistant that built this: test it.

## 5. Bugs found and fixed (each has a regression test; do not reintroduce)
Vertical address line chosen as product name; label+value in one block not parsed; page-role gating skipped
nutrition/ingredients; grayscale+CLAHE destroyed text; batch number reading the next word ("Sodium (mg)") or a
date; several labels on one line leaking into each other; unreadable sideways pages polluting results; duplicate
lines from overlapping OCR tiles; wide-zoom turning "90g" into "606" (so wide pass is text-only); text-layer
nutrition rows kept as one string; "No ADDED preservatives" claim missed; toll-free 1800 numbers; "Pkd on:" label;
PDF overall box overflowing; Paddle crashes (grayscale into unwarping, oneDNN).

## 6. Known limitations / open issues
- Tiny single-digit nutrition values (e.g. cholesterol "8", "12") are not read in some image PDFs -> REVIEW.
- A text-layer PDF page with very little text is treated as possibly image-only and OCR'd, so deliberately
  missing fields can become REVIEW instead of FLAG (conservative by design; consider revisiting).
- A "|" separator misread as "1" can glue a phone number to the next token (phone then not detected).
- PaddleOCR-specific behaviour was only seen via the owner's reports (product name merged with tagline and brand
  text); the title-line heuristic (`_title_like`) was written against RapidOCR output.
- `@app.on_event("startup")` is deprecated in FastAPI: move to a lifespan handler. No favicon (harmless 404).
- Allergen / ingredient wording is matched by keyword lists; not exhaustive.

