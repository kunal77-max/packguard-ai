# PackGuard AI

**Submission build:** start with [SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md). Includes reviewer corrections, evidence exports, refreshed dashboard and reproducible sample evaluation.

Pre-print food packaging verification. Pipeline:

`pdf_input` -> `preprocess` -> `ocr_engine` (RapidOCR by default, PaddleOCR optional) -> `structurer` -> `rule_engine` (rules.yaml)
-> `explainer` (templates, optional validated LLM) -> `report` (PDF) -> `app` (web dashboard)

## Setup
    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run the dashboard
    uvicorn app.main:app --reload          # open http://127.0.0.1:8000

Upload front/back images or a PDF. PDFs with a real text layer are read exactly (no OCR needed).
Images and image-only PDFs need an OCR engine: `pip install rapidocr-onnxruntime` (default; models are bundled, no download). PaddleOCR (`pip install paddlepaddle paddleocr`) is an optional alternative, much slower on CPU.
Optional: `PACKGUARD_LLM=1` + `ANTHROPIC_API_KEY` (+ `pip install anthropic`) for LLM-worded explanations
(validated; falls back to templates).

## Small print and stamped values

To use Gemini OCR for raster artwork, set `GEMINI_API_KEY` in the server environment before starting FastAPI.
In PowerShell, enter the key at a masked prompt and launch from the same terminal.

```powershell
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Gemini API key' -AsSecureString)).Password
python -m uvicorn app.main:app
```

With a key configured, **Use Gemini OCR** is enabled by default in the dashboard. It sends artwork images
and raster PDF pages to Google. Checks use Gemini's extracted values for those pages. Turn it off to run
RapidOCR locally. Selectable PDF text is read directly. If Gemini is unavailable, the dashboard displays
the error and you can retry or switch to local OCR. Set `PACKGUARD_GEMINI_MODEL` to override the default
`gemini-3.5-flash-lite`.

For the optional English fine-print reader on Windows, install Tesseract OCR with English language data and restart PackGuard. The application looks for `tesseract.exe` on PATH and in the standard Program Files installation folder. For a custom installation, run the following in Command Prompt before launching the dashboard.

    set "PACKGUARD_TESSERACT=C:\path\to\tesseract.exe"

If the first read misses a declaration on a back panel, PackGuard can straighten and enlarge the region above a detected nutrition heading for a local second read. A facility warning is evidence of possible cross-contact. Ingredient consistency is checked separately. To disable this optional reader, set `PACKGUARD_TESSERACT=0`.

For offset two-column stamps, the dates can anchor the smaller value column to the printed labels. Conflicting or uncertain batch and price readings go to REVIEW. This also works with the existing RapidOCR installation.

## Which nutrients does R03 check?

The general Indian prepacked-food checklist follows FSSAI Labelling and Display Regulation 5(3)(b)(ii). It checks energy, protein, carbohydrate, total sugars, added sugars, total fat and sodium. Saturated fat and trans fat apply above 0.5% total fat in the final food. Cholesterol also requires fat of animal origin. Optional extra nutrients do not replace missing applicable amounts.

Use the dropdown beside the upload to record the fat source if you know the formulation. Leave it as Unknown otherwise. Missing conditional information gets a specific REVIEW. The app records a confirmed choice in the report. API clients may send the multipart field `animal_fat` with `unknown`, `present` or `absent`.

The threshold comparison uses a confidently read amount in grams per 100 g of product. A per-serving or per-100-ml number alone cannot establish a weight percentage. R03 covers nutrient amounts on ordinary foods. Special categories, exemptions, claim-specific declarations, serving and RDA requirements need separate assessment. A report with no detected panel asks the reviewer to check scope. C02 independently checks the printed arithmetic.

Source: https://fssai.gov.in/docs/food-law/regulations/Comp_Labelling_Display_Version_IX_04_12_2026.pdf (pp. 10–12).

## Tests / demos
    python -m pytest                       # 166 tests, no OCR models needed
    python demo.py                         # Noice sample from cached OCR -> report_noice.pdf
    python samples/make_powerfuel_pdf.py   # makes a text-layer PDF with deliberate label problems

## Layout
- `packguard/` pipeline code; `packguard/rules.yaml` = editable rules/word lists (validate against real regulations before real use)
- `app/` FastAPI backend + `app/static/index.html` front end
- `tests/` tests; `tests/fixtures/` cached OCR output of `samples/`
- Statuses: PASS (ok) / FLAG (required info missing) / REVIEW (inconsistency or unreadable text)

Automated checks only - not a legal or regulatory approval.

## When a result looks wrong: the diagnostic tool

```
python tools/diagnose.py path/to/artwork.pdf
python tools/diagnose.py front.jpg back.jpg --engine paddle     # force an engine
python tools/diagnose.py artwork.pdf --no-escalate              # one raw OCR pass only
```

It prints, per page, which source was used (text layer or OCR), how many text blocks were read, and a table of every
field (`OK` reliable, `LOW` doubtful, `LBL` label printed but no value, `---` nothing read), the read coverage and the
non-PASS findings. It also writes to `debug_out/`: every text block with its confidence and box
(`*_blocks.json`), an overlay image of those boxes (`*_overlay_N.png`) and the full result (`*_result.json`).
Send that folder when something is misread: it shows whether the cause is OCR (text missing or garbled) or
structuring (text read correctly but assigned to the wrong field).

Environment knobs: `PACKGUARD_OCR=paddle|rapidocr|auto` (default auto: RapidOCR, falling back to PaddleOCR if it is
not installed or fails), `PACKGUARD_OCR_BUDGET` (seconds allowed for the extra OCR passes, default 120), `PACKGUARD_MKLDNN=1`
(enable oneDNN; off by default because it crashes on some Windows CPUs).

## Cross-check samples

`samples/crosscheck/` has four synthetic labels with known correct answers (see the README.txt there), each as a
text-layer PDF and as an image-only `*_img.pdf`. Run `python tools/diagnose.py samples/crosscheck/B_juice.pdf` and
compare with the expectations. They are also used by `tests/test_robustness.py`.
