# PackGuard AI

**Check it before you print it.**

PackGuard AI is a pre-print food-packaging artwork review tool. It reads information from packaging artwork, structures key label fields, runs configurable checks, and produces an evidence-backed review with **PASS**, **FLAG**, or **REVIEW** findings.

> **Important:** PackGuard AI performs automated checks only. It does not provide legal or regulatory approval. A qualified person must review the final artwork and all findings.

<p align="center">
  <img src="docs/images/packguard-dashboard.webp" alt="PackGuard AI packaging inspection dashboard" width="100%">
</p>

## What it does

1. Upload food-packaging artwork as images or a PDF.
2. Extract printed text using a PDF text layer when available, or OCR when needed.
3. Structure extracted content into label fields, declarations, claims, and nutrition information.
4. Run configurable checks and show the evidence behind each finding.
5. Review or correct extracted fields, re-run the checks, and export a PDF report.

## Key capabilities

- **Multiple input formats:** JPG, JPEG, PNG, BMP, WEBP, TIFF and PDF.
- **PDF text extraction:** selectable text in PDFs can be read directly without OCR.
- **OCR pipeline:** RapidOCR is the default local OCR engine; optional OCR integrations are available.
- **Adaptive OCR:** additional OCR passes can be used when document coverage is low.
- **Structured label data:** extracts fields such as product name, dates, batch details, declarations, claims and nutrition values.
- **Rule-based verification:** checks are configured in `packguard/rules.yaml`.
- **Transparent outcomes:** findings are classified as `PASS`, `FLAG` or `REVIEW`.
- **Evidence and explanations:** findings include supporting evidence and reviewer guidance.
- **Manual review workflow:** reviewers can correct editable fields and record a reason before rechecking.
- **PDF export:** generate a report that can be shared for further review.
- **Optional AI services:** Gemini OCR and Anthropic-based wording are optional integrations; the standard workflow can use local OCR and deterministic explanations.

## Dashboard workflow

| Stage | What happens |
|---|---|
| 01 — Upload artwork | Add packaging images or a PDF. |
| 02 — Read label | Extract text and identify structured label information. |
| 03 — Review findings | Inspect evidence, correct fields where needed, and re-run checks. |
| 04 — Export report | Download the generated PDF report. |

## Architecture

The diagram below shows the main processing path and optional integrations.

<p align="center">
  <img src="docs/architecture.svg" alt="PackGuard AI system architecture" width="100%">
</p>

### Main components

| Component | Responsibility |
|---|---|
| `app/static/` | Browser-based upload and review dashboard. |
| `app/main.py` | FastAPI application, upload validation, API endpoints, review workflow and report delivery. |
| `packguard/pdf_input.py` | PDF input and text-layer handling. |
| `packguard/preprocess.py` | Image preparation before OCR. |
| `packguard/ocr_engine.py` | Local OCR engine integration. |
| `packguard/ocr_escalation.py` | Additional OCR passes when extraction coverage needs improvement. |
| `packguard/structurer.py` | Converts extracted text into structured packaging fields. |
| `packguard/rule_engine.py` | Runs configured checks and creates findings. |
| `packguard/rules.yaml` | Editable rule configuration. |
| `packguard/explainer.py` | Produces deterministic explanations, with optional LLM wording. |
| `packguard/report.py` | Builds downloadable PDF reports. |
| `packguard/review.py` | Applies reviewer corrections and maintains review audit information. |
| `packguard/gemini_ocr.py` | Optional Gemini OCR integration. |

## Technology stack

- **Language:** Python
- **Backend/API:** FastAPI, Uvicorn, Pydantic
- **OCR and image processing:** RapidOCR, OpenCV, NumPy
- **PDF processing:** PyMuPDF, ReportLab, pypdf
- **Text matching and configuration:** RapidFuzz, PyYAML
- **Frontend:** HTML, CSS and JavaScript
- **Testing:** Pytest, HTTPX

## Getting started

### Prerequisites

- Python 3.12 is recommended for the supplied Windows launcher.
- Git (if cloning the repository).
- Internet access may be needed when installing Python dependencies.

### 1. Clone the repository

```bash
git clone https://github.com/kunal77-max/packguard-ai.git
cd packguard-ai
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can call the environment's Python directly using `.venv\Scripts\python`.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
python -m uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

On Windows, after creating `.venv` and installing dependencies, you can also launch the app with:

```text
START_WINDOWS.bat
```

## Optional integrations

### Gemini OCR

Gemini OCR is optional. To use it, configure `GEMINI_API_KEY` in the environment where the FastAPI server is running. For example, in PowerShell:

```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
python -m uvicorn app.main:app --reload
```

Do not commit API keys or `.env` files. Keep credentials in environment variables or a local, untracked environment file.

### Anthropic-based explanations

The optional LLM wording path can be enabled with `PACKGUARD_LLM=1` and a valid `ANTHROPIC_API_KEY`, with the `anthropic` package installed. Otherwise, PackGuard AI uses deterministic template explanations.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Health check. |
| `GET` | `/api/features` | Reports availability of optional Gemini OCR. |
| `POST` | `/api/analyze` | Accepts artwork files and returns structured analysis results. |
| `POST` | `/api/review/{report_id}` | Applies reviewer corrections and re-runs verification. |
| `GET` | `/api/report/{report_id}.pdf` | Downloads the generated PDF report. |

The analysis endpoint accepts one or more supported artwork files (up to the application's configured upload limit). See `app/main.py` for request fields and validation rules.

## Run tests and demos

Run the automated test suite:

```bash
python -m pytest
```

The project's validation notes record **166 automated tests passing**. The tests use cached OCR fixtures where appropriate, so the full OCR models are not required for every test.

Run the sample demonstration:

```bash
python demo.py
```

For the detailed evaluation cases, timings, and limitations, see [`VALIDATION.md`](VALIDATION.md).

To inspect OCR and extraction behaviour for a particular file, use the diagnostic utility:

```bash
python tools/diagnose.py path/to/artwork.pdf
```

Additional diagnostic options and environment variables are documented in the existing project documentation and command help.

## Understanding the result statuses

| Status | Meaning |
|---|---|
| **PASS** | The configured check passed based on the available extracted information. |
| **FLAG** | A configured requirement appears to be missing or not satisfied. |
| **REVIEW** | The information is uncertain, unreadable, inconsistent, or needs human judgement. |

A `PASS` is not a certification of compliance. OCR can misread artwork, and the rules cover only the checks implemented in this project. Always verify the source artwork and applicable requirements.

## Evaluation and limitations

The repository includes sample artwork, evaluation outputs, screenshots, and automated tests. The current validation document describes **11 input cases from 7 designs**. These are development samples, not a statistically representative benchmark.

The reported test count and sample outcomes should not be interpreted as a measured regulatory-compliance accuracy. Some packaging categories, exemptions, claim-specific requirements, and context-dependent declarations may require additional checks or expert assessment. Low-confidence or missing information should be reviewed by a qualified person.

## Repository structure

```text
packguard-ai/
├── app/
│   ├── main.py
│   └── static/              # Web dashboard
├── packguard/               # OCR, structuring, rules and reporting pipeline
│   ├── rules.yaml
│   └── ...
├── samples/                 # Sample packaging artwork
├── evaluation/              # Evaluation outputs and dashboard screenshots
├── tests/                   # Automated tests and fixtures
├── tools/                   # Diagnostic and evaluation utilities
├── docs/
│   ├── architecture.svg
│   └── images/
│       └── packguard-dashboard.webp
├── requirements.txt
├── VALIDATION.md
└── README.md
```

## Future improvements

- Expand the rule library and maintain traceability to applicable source requirements.
- Improve OCR confidence handling for dense ingredient lists, tables and small print.
- Add more representative, independently reviewed evaluation datasets.
- Improve deployment, access control and secure handling of uploaded artwork.
- Add reviewer workflows and reporting features based on user feedback.

## Disclaimer

PackGuard AI is a software prototype for assisting packaging-artwork review. It is not a substitute for legal advice, regulatory review, laboratory testing, or approval by a qualified authority. Users are responsible for validating extracted information, checking current applicable requirements, and obtaining appropriate human review before printing or distributing packaging.
