"""Structuring + Rule Engine + Explainer + PDF report on the cached OCR output of the Noice sample
(no OCR models needed).  python demo.py            -> report_noice.pdf
Add --llm (needs `pip install anthropic` and ANTHROPIC_API_KEY) to let a model reword explanations (validated)."""
import json, os, sys
from types import SimpleNamespace as NS
from packguard.structurer import structure_document
from packguard.rule_engine import run_rules
from packguard.explainer import explain_report, TemplateExplainer, LLMExplainer, anthropic_complete
from packguard.report import build_pdf_report

load = lambda n: [NS(**d) for d in json.load(open(os.path.join("tests", "fixtures", f"{n}.json")))]
pkg = structure_document([load("noice_front"), load("noice_back")])
report = run_rules(pkg, from_ocr=True)
print(report.to_text())

explainer = LLMExplainer(anthropic_complete()) if "--llm" in sys.argv else TemplateExplainer()
explanations = explain_report(report, explainer)
out = build_pdf_report("report_noice.pdf", report, explanations, pkg=pkg,
                       sources=["noice_front.jpg", "noice_back.jpg"], from_ocr=True)
print(f"\nPDF report written: {out}")
