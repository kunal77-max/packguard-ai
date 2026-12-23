"""Explainer tests: deterministic text, and the LLM guardrails (using a fake model, no network)."""
import json
import pytest

from packguard.rule_engine import run_rules, Finding, PASS, FLAG, REVIEW
from packguard.explainer import (TemplateExplainer, LLMExplainer, explain_report, validate_llm_output,
                                 SYSTEM_PROMPT)
from tests.test_rule_engine import good_pkg, row
from packguard.structurer import Field


def protein_finding():
    p = good_pkg(); p.nutrition["protein"] = row(9.0)
    p.claims = [{"claim": "protein_g", "value": 15.0, "confidence": 0.9, "source": "front"}]
    return next(f for f in run_rules(p).findings if f.rule_id == "C03")


GOOD = json.dumps({"explanation": "The front claims 15 g protein while the table shows 9 g per 100 g.",
                   "recommendation": "Check the values before printing and make them agree."})


def test_template_covers_overview_protein_example():
    e = TemplateExplainer().explain(protein_finding())
    assert "15" in e.explanation and "9" in e.explanation and "before printing" in e.recommendation
    assert e.source == "template"


def test_only_non_pass_findings_are_explained_and_report_untouched():
    p = good_pkg(); p.batch_number = Field()
    rep = run_rules(p, from_ocr=False)
    before = [(f.rule_id, f.status, f.message) for f in rep.findings]
    ex = explain_report(rep)
    assert set(ex) == {"R05"}                                  # everything else is PASS
    assert [(f.rule_id, f.status, f.message) for f in rep.findings] == before
    assert ex["R05"].status == FLAG


def test_every_template_explanation_is_non_empty_and_has_no_legal_verdicts():
    from packguard.explainer import BANNED
    p = good_pkg()
    for fld in ("product_name", "ingredients", "fssai_numbers", "batch_number", "mfd", "use_by", "mrp", "net_quantity"):
        setattr(p, fld, Field())
    p.nutrition = {}; p.nutrition_checks = {}
    for e in explain_report(run_rules(p, from_ocr=False)).values():
        assert e.explanation and e.recommendation
        assert not BANNED.search(e.explanation + e.recommendation)


# ---- LLM guardrails
def test_valid_llm_output_is_used():
    e = LLMExplainer(lambda s, u: GOOD).explain(protein_finding())
    assert e.source == "llm" and "15 g" in e.explanation


def test_invented_number_falls_back_to_template():
    bad = json.dumps({"explanation": "The claim says 15 g but the table says 12 g.", "recommendation": "Fix it."})
    e = LLMExplainer(lambda s, u: bad).explain(protein_finding())
    assert e.source == "template_fallback" and "12" not in e.explanation


@pytest.mark.parametrize("phrase", ["This is illegal.", "The label is non-compliant.", "It violates the rules.", "Approved for print."])
def test_legal_verdict_language_rejected(phrase):
    bad = json.dumps({"explanation": phrase, "recommendation": "Check the values."})
    assert LLMExplainer(lambda s, u: bad).explain(protein_finding()).source == "template_fallback"


@pytest.mark.parametrize("raw", ["not json at all", "{}", json.dumps({"explanation": "x"}), json.dumps({"explanation": "", "recommendation": ""})])
def test_malformed_output_falls_back(raw):
    assert LLMExplainer(lambda s, u: raw).explain(protein_finding()).source == "template_fallback"


def test_api_error_falls_back():
    def boom(s, u): raise RuntimeError("network down")
    assert LLMExplainer(boom).explain(protein_finding()).source == "template_fallback"


def test_json_wrapped_in_text_is_accepted():
    assert validate_llm_output("Sure! " + GOOD + " Hope that helps.", protein_finding())


def test_model_sees_only_the_finding_and_cannot_change_status():
    seen = {}
    def spy(system, user):
        seen["system"], seen["user"] = system, json.loads(user)
        return GOOD
    f = protein_finding()
    e = LLMExplainer(spy).explain(f)
    assert set(seen["user"]) == {"rule_id", "title", "status", "message", "evidence"}   # nothing else leaves the engine
    assert e.status == f.status == REVIEW
    assert "Never change or dispute the status" in SYSTEM_PROMPT
