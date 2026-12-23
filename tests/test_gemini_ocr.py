import base64
from json import dumps
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from packguard.explainer import TemplateExplainer
from packguard.gemini_ocr import analyze_with_gemini, compare_with_gemini
from packguard.ocr_engine import PageOCRResult, wrap_text_layer
from packguard.ocr_comparison import compare_fields, prefer_gemini
from packguard.pipeline import AnalysisResult
from packguard.review import revise
from packguard.rule_engine import run_rules
from packguard.structurer import Field, StructuredPackage, structure_document


def test_text_layer_does_not_call_gemini(monkeypatch):
    def unexpected_post(*args, **kwargs):
        raise AssertionError("Text-only artwork must stay local")

    monkeypatch.setattr(httpx, "post", unexpected_post)
    result = compare_with_gemini({}, [wrap_text_layer("Ingredients")], "test-key")
    assert "raster PDF" in result["message"]


def test_gemini_transcription_is_separate_from_local_text(monkeypatch):
    def post(url, *, headers, json, timeout):
        assert url.endswith("/gemini-test:generateContent")
        assert headers["x-goog-api-key"] == "test-key"
        inline = json["contents"][0]["parts"][1]["inlineData"]
        assert inline["mimeType"] == "image/jpeg"
        jpeg = np.frombuffer(base64.b64decode(inline["data"]), np.uint8)
        assert cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape == (32, 48, 3)
        assert len(json["contents"][0]["parts"]) == 3
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"thought": True, "text": "internal"}, {"text": dumps({
                    "transcription": "Energy 120 kcal", "fields": {}, "nutrition": [],
                })}]},
            }],
        })

    monkeypatch.setenv("PACKGUARD_GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(httpx, "post", post)
    page = PageOCRResult(0, "ocr_fallback", [], label="back")
    image = np.zeros((32, 48, 3), dtype=np.uint8)

    front = PageOCRResult(0, "ocr_fallback", [], label="front")
    rotated = PageOCRResult(0, "ocr_fallback", [], label="back", frame=1)
    result = compare_with_gemini({"back": image, "front": image}, [page, rotated, front], "test-key")

    assert result == {"readings": [1, 2, 3], "model": "gemini-test", "text": "Energy 120 kcal",
                      "partial": False, "fields": {}, "nutrition": [], "claims": None,
                      "blank_production_fields": None}
    assert page.blocks == []


def test_gemini_reports_status_without_showing_provider_body(monkeypatch, caplog):
    response = httpx.Response(403, json={"error": {"message": "Your API key was reported as leaked: test-key"}})
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: response)
    page = PageOCRResult(0, "ocr_fallback", [], label="back")
    result = compare_with_gemini({"back": np.zeros((32, 48, 3), np.uint8)}, [page], "test-key")

    assert "HTTP 403" in result["message"]
    assert "Create a new Gemini API key" in result["message"]
    assert "test-key" not in result["message"] + caplog.text


@pytest.mark.parametrize("last_status", [200, 503])
def test_gemini_retries_503_at_most_twice(monkeypatch, last_status):
    statuses = iter([503, 503, last_status])
    pauses = []

    def post(*args, **kwargs):
        status = next(statuses)
        if status == 503:
            return httpx.Response(503, json={"error": {"message": "Unavailable"}})
        data = dumps({"transcription": "Tomato Puffs", "fields": {}, "nutrition": []})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": data}]}}]})

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("packguard.gemini_ocr.time.sleep", pauses.append)
    page = PageOCRResult(0, "ocr_fallback", [], label="back")
    result = compare_with_gemini({"back": np.zeros((32, 48, 3), np.uint8)}, [page], "test-key")

    assert len(pauses) == 2
    assert 1 <= pauses[0] <= 1.25 and 2 <= pauses[1] <= 2.25
    if last_status == 200:
        assert result["text"] == "Tomato Puffs"
    else:
        assert "temporarily unavailable after two retries" in result["message"]


def test_comparison_flags_only_dependent_checks_and_resolves_on_review():
    pkg = StructuredPackage(
        ingredients=Field(["Rice", "Salt"], 0.9, True, True),
        mfd=Field("12/08/2026", 0.9, True, True),
        use_by=Field("12/09/2026", 0.9, True, True),
        nutrition={"protein": {"per_100g": 8.0, "per_serve": 4.0, "printed": {
            "per_100g": "8.0", "per_serve": "4"}, "reliable": True}},
    )
    comparison = compare_fields(pkg, {
        "fields": {"mfd": "12-08-2026", "use_by": "12/07/2026", "ingredients": "Rice, Salt", "batch_number": "A101"},
        "nutrition": [
            {"nutrient": "protein", "column": "per_100g", "value": "8"},
            {"nutrient": "protein", "column": "per_serve", "value": "5"},
        ],
    })
    assert comparison["ingredients"]["status"] == "agree"
    assert comparison["batch_number"]["status"] == "gemini_only"
    assert comparison["mrp"]["status"] == "unreadable"
    assert comparison["nutrition.protein.per_100g"]["status"] == "agree"
    assert comparison["nutrition.protein.per_serve"]["status"] == "conflict"
    report = run_rules(pkg, ocr_comparison=comparison)
    findings = {finding.rule_id: finding for finding in report.findings}
    assert findings["R06"].status == "PASS"
    assert findings["R07"].kind == findings["C01"].kind == "ocr_comparison"
    assert findings["R02"].status == "PASS"
    original = AnalysisResult(pkg, report, {}, True, [], ["label.png"], ocr_comparison=comparison)
    reviewed, _ = revise(original, {"use_by": "12/09/2026", "nutrition.protein.per_serve": "5"},
                         "Checked original artwork", "unknown")
    assert reviewed.ocr_comparison["use_by"]["status"] == "reviewed"
    assert reviewed.ocr_comparison["batch_number"]["status"] == "gemini_only"
    assert original.ocr_comparison["use_by"]["status"] == "conflict"
    assert reviewed.pkg.nutrition["protein"]["per_serve"] == 5
    assert reviewed.pkg.nutrition["protein"]["per_100g"] == 8
    assert next(f for f in reviewed.report.findings if f.rule_id == "C01").status == "PASS"


def test_nutrition_amount_bases_cannot_agree_just_because_digits_match():
    pkg = StructuredPackage(nutrition={"protein": {"per_100g": 8.0, "reliable": True}})
    comparison = compare_fields(pkg, {"fields": {}, "nutrition": [
        {"nutrient": "protein", "column": "per_100ml", "value": "8"},
    ]})
    assert comparison["nutrition.protein.per_100g"]["status"] == "conflict"
    assert comparison["nutrition.protein.per_100ml"]["status"] == "gemini_only"


def test_gemini_is_preferred_without_promoting_unconfirmed_values():
    pkg = StructuredPackage(
        ingredients=Field(["Rie", "Salt"], 0.9, True, True),
        mfd=Field("12/08/2026", 0.9, True, True),
        nutrition={"protein": {
            "per_100g": 8.0, "printed": {"per_100g": "8"}, "reliable": True,
        }},
    )
    exact = StructuredPackage(use_by=Field("12/09/2026", 1.0, True, True))
    comparison = prefer_gemini(pkg, {
        "fields": {"ingredients": "Rice, Salt", "batch_number": "A101", "use_by": "12/07/2026"},
        "nutrition": [{"nutrient": "protein", "column": "per_100g", "value": "9"}],
    }, exact)
    assert pkg.ingredients.value == ["Rice", "Salt"]
    assert not pkg.ingredients.reliable
    assert pkg.batch_number.value == "A101"
    assert pkg.mfd.value == "12/08/2026"
    assert pkg.use_by.value == "12/09/2026"
    assert pkg.nutrition["protein"]["per_100g"] == 9
    assert comparison["mfd"]["source"] == "local_ocr"
    assert comparison["use_by"]["source"] == "text_layer"
    assert comparison["nutrition.protein.per_100g"]["source"] == "gemini"
    findings = {f.rule_id: f for f in run_rules(pkg, ocr_comparison=comparison).findings}
    assert findings["R02"].status == findings["R05"].status == "REVIEW"
    assert findings["R06"].status == findings["R07"].status == "PASS"


@pytest.mark.parametrize("preprint", [False, True])
def test_gemini_only_routes_raster_artwork_to_gemini_without_local_ocr(monkeypatch, preprint):
    def unexpected_engine():
        raise AssertionError("Gemini-only mode loaded RapidOCR")

    def post(url, *, headers, json, timeout):
        assert len(json["contents"][0]["parts"]) == 2
        payload = {
            "transcription": "Tomato Puffs\nIngredients: Rice, Salt\nBatch: A101",
            "fields": {
                "product_name": "Tomato Puffs", "ingredients": "Rice, Salt", "batch_number": "A101",
                "mfd": "18/06/2026", "use_by": "17/12/2026", "allergen_declaration": "May contain milk",
                "net_quantity": "40 g", "serving_size": "20 g", "servings_per_pack": "3",
            },
            "nutrition": [{"nutrient": "total_fat", "column": "per_100g", "value": "3", "unit": "g"}],
            "claims": ["No palm oil"],
            "blank_production_fields": ["mrp"],
        }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": dumps(payload)}]}}]})

    monkeypatch.setattr("packguard.ocr_engine.make_engine", unexpected_engine)
    monkeypatch.setattr(httpx, "post", post)
    sample = Path(__file__).parents[1] / "samples/puffs_back.jpeg"
    result = analyze_with_gemini([str(sample)], "test-key", TemplateExplainer(), "unknown", preprint=preprint)

    findings = {f.rule_id: f for f in result.report.findings}
    assert findings["R01"].status == findings["R02"].status == findings["R05"].status == "PASS"
    assert findings["R11"].status == findings["C01"].status == findings["C06"].status == "PASS"
    assert findings["R08"].status == ("PASS" if preprint else "REVIEW")
    assert findings["R08"].kind == ("production_field_reserved" if preprint else "blank_label")
    assert result.pkg.mrp.value is None
    assert result.pkg.nutrition["total_fat"]["confirmed_grams_per_100g"]
    assert result.ocr_comparison == {}
    assert [page.source for page in result.pages] == ["gemini"]
    assert findings["C09"].status == "REVIEW"
    assert "gives 2 servings" in findings["C09"].message
    corrected, _ = revise(result, {"servings_per_pack": "2"}, "Confirmed in artwork proof", "unknown")
    assert next(f.status for f in corrected.report.findings if f.rule_id == "C09") == "PASS"


def test_serving_count_accepts_equivalent_units_from_text_layer():
    lines = [("Net quantity: 0.04 kg", (0, 0, 140, 10)),
             ("Serving Size: 20 g", (0, 12, 140, 22)),
             ("No. of Servings: 2", (0, 24, 140, 34))]
    page = wrap_text_layer("", lines=lines)
    report = run_rules(structure_document([page.blocks]), from_ocr=False)
    finding = next(f for f in report.findings if f.rule_id == "C09")
    assert finding.status == "PASS"
    assert finding.evidence["calculated_servings"] == "2.00"
