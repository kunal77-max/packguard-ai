"""End-to-end pipeline tests: a real text-layer PDF (no OCR needed) and an image with a fake OCR engine."""
import json, os, sys
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "samples"))
from make_powerfuel_pdf import build
from packguard.pipeline import analyze
from packguard.ocr_engine import PageOCRResult, TextBlock
from packguard.rule_engine import FLAG, REVIEW, PASS

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def by(r, rid):
    return next(f for f in r.report.findings if f.rule_id == rid)


@pytest.fixture(scope="module")
def pdf_result(tmp_path_factory):
    return analyze([build(str(tmp_path_factory.mktemp("pdf") / "bar.pdf"))])


def test_text_layer_pdf_needs_no_ocr(pdf_result):
    assert pdf_result.page_sources == ["text_layer", "text_layer"] and pdf_result.from_ocr is False


def test_overview_scenarios_detected_on_pdf(pdf_result):
    assert by(pdf_result, "R05").status == FLAG                     # batch number missing -> FLAG (exact text)
    assert by(pdf_result, "C03").status == REVIEW                   # 15 g claim vs 9 g table
    assert "15" in by(pdf_result, "C03").message and "9" in by(pdf_result, "C03").message
    assert by(pdf_result, "C04").status == REVIEW                   # "No added sugar" vs sugar in ingredients
    assert "Sugar" in by(pdf_result, "C04").message                 # original ingredient text, not normalised
    assert by(pdf_result, "C05").status == REVIEW                   # peanut + soy undeclared
    assert pdf_result.report.overall == "NEEDS CORRECTION"


def test_text_layer_values_are_exact(pdf_result):
    n = pdf_result.pkg.nutrition
    assert n["protein"]["per_100g"] == 9.0 and n["energy"]["per_100g"] == 400 and n["sodium"]["rda_pct"] == 1.5
    assert pdf_result.pkg.use_by.value == "10/02/2027" and pdf_result.pkg.mrp.value == 99.0
    assert all(r["reliable"] for r in n.values())


def test_batch_present_when_printed(tmp_path):
    r = analyze([build(str(tmp_path / "b.pdf"), batch=True)])
    assert by(r, "R05").status == PASS and r.pkg.batch_number.value == "PF2601A"


class FakeOCR:
    """Returns the cached OCR of the Noice photos, in upload order."""
    def __init__(self): self.calls = 0
    def run(self, image, page_number=0):
        if self.calls >= 2:                      # extra escalation passes: this engine has nothing more to give
            return PageOCRResult(page_number, "ocr_fallback", [])
        name = ["noice_front", "noice_back"][self.calls]; self.calls += 1
        d = json.load(open(os.path.join(FIX, name + ".json")))
        return PageOCRResult(page_number, "ocr_fallback",
                             [TextBlock(x["text"], x["confidence"], tuple(map(tuple, x["bbox"]))) for x in d])


def test_images_go_through_ocr_engine():
    base = os.path.join(os.path.dirname(__file__), "..", "samples")
    r = analyze([os.path.join(base, "noice_front.jpg"), os.path.join(base, "noice_back.jpg")], engine=FakeOCR())
    assert r.from_ocr and r.report.counts[FLAG] == 0 and r.report.overall == "NEEDS REVIEW"


def test_unsupported_and_empty_inputs_rejected(tmp_path):
    f = tmp_path / "x.txt"; f.write_text("hi")
    with pytest.raises(ValueError): analyze([str(f)])
    with pytest.raises(ValueError): analyze([])


def test_product_name_spans_stacked_title_lines(pdf_result):
    assert pdf_result.pkg.product_name.value == "PowerFuel Protein Bar"
