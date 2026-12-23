import os
import pytest
from packguard.rule_engine import run_rules
from packguard.explainer import explain_report
from packguard.report import build_pdf_report
from packguard.structurer import Field
from tests.test_rule_engine import good_pkg, row


def make(tmp_path, pkg, **kw):
    rep = run_rules(pkg, **kw)
    out = build_pdf_report(str(tmp_path / "r.pdf"), rep, explain_report(rep), pkg=pkg, from_ocr=kw.get("from_ocr", True))
    return rep, out


def text_of(path):
    pypdf = pytest.importorskip("pypdf")
    return " ".join(pg.extract_text() for pg in pypdf.PdfReader(path).pages)


def test_clean_package_produces_pdf(tmp_path):
    rep, out = make(tmp_path, good_pkg())
    assert os.path.getsize(out) > 2000 and open(out, "rb").read(4) == b"%PDF"
    t = text_of(out)
    assert "NO ISSUES DETECTED" in t and "not a legal or regulatory approval" in t


def test_protein_mismatch_appears_with_recommendation(tmp_path):
    p = good_pkg(); p.nutrition["protein"] = row(9.0)
    p.claims = [{"claim": "protein_g", "value": 15.0, "confidence": 0.9, "source": "front"}]
    _, out = make(tmp_path, p)
    t = text_of(out)
    assert "NEEDS REVIEW" in t and "15" in t and "Recommended corrections" in t


def test_flagged_package_shows_needs_correction(tmp_path):
    p = good_pkg(); p.batch_number = Field()
    _, out = make(tmp_path, p, from_ocr=False)
    assert "NEEDS CORRECTION" in text_of(out)


def test_special_characters_do_not_break_pdf(tmp_path):
    p = good_pkg(); p.product_name = Field(value="Cookies <b>& Cream</b> & 'Co'", confidence=.9, reliable=True, found=True)
    p.ingredients = Field(value=["a<b", "c&d"], confidence=.3, reliable=False, found=True)
    _, out = make(tmp_path, p)
    assert os.path.getsize(out) > 2000


def test_overall_box_stays_inside_the_page(tmp_path):
    """Regression: the coverage line was glued onto the counts row (2 cells in a 1-column table), which pushed the
    overall box and its text outside the page."""
    import pymupdf
    from packguard.report import build_pdf_report
    from packguard.rule_engine import run_rules
    from packguard.structurer import StructuredPackage, Field
    pkg = StructuredPackage(product_name=Field(value="X", confidence=.9, reliable=True, found=True))
    rep = run_rules(pkg, from_ocr=True)
    out = str(tmp_path / "r.pdf")
    build_pdf_report(out, rep, {}, pkg, from_ocr=True)
    page = pymupdf.open(out)[0]
    words = page.get_text("words")
    assert words and min(w[0] for w in words) >= 0 and max(w[2] for w in words) <= page.rect.width
    text = page.get_text()
    assert "Read " in text and "expected label fields" in text
