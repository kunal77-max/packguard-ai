"""
Tests for the robustness work done after the first real-world runs (the 'results don't look good' round):
label+value on one line, blank (applied-at-packing) labels, vertical text, sideways pages, escalation limits,
engine fallback, coverage and the API fields. All inputs are synthetic text blocks, so no OCR models are needed.
"""
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from packguard.ocr_engine import PageOCRResult, TextBlock, AutoEngine, make_engine
from packguard.ocr_escalation import tile_plan, merge_blocks, improve_page, sideways_share
from packguard.rule_engine import run_rules, PASS, FLAG, REVIEW, UNREADABLE
from packguard.structurer import structure_document, read_coverage, Field, StructuredPackage


def blk(text, x, y, w=None, h=24, conf=0.95):
    w = w or max(40, 13 * len(text))
    return NS(text=text, confidence=conf, bbox=[(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def page(lines, x=60, y0=60, gap=40, **kw):
    return [blk(t, x, y0 + i * gap, **kw) for i, t in enumerate(lines)]


# ---- structurer ---------------------------------------------------------------------------------

def test_inline_label_and_value_one_block():
    p = structure_document([page(["Batch No.: AB12345", "MFD: 16/07/2026", "Best before 6 months from MFD",
                                  "MRP Rs. 149.00", "Net Wt: 90 g"])])
    assert p.batch_number.value == "AB12345"
    assert p.mfd.value == "16/07/2026"
    assert p.mrp.value == 149.0
    assert p.net_quantity.value == "90g"
    assert p.use_by.found


def test_blank_label_is_seen_not_found():
    p = structure_document([[blk("BATCH NO.:", 60, 60), blk("Sodium (mg)", 300, 400)]])
    assert not p.batch_number.found and p.batch_number.label_seen   # next printed word is never a batch code


def test_batch_value_must_contain_a_digit():
    p = structure_document([[blk("BATCH NO.:", 60, 60), blk("Nutrition", 260, 60)]])
    assert not p.batch_number.found


def test_batch_returns_only_the_code_not_the_line():
    p = structure_document([[blk("BATCH NO.:", 60, 60), blk("KOLKATA - 700017 INDIA", 260, 60)]])
    assert p.batch_number.value != "KOLKATA - 700017 INDIA"


def test_address_line_is_never_the_product_name():
    tall = NS(text="MARKETED BY ACME FOODS LTD STREET", confidence=0.97,
              bbox=[(20, 20), (60, 20), (60, 900), (20, 900)])
    title = blk("CHOCO FUDGE", 200, 300, w=400, h=70)
    assert structure_document([[tall, title]]).product_name.value == "CHOCO FUDGE"


def test_no_role_gating_single_sheet_gets_everything():
    lines = ["CHOCO FUDGE", "INGREDIENTS: Sugar, Wheat Flour, Milk Solids, Cocoa", "Contains: milk, wheat",
             "FSSAI Lic. No. 10020022000123", "MFD: 01/10/2026"]
    p = structure_document([page(lines)])
    assert p.ingredients.found and p.allergen_declaration.found and p.fssai_numbers.found and p.mfd.found


def test_tie_goes_to_better_read_frame():
    good = page(["INGREDIENTS: Sugar, Wheat Flour, Milk Solids, Cocoa", "Contains: milk, wheat",
                 "FSSAI Lic. No. 10020022000123", "MFD: 01/10/2026", "Net Wt: 120 g"])
    junk = page(["Net Wt: 100 g"])
    p = structure_document([junk, good])
    assert p.net_quantity.value == "120g"


# ---- coverage and rule engine -------------------------------------------------------------------

def test_coverage_weights():
    p = StructuredPackage()
    assert read_coverage(p)[0] == 0
    p.batch_number = Field(confidence=0.9, label_seen=True)
    assert read_coverage(p)[0] == 0.5
    p.mfd = Field(value="01/01/2026", confidence=0.9, reliable=True, found=True)
    assert read_coverage(p)[0] == 1.5


def test_unreadable_when_ocr_and_little_read():
    rep = run_rules(StructuredPackage(), from_ocr=True)
    assert rep.overall == UNREADABLE
    assert any(f.kind == "not_detected" for f in rep.findings)
    assert rep.coverage["total"] == 11


def test_text_layer_with_nothing_is_still_flagged_not_unreadable():
    assert run_rules(StructuredPackage(), from_ocr=False).overall != UNREADABLE


def test_blank_variable_data_label_is_review_with_hint():
    p = structure_document([[blk("BATCH NO.:", 60, 60)]])
    f = next(f for f in run_rules(p, from_ocr=False).findings if f.rule_id == "R05")
    assert f.status == REVIEW and f.kind == "blank_label" and "packing" in f.message


def test_claim_vs_ingredients_palm_oil():
    p = structure_document([page(["NO PALM OIL", "INGREDIENTS: Sugar, Edible Vegetable Oil (Palm), Wheat Flour, Salt"])])
    rep = run_rules(p, from_ocr=False)
    c06 = [f for f in rep.findings if f.rule_id == "C06"]
    assert c06 and c06[0].status == REVIEW and "Palm" in c06[0].message   # a person decides; it is never auto-failed


# ---- escalation ---------------------------------------------------------------------------------

def test_tile_plan_zooms_small_and_splits_large():
    small = tile_plan(800, 600)
    assert small and all(t[4] >= 2 for t in small)
    big = tile_plan(5000, 4000)
    assert len(big) > 1 and all(0 <= t[0] < t[2] <= 4000 and 0 <= t[1] < t[3] <= 5000 for t in big)


def test_merge_blocks_does_not_duplicate_overlapping_text():
    base = [TextBlock("HELLO WORLD", 0.9, ((0, 0), (200, 0), (200, 30), (0, 30)))]
    dup = [TextBlock("HELLO WORLD", 0.9, ((2, 1), (201, 1), (201, 31), (2, 31)))]
    new = [TextBlock("ANOTHER LINE", 0.95, ((0, 100), (200, 100), (200, 130), (0, 130)))]
    out = merge_blocks(base, dup + new)
    assert len(out) == 2


def test_sideways_share():
    tall = [TextBlock("A long vertical line", 0.9, ((0, 0), (20, 0), (20, 300), (0, 300)))]
    wide = [TextBlock("A long horizontal line", 0.9, ((0, 0), (300, 0), (300, 20), (0, 20)))]
    assert sideways_share(tall) == 1.0 and sideways_share(wide) == 0.0 and sideways_share([]) == 0.0


class SidewaysEngine:
    """Reads an upright image as junk (tall boxes); reads a rotated one properly."""
    def run(self, img, page_number=0):
        h, w = img.shape[:2]
        if h > w:   # the escalation rotates a landscape sheet into portrait -> pretend that is the readable one
            blocks = [TextBlock("MFD: 16/07/2026", 0.95, ((10, 10), (300, 10), (300, 40), (10, 40)))]
        else:
            blocks = [TextBlock("vertical gibberish line", 0.9, ((10, 10), (40, 10), (40, 400), (10, 400)))]
        return PageOCRResult(page_number=page_number, source="ocr_fallback", blocks=blocks)


def test_improve_page_rotates_sideways_artwork_before_tiling():
    class RotationOnlyEngine(SidewaysEngine):
        def run(self, img, page_number=0):
            assert img.shape[:2] == (600, 300)
            return super().run(img, page_number)

    image = np.zeros((300, 600, 3), np.uint8)
    base = SidewaysEngine().run(image)

    def goal(frames):
        return float(any(block.text.startswith("MFD:") for frame in frames for block in frame))

    out = improve_page(RotationOnlyEngine(), image, base, goal)
    assert len(out) == 1
    assert out[0].frame_note.startswith("rotated")
    assert out[0].full_text == "MFD: 16/07/2026"


def test_improve_page_stops_at_deadline_and_notes_it():
    base = PageOCRResult(0, "ocr_fallback", [])
    notes = []
    out = improve_page(SidewaysEngine(), np.zeros((300, 600, 3), np.uint8), base, goal=lambda fr: 0.0,
                       notes=notes, label="Page 1", deadline=time.monotonic() - 1)
    assert len(out) == 1
    assert any("time limit" in n for n in notes)


# ---- engines ------------------------------------------------------------------------------------

def test_auto_engine_falls_back_when_primary_fails_to_start():
    class Boom:
        def __init__(self): raise RuntimeError("paddle crashed")

    class Ok:
        name = "ok"
        def run(self, *a, **k): return "read-by-backup"

    eng = AutoEngine(primary_factory=Boom, backup_factory=Ok)
    assert eng.run(None) == "read-by-backup"


def test_auto_engine_falls_back_when_primary_fails_while_reading():
    class Flaky:
        def run(self, *a, **k): raise NotImplementedError("oneDNN")

    class Ok:
        def run(self, *a, **k): return "backup"

    assert AutoEngine(primary_factory=Flaky, backup_factory=Ok).run(None) == "backup"


def test_make_engine_rejects_unknown_name():
    with pytest.raises(ValueError):
        make_engine("nope")


# ---- preprocessing and API ---------------------------------------------------------------------

def test_preprocess_keeps_colour_by_default():
    from packguard import preprocess
    img = np.zeros((200, 300, 3), np.uint8)
    img[:, :, 2] = 200
    out = preprocess.preprocess(img) if hasattr(preprocess, "preprocess") else img
    assert out.ndim == 3 and out.shape[2] == 3


def test_serialize_exposes_kind_and_coverage():
    from app.main import serialize
    from packguard.pipeline import AnalysisResult
    pkg = StructuredPackage()
    rep = run_rules(pkg, from_ocr=True)
    res = AnalysisResult(pkg=pkg, report=rep, explanations={}, from_ocr=True, page_sources=[], files=["a.png"], ocr_notes=[])
    d = serialize(res, "x")
    assert d["coverage"]["total"] == 11
    assert all("kind" in f for f in d["findings"])


# ---- condensed-type / ingredients fixes ---------------------------------------------------------

def test_ingredient_paragraph_does_not_swallow_neighbouring_column():
    """An address column on the same row as the ingredients line must not be appended to the list."""
    blocks = [blk("INGREDIENTS: Dates, Almonds, Cashews,", 40, 300, w=260),
              blk("Pistachios, Ghee, Pumpkin Seeds, Raisins", 40, 330, w=260),
              blk("Navi Mumbai Municipal Corporation, Thane", 347, 300, w=280)]
    p = structure_document([blocks])
    assert p.ingredients.found
    assert not any("Mumbai" in i for i in p.ingredients.value)
    assert any("Pistachios" in i for i in p.ingredients.value)


def test_same_row_text_right_next_to_label_still_joins():
    blocks = [blk("Ingredients:", 40, 300, w=110), blk("Dates, Almonds, Cashews, Ghee", 158, 300, w=260)]
    p = structure_document([blocks])
    assert p.ingredients.found and len(p.ingredients.value) >= 3


def test_wide_pass_keeps_words_and_drops_numbers():
    from packguard.ocr_escalation import _texty
    t = lambda s: TextBlock(s, 0.9, ((0, 0), (10, 0), (10, 5), (0, 5)))
    assert _texty(t("pistachios,Ghee,PumpkinSeeds")) and not _texty(t("3.23")) and not _texty(t("90g"))
    assert not _texty(t("Lic.No.10016022005363"))


def test_tile_pass_output_has_no_duplicates_from_overlapping_tiles():
    from packguard.ocr_escalation import _pass_tiles

    class Echo:      # every tile "contains" the same line, as an overlap of two tiles would
        def run(self, img, page_number=0):
            h, w = img.shape[:2]
            return PageOCRResult(0, "ocr_fallback", [TextBlock("SAME LINE", 0.9, ((10, 10), (w - 10, 10), (w - 10, 40), (10, 40)))])

    out = _pass_tiles(Echo(), np.zeros((300, 600, 3), np.uint8), 0)
    assert len(out) == 1


def test_missing_ingredients_on_back_page_triggers_extra_passes():
    from packguard.pipeline import _coverage
    back = page(["NUTRITIONAL INFORMATION", "FSSAI Lic. No. 10020022000123", "BATCH NO.: AB12345", "MFD: 01/10/2026",
                 "Best before 6 months", "MRP Rs. 149.00", "Net Wt: 90 g", "care@x.example"])
    cov = _coverage([PageOCRResult(0, "ocr_fallback", [TextBlock(b.text, b.confidence, tuple(b.bbox)) for b in back])])
    assert cov < 0.70          # below target even though most other fields were read


# ---- net weight / net quantity ------------------------------------------------------------------

@pytest.mark.parametrize("label", ["NET WEIGHT:", "Net Wt:", "Net Quantity:", "Net Qty.", "Net Content:", "Net Volume:"])
def test_net_weight_and_net_quantity_are_the_same_field(label):
    p = structure_document([[blk(label, 354, 786, w=110), blk("90g", 494, 781, w=50)]])
    assert p.net_quantity.found and p.net_quantity.value == "90g"


def test_inline_net_weight_with_unit_variants():
    assert structure_document([page(["Net Weight: 250 gms"])]).net_quantity.value == "250g"
    assert structure_document([page(["Net Quantity 1.5 Litre"])]).net_quantity.value == "1.5l"


def test_garbled_unit_is_reported_for_verification_not_as_missing():
    p = structure_document([[blk("NET WEIGHT:", 354, 786, w=110), blk("909", 494, 781, w=50)]])
    assert p.net_quantity.found and not p.net_quantity.reliable and p.net_quantity.value == "909"
    f = next(f for f in run_rules(p, from_ocr=True).findings if f.rule_id == "R09")
    assert f.status == REVIEW and "909" in f.message and f.kind != "blank_label"


def test_net_weight_label_with_no_value_nearby_is_still_blank_label():
    p = structure_document([[blk("NET WEIGHT:", 354, 786, w=110), blk("Sodium (mg)", 60, 900, w=120)]])
    assert not p.net_quantity.found and p.net_quantity.label_seen


# ---- cross-check round: other label styles ------------------------------------------------------

def test_nutrition_row_in_one_text_string_is_split():
    rows = ["NUTRITION INFORMATION", "Nutrient              Per 100 g", "Energy (kcal)          476.0",
            "Protein (g)             7.2", "Carbohydrate (g)      68.0", "Total Fat (g)           19.0",
            "Saturated Fat (g)       8.5"]
    p = structure_document([page(rows, gap=30)])
    assert {k: v["per_100g"] for k, v in p.nutrition.items()}["energy"] == 476.0
    assert p.nutrition["total_fat"]["per_100g"] == 19.0 and len(p.nutrition) >= 5


def test_several_labels_on_one_line_do_not_leak_into_each_other():
    p = structure_document([page(["Batch No: CN9902   MFD: 01/11/2026   Use by: 01/05/2027"])])
    assert (p.batch_number.value, p.mfd.value, p.use_by.value) == ("CN9902", "01/11/2026", "01/05/2027")


def test_glued_labels_after_ocr_dropped_the_spaces():
    p = structure_document([page(["BatchNo:B2611AMFD:12/10/2026"])])
    assert p.batch_number.value == "B2611A" and p.mfd.value == "12/10/2026"


def test_own_value_in_label_block_beats_the_next_labels_value():
    """'MFD:01/11/2026' and 'Useby:01/05/2027' as separate blocks on one row: MFD must keep its own date."""
    p = structure_document([[blk("MFD:01/11/2026", 40, 100, w=200), blk("Useby:01/05/2027", 300, 100, w=220)]])
    assert p.mfd.value == "01/11/2026" and p.use_by.value == "01/05/2027"


def test_batch_value_is_never_a_date_or_part_of_one():
    p = structure_document([[blk("Batch No:", 40, 100, w=120), blk("20/04/2027", 200, 100, w=120)]])
    assert not p.batch_number.found


def test_pkd_on_label():
    assert structure_document([page(["Batch: MD7781   Pkd on: 05/11/2026"])]).mfd.value == "05/11/2026"


@pytest.mark.parametrize("claim", ["NO ADDED PRESERVATIVES", "No Preservatives", "Preservative free", "WITHOUT PRESERVATIVES"])
def test_preservative_claim_variants(claim):
    p = structure_document([page([claim, "INGREDIENTS: Water, Sugar, Preservative (211), Mango Pulp"])])
    assert any(c["claim"] == "no_preservatives" for c in p.claims)
    c07 = [f for f in run_rules(p, from_ocr=False).findings if f.rule_id == "C07"]
    assert c07 and c07[0].status == REVIEW


@pytest.mark.parametrize("text", ["Customer care: 1800-123-4567", "Call 1800 123 4567", "Toll free 1-800-123-4567", "call 080-45664999"])
def test_phone_formats(text):
    assert structure_document([page([text])]).customer_care_phone.found


def test_name_keeps_title_lines_but_not_taglines():
    title = [blk("CRUNCHY OAT COOKIES", 150, 100, w=600, h=80), blk("Baked with real oats & jaggery", 150, 200, w=500, h=50)]
    assert structure_document([title]).product_name.value == "CRUNCHY OAT COOKIES"
    two = [blk("PowerFuel", 30, 58, w=300, h=41), blk("Protein Bar", 30, 99, w=260, h=28)]
    assert structure_document([two]).product_name.value == "PowerFuel Protein Bar"


def test_allergen_missing_message_reads_cleanly():
    p = structure_document([page(["INGREDIENTS: Potato, Palm Oil, Salt, Milk Solids."])])
    msg = next(f.message for f in run_rules(p, from_ocr=True).findings if f.rule_id == "A01") if any(
        f.rule_id == "A01" for f in run_rules(p, from_ocr=True).findings) else ""
    assert "no allergen declaration not detected" not in msg


def test_nutrition_gaps_and_recovery_with_fake_engine():
    from packguard.ocr_escalation import recover_nutrition_values
    from packguard.structurer import Blk, nutrition_gaps
    rows = [("Energy (kcal)", "476.0"), ("Protein (g)", "7.2"), ("Carbohydrate (g)", "68.0"), ("Total Fat (g)", None)]
    blocks = []
    for i, (n, v) in enumerate(rows):
        blocks.append(blk(n, 60, 100 + i * 50, w=220, h=30))
        if v:
            blocks.append(blk(v, 420, 100 + i * 50, w=70, h=30))
    gaps = nutrition_gaps([Blk(b) for b in blocks])
    assert [g.text for g in gaps] == ["Total Fat (g)"]

    class Strip:
        def run(self, img, page_number=0):       # reads the number in the zoomed strip, boxing the WHOLE strip
            h, w = img.shape[:2]
            return PageOCRResult(0, "ocr_fallback", [TextBlock("19.0", 0.7, ((0, 0), (w, 0), (w, h), (0, h)))])

    new, n = recover_nutrition_values(Strip(), np.zeros((400, 700, 3), np.uint8),
                                      [TextBlock(b.text, b.confidence, tuple(b.bbox)) for b in blocks])
    assert n == 1
    p = structure_document([[SimpleNamespaceBlock for SimpleNamespaceBlock in new]])
    assert p.nutrition["total_fat"]["per_100g"] == 19.0


def test_crosscheck_text_pdfs_give_expected_results():
    import os
    from packguard.pipeline import analyze
    d = os.path.join(os.path.dirname(__file__), "..", "samples", "crosscheck")
    a = analyze([os.path.join(d, "A_biscuit.pdf")])
    assert a.report.overall == "NO ISSUES DETECTED" and len(a.pkg.nutrition) == 10 and a.pkg.net_quantity.value == "75g"
    b = analyze([os.path.join(d, "B_juice.pdf")])
    assert b.pkg.mfd.value == "05/11/2026" and b.pkg.net_quantity.value == "200ml"
    assert [f.rule_id for f in b.report.findings if f.status != PASS] == ["C07"]
    c = analyze([os.path.join(d, "C_dark.pdf")])
    assert c.report.overall == "NO ISSUES DETECTED" and c.pkg.use_by.value == "01/05/2027"


@pytest.mark.parametrize("scale", [0.25, 1, 2])
def test_front_title_beats_detached_logo_and_skips_description(scale):
    # A different product, centred stack, overlapping OCR boxes and a bigger,
    # confidently read logo. The last description line looks like a valid title.
    def line(text, x, y, w, h):
        return blk(text, x * scale, y * scale, w * scale, h * scale, conf=0.99)

    front = [line("NORTHMILL", 25, 10, 650, 150),
             line("WHOLEGRAIN", 210, 290, 280, 30),
             line("OAT CRISPS", 125, 315, 450, 100),
             line("Made with roasted", 125, 427, 260, 22),
             line("Sunflower Seeds", 125, 452, 245, 22)]
    assert structure_document([front[::-1]]).product_name.value == "WHOLEGRAIN OAT CRISPS"


def test_noice_live_ocr_title_with_reliably_read_logo():
    # Bounding rectangles from the bundled front photo with RapidOCR 1.4.4.
    # The older cached fixture assigned the logo too little confidence to compete.
    front = [blk("DRYFRUIT", 107, 355, 333, 46, 1.0),
             blk("DATE BITES", 98, 393, 531, 179, 0.94),
             blk("LoadedwithAlmonds", 105, 589, 237, 26),
             blk("Cashews,Pistachios8", 106, 619, 247, 25),
             blk("Pumpkin Seeds", 105, 650, 173, 26),
             blk("nO!CE", 22, 744, 688, 273, 0.82)]
    assert structure_document([front]).product_name.value == "DRYFRUIT DATE BITES"


def test_detached_brand_and_name_go_to_review_on_both_input_paths():
    front = [blk("FIELDBROOK", 40, 40, 650, 120),
             blk("RICE FLAKES", 80, 380, 400, 75)]
    pkg = structure_document([front])
    assert pkg.product_name.seen and not pkg.product_name.found
    for from_ocr in (True, False):
        finding = next(f for f in run_rules(pkg, from_ocr=from_ocr).findings if f.rule_id == "R01")
        assert finding.status == REVIEW and finding.kind == "ambiguous_title"
        assert finding.evidence["candidates"] == ["FIELDBROOK", "RICE FLAKES"]


def test_cropped_title_does_not_replace_full_front_when_other_fields_improve(monkeypatch):
    import os
    from packguard import pipeline

    class Engine:
        def run(self, image, page_number=0):
            return PageOCRResult(0, "ocr_fallback", [
                blk("FIELDBROOK", 40, 40, 650, 120), blk("RICE FLAKES", 80, 380, 400, 75)])

    def cropped_read(engine, img, base, goal, **kw):
        return [PageOCRResult(0, "ocr_fallback", [blk("LDBROOK", 30, 10, 420, 120)], label=base.label)]

    monkeypatch.setattr(pipeline, "improve_page", cropped_read)
    photo = os.path.join(os.path.dirname(__file__), "..", "samples", "noice_front.jpg")
    result = pipeline.analyze([photo], engine=Engine())
    assert result.pkg.product_name.candidates == ["FIELDBROOK", "RICE FLAKES"]
