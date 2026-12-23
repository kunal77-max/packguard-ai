"""Regressions for photo tables with serving, amount and %RDA columns."""
import json
from pathlib import Path
from types import SimpleNamespace

from packguard.rule_engine import run_rules
from packguard.structurer import structure_document
from tests.test_robustness import blk


def test_puffs_table_matches_printed_cells():
    source = Path(__file__).parent / "fixtures" / "puffs_nutrition.json"
    blocks = [SimpleNamespace(**b) for b in json.loads(source.read_text())]
    package = structure_document([blocks])
    # Manually transcribed from the SVVAD back photo. None indicates a blank cell.
    expected = {
        "energy": ("435.07", "87.01", "4.35"), "protein": ("20.4", "4.08", "6.80"),
        "carbohydrate": ("68.59", "13.72", None), "total_sugars": ("5.93", "1.19", None),
        "added_sugars": ("0.50", "0.10", "0.20"), "dietary_fibre": ("4.68", "0.94", "2.35"),
        "total_fat": ("8.79", "1.76", "2.63"), "saturated_fat": ("1.65", "0.33", "1.5"),
        "monounsaturated_fat": ("3.50", "0.70", None), "polyunsaturated_fat": ("7.30", "1.46", None),
        "trans_fat": ("<0.10", None, None), "sodium": ("671", "134.2", "6.71"),
    }
    actual = {k: tuple(r["printed"].get(c) for c in ("per_100g", "per_serve", "rda_pct"))
              for k, r in package.nutrition.items()}
    assert actual == expected
    assert package.nutrition["trans_fat"]["per_100g"] is None
    found = {f.rule_id: f for f in run_rules(package).findings}
    assert found["R03"].evidence["conditional_rows"] == ["cholesterol"]
    assert found["R03"].status == "REVIEW"
    assert "8.79 g of total fat per 100 g, above the 0.5% threshold" in found["R03"].message
    assert found["R03"].evidence["total_fat_g_per_100g"] == 8.79
    confirmed = {f.rule_id: f for f in run_rules(package, animal_fat="absent").findings}
    assert confirmed["R03"].status == "PASS"
    assert "reviewer confirmed" in confirmed["R03"].message
    assert confirmed["C02"].status == "REVIEW"
    assert found["C02"].status == "REVIEW" and "12.45 g" in found["C02"].message


def test_missing_first_or_middle_cell_stays_in_its_own_column():
    headers = [blk("Per 100 g", 240, 80, w=60), blk("Per serving", 350, 80, w=80),
               blk("%RDA", 475, 80, w=60)]
    rows = [blk("Protein (g)", 20, 130), blk("4.0", 370, 130), blk("6.0", 480, 130),
            blk("Sodium (mg)", 20, 170), blk("85", 250, 170), blk("2", 480, 170)]
    pkg = structure_document([headers + rows])
    assert pkg.nutrition["protein"]["per_100g"] is None
    assert pkg.nutrition["protein"]["per_serve"] == 4.0
    assert pkg.nutrition["sodium"]["printed"] == {"per_100g": "85", "rda_pct": "2"}


def test_qualified_value_in_text_layer_and_liquid_basis():
    rows = [blk("Nutrient    Per 100 ml", 20, 20), blk("Trans Fat (g)    <0.10", 20, 65)]
    row = structure_document([rows]).nutrition["trans_fat"]
    assert row["printed"] == {"per_100ml": "<0.10"}
    assert row["per_100ml"] is None


def test_only_explicit_weight_basis_can_establish_fat_percentage():
    for heading, label, expected in [
        ("Per 100 g", "Total Fat (g)", True),
        ("Per 100 ml", "Total Fat (g)", False),
        ("Per serving", "Total Fat (g)", False),
        ("Per 100 g", "Total Fat (mg)", False),
        ("", "Total Fat (g)", False),
    ]:
        blocks = [blk(label, 20, 100), blk("0.40", 250, 100, w=45)]
        if heading:
            blocks.append(blk(heading, 240, 50, w=70))
        result = structure_document([blocks]).nutrition["total_fat"]
        assert result["confirmed_grams_per_100g"] is expected


def test_written_upper_bound_is_not_exact_and_does_not_change_rda():
    rows=[blk('Per 100 g',240,80,w=60),blk('%RDA',475,80,w=60),
          blk('Trans Fat (g) not more than',20,130,w=210),blk('0.10',250,130),blk('0.50',480,130)]
    row=structure_document([rows]).nutrition['trans_fat']
    assert row['printed']['per_100g']=='<=0.10'
    assert row['per_100g'] is None
    assert row['rda_pct']==0.5
