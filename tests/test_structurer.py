"""
Tests run on cached OCR output (tests/fixtures/*.json), so they need no OCR models.
Ground truth = what is printed on the real Noice DryFruit Date Bites pouch.
Fixtures were produced with RapidOCR (PP-OCR models); regenerate them with PaddleOCR
to confirm the structurer is engine-independent.
"""
import json, os, sys
from types import SimpleNamespace as NS
import pytest

from packguard.structurer import structure_document, check_nutrition

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def load(name):
    return [NS(**d) for d in json.load(open(os.path.join(FIX, f"{name}.json")))]


@pytest.fixture(scope="module")
def pkg():
    return structure_document([load("noice_front"), load("noice_back")])


def test_page_roles(pkg):
    assert pkg.page_roles == ["front", "back"]


def test_page_roles_order_independent():
    p = structure_document([load("noice_back"), load("noice_front")])
    assert p.page_roles == ["back", "front"]


@pytest.mark.parametrize("key,per100,rda", [
    ("energy", 462, 4.16), ("protein", 10.31, None), ("carbohydrate", 52.49, None),
    ("total_sugars", 39.11, None), ("added_sugars", 0.0, 0.0), ("total_fat", 23.43, 6.29),
    ("saturated_fat", 9.43, 7.72), ("cholesterol", 0.0, None), ("trans_fat", 0.0, 0.0),
    ("sodium", 358.81, 3.23),
])
def test_nutrition_rows(pkg, key, per100, rda):
    row = pkg.nutrition[key]
    assert row["per_100g"] == pytest.approx(per100)
    assert row["rda_pct"] == (pytest.approx(rda) if rda is not None else None)


def test_nutrition_self_consistency(pkg):
    c = pkg.nutrition_checks
    assert c["energy_matches_macros"] is True
    assert c["sugars_le_carbohydrate"] and c["added_le_total_sugars"] and c["sat_plus_trans_le_total_fat"]


def test_consistency_check_catches_a_misread_digit():
    t = {"energy": {"per_100g": 462}, "carbohydrate": {"per_100g": 52.49},
         "protein": {"per_100g": 18.31}, "total_fat": {"per_100g": 23.43}}  # 10.31 misread as 18.31
    assert check_nutrition(t)["energy_matches_macros"] is False


def test_label_value_fields(pkg):
    assert pkg.batch_number.value == "CFK16G2601"
    assert pkg.mfd.value == "16/07/2026"
    assert pkg.use_by.value == "15/11/2026"
    assert pkg.mrp.value == 149.0          # not the 'USP per g' 1.66 below it
    assert pkg.net_quantity.value == "90g"


def test_pattern_fields(pkg):
    assert pkg.fssai_numbers.value == ["10016022005363", "11222999000173"]
    assert pkg.customer_care_phone.value == "080-45664999"
    assert pkg.customer_care_email.value == "noice@scootsy.com"
    assert pkg.allergen_declaration.value == ["milk", "nuts"]


def test_product_name(pkg):
    assert pkg.product_name.value == "DRYFRUIT DATE BITES"


def test_front_claim_detected_despite_dropped_word(pkg):
    # OCR read "NO" + "PALM" but lost "OIL"
    assert any(c["claim"] == "no_palm_oil" for c in pkg.claims)


def test_known_ocr_limitation_ingredients_flagged_unreliable(pkg):
    # Ingredient lines on the blue panel are mostly unreadable in this photo.
    # The structurer must say so (reliable=False), never present garbage as a clean list.
    assert pkg.ingredients.reliable is False
