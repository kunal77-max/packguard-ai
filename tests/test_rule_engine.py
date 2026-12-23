"""Rule Engine tests. Synthetic packages exercise the overview's example scenarios
(15g-vs-9g protein, No Added Sugar, allergens, missing batch number)."""
import copy, json, os
from types import SimpleNamespace as NS
import pytest, yaml

from packguard.structurer import structure_document, StructuredPackage, Field, check_nutrition
from packguard.rule_engine import run_rules, load_rules, PASS, FLAG, REVIEW

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def F(v, conf=0.95):
    return Field(value=v, confidence=conf, reliable=conf >= 0.8, found=True)


def row(v, rda=None):
    return {"per_100g": v, "rda_pct": rda, "confidence": 0.95, "reliable": True}


def good_pkg() -> StructuredPackage:
    """A fully populated, internally consistent package (everything should PASS)."""
    nut = {"energy": row(462), "protein": row(10.31), "carbohydrate": row(52.49), "total_sugars": row(39.11),
           "added_sugars": row(0.0), "total_fat": row(23.43), "saturated_fat": row(9.43),
           "trans_fat": row(0.0), "cholesterol": row(0.0), "sodium": row(358.81)}
    nut["total_fat"]["confirmed_grams_per_100g"] = True
    p = StructuredPackage(
        product_name=F("Date Bites"), ingredients=F(["Dates (57.2)", "Almonds", "Cashews", "Ghee", "Pumpkin Seeds"]),
        allergen_declaration=F(["milk", "nuts"]), nutrition=nut, fssai_numbers=F(["10016022005363"]),
        batch_number=F("CFK16G2601"), mfd=F("16/07/2026"), use_by=F("15/11/2026"), mrp=F(149.0),
        net_quantity=F("90g"), customer_care_phone=F("080-45664999"), customer_care_email=F("a@b.com"))
    p.nutrition_checks = check_nutrition(nut)
    return p


def by_rule(rep, rid):
    return next(f for f in rep.findings if f.rule_id == rid)


def test_clean_package_has_no_issues():
    rep = run_rules(good_pkg())
    assert rep.overall == "NO ISSUES DETECTED"
    assert rep.counts[FLAG] == 0 and rep.counts[REVIEW] == 0


# ---- overview point 6: presence -> FLAG
def test_missing_batch_flag_on_exact_text():
    p = good_pkg(); p.batch_number = Field()
    rep = run_rules(p, from_ocr=False)
    assert by_rule(rep, "R05").status == FLAG
    assert rep.overall == "NEEDS CORRECTION"


def test_missing_batch_is_review_when_input_was_ocr():
    p = good_pkg(); p.batch_number = Field()
    rep = run_rules(p, from_ocr=True)
    assert by_rule(rep, "R05").status == REVIEW      # may simply be unread
    assert "OCR" in by_rule(rep, "R05").message


# ---- overview point 7: 15g claim vs 9g table
def test_protein_claim_mismatch_is_review():
    p = good_pkg(); p.nutrition["protein"] = row(9.0)
    p.claims = [{"claim": "protein_g", "value": 15.0, "confidence": 0.9, "source": "front"}]
    f = by_rule(run_rules(p), "C03")
    assert f.status == REVIEW and "15" in f.message and "9" in f.message


def test_protein_claim_matching_passes():
    p = good_pkg(); p.nutrition["protein"] = row(15.2)
    p.claims = [{"claim": "protein_g", "value": 15.0, "confidence": 0.9, "source": "front"}]
    assert by_rule(run_rules(p), "C03").status == PASS


def test_no_protein_claim_means_rule_not_applicable():
    assert not [f for f in run_rules(good_pkg()).findings if f.rule_id == "C03"]


# ---- overview point 8: No Added Sugar
def test_no_added_sugar_claim_with_sugar_ingredient_is_review():
    p = good_pkg(); p.ingredients = F(["Dates", "Sugar", "Almonds"])
    p.claims = [{"claim": "no_added_sugar", "confidence": 0.9, "source": "front"}]
    f = by_rule(run_rules(p), "C04")
    assert f.status == REVIEW and "sugar" in f.message.lower()


def test_no_added_sugar_claim_with_added_sugar_in_table_is_review():
    p = good_pkg(); p.nutrition["added_sugars"] = row(4.0)
    p.claims = [{"claim": "no_added_sugar", "confidence": 0.9, "source": "back"}]
    assert by_rule(run_rules(p), "C04").status == REVIEW


def test_no_added_sugar_clean_passes_and_dates_are_not_sugar():
    p = good_pkg()
    p.claims = [{"claim": "no_added_sugar", "confidence": 0.9, "source": "back"}]
    assert by_rule(run_rules(p), "C04").status == PASS


def test_no_added_sugar_unverifiable_when_ingredients_unreadable():
    p = good_pkg(); p.ingredients = F(["In[2]"], conf=0.5)
    p.claims = [{"claim": "no_added_sugar", "confidence": 0.9, "source": "front"}]
    assert by_rule(run_rules(p), "C04").status == REVIEW


# ---- overview point 9: allergens
def test_undeclared_allergen_is_review():
    p = good_pkg(); p.allergen_declaration = F(["nuts"])        # ghee (milk) not declared
    f = by_rule(run_rules(p), "C05")
    assert f.status == REVIEW and "milk" in f.message


def test_missing_declaration_with_allergen_ingredients():
    p = good_pkg(); p.allergen_declaration = Field()
    assert by_rule(run_rules(p, from_ocr=False), "C05").status == FLAG


def test_allergen_check_refuses_to_pass_on_unreadable_ingredients():
    p = good_pkg(); p.ingredients = F(["x"], conf=0.4)
    assert by_rule(run_rules(p), "C05").status == REVIEW


# ---- other checks
def test_use_by_before_mfd_is_flag():
    p = good_pkg(); p.use_by = F("01/01/2026")
    assert by_rule(run_rules(p), "C01").status == FLAG


def test_misread_nutrition_digit_is_review():
    p = good_pkg(); p.nutrition["carbohydrate"] = row(92.49)    # 5 misread as 9
    p.nutrition_checks = check_nutrition(p.nutrition)
    assert by_rule(run_rules(p), "C02").status == REVIEW


def test_missing_nutrition_rows_listed():
    p = good_pkg(); del p.nutrition["sodium"]; del p.nutrition["trans_fat"]
    f = by_rule(run_rules(p, from_ocr=False), "R03")
    assert f.status == FLAG and "sodium" in f.message and "trans_fat" in f.message


# ---- config-driven behaviour
def test_rules_can_be_disabled_via_config(tmp_path):
    cfg = load_rules()
    for r in cfg["rules"]:
        if r["id"] == "R05":
            r["enabled"] = False
    path = tmp_path / "r.yaml"; path.write_text(yaml.safe_dump(cfg))
    p = good_pkg(); p.batch_number = Field()
    rep = run_rules(p, rules_path=str(path), from_ocr=False)
    assert not [f for f in rep.findings if f.rule_id == "R05"]


def test_unknown_rule_type_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"rules": [{"id": "X", "type": "nope"}]}))
    with pytest.raises(ValueError):
        load_rules(str(path))


# ---- the real sample, end to end
def test_real_noice_pack_end_to_end():
    load = lambda n: [NS(**d) for d in json.load(open(os.path.join(FIX, f"{n}.json")))]
    rep = run_rules(structure_document([load("noice_front"), load("noice_back")]))
    assert rep.counts[FLAG] == 0                       # nothing wrongly declared missing
    assert by_rule(rep, "R03").status == REVIEW        # macro arithmetic cannot validate low-confidence sodium
    assert by_rule(rep, "C02").status == PASS
    assert by_rule(rep, "C05").status == REVIEW        # ingredients unreadable -> honest REVIEW, never a false PASS
    assert rep.overall == "NEEDS REVIEW"


@pytest.mark.parametrize("fat,source,expected,conditional", [
    (0, "present", PASS, []),
    (0.5, "present", PASS, []),
    (0.51, "present", FLAG, ["saturated_fat", "trans_fat", "cholesterol"]),
    (0.51, "absent", FLAG, ["saturated_fat", "trans_fat"]),
])
def test_general_food_fat_threshold(fat, source, expected, conditional):
    pkg = good_pkg()
    pkg.nutrition["total_fat"]["per_100g"] = fat
    for nutrient in ("saturated_fat", "trans_fat", "cholesterol"):
        del pkg.nutrition[nutrient]
    finding = by_rule(run_rules(pkg, animal_fat=source, from_ocr=False), "R03")
    assert finding.status == expected
    assert finding.evidence.get("missing_rows", []) == conditional


def test_missing_cholesterol_source_and_input_quality():
    pkg = good_pkg()
    del pkg.nutrition["cholesterol"]
    for source, ocr, expected in [("unknown", False, REVIEW), ("present", False, FLAG),
                                  ("present", True, REVIEW), ("absent", True, PASS)]:
        finding = by_rule(run_rules(pkg, animal_fat=source, from_ocr=ocr), "R03")
        assert finding.status == expected
    pkg.nutrition["total_fat"]["confirmed_grams_per_100g"] = False
    assert by_rule(run_rules(pkg, animal_fat="present", from_ocr=False), "R03").status == REVIEW


def test_matching_energy_cannot_validate_sodium():
    pkg = good_pkg()
    pkg.nutrition["sodium"]["reliable"] = False
    assert by_rule(run_rules(pkg), "R03").evidence["low_confidence_rows"] == ["sodium"]


@pytest.mark.parametrize("limit,expected", [("<0.5", PASS), ("<=0.5", PASS), (">0.5", FLAG), ("<1", REVIEW)])
def test_total_fat_printed_bounds(limit, expected):
    pkg = good_pkg()
    pkg.nutrition["total_fat"].update(per_100g=None, printed={"per_100g": limit})
    del pkg.nutrition["trans_fat"]
    assert by_rule(run_rules(pkg, from_ocr=False), "R03").status == expected


def test_no_table_needs_category_and_exemption_review_even_on_exact_text():
    pkg = good_pkg()
    pkg.nutrition.clear()
    pkg.nutrition_checks.clear()
    finding = by_rule(run_rules(pkg, from_ocr=False), "R03")
    assert finding.status == REVIEW and finding.kind == "nutrition_scope"
