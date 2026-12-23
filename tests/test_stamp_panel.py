from packguard.structurer import structure_document
from packguard.rule_engine import run_rules
from tests.test_robustness import blk


def panel(values):
    labels = [blk(text,40,100+i*45,w=130,h=30) for i,text in enumerate(
        ["Batch No.", "MFG Date", "EXP Date", "M.R.P.", "USP/g"])]
    # Detached, shorter type, with a different line pitch and a whole-row shift.
    stamp = [blk(text,330,167+i*32,w=90,h=18,conf=conf) for i,(text,conf) in enumerate(values) if text]
    return structure_document([labels+stamp])


def test_offset_and_different_pitch_accept_clear_fields():
    pkg=panel([("PQ612A",.98),("18/06/26",.98),("17/12/26",.98),("40/-",.97),("1.00",.99)])
    assert (pkg.batch_number.value,pkg.mfd.value,pkg.use_by.value,pkg.mrp.value)==("PQ612A","18/06/26","17/12/26",40)
    assert all(f.status=="PASS" for f in run_rules(pkg).findings if f.rule_id in ("R05","R06","R07","R08","C01"))


def test_uncertain_inkjet_or_price_does_not_borrow_usp():
    pkg=panel([("01TT181",.84),("18/06/26",.98),("17/12/26",.98),("401",.85),("1.00",.99)])
    found={f.rule_id:f for f in run_rules(pkg).findings}
    assert found["R05"].kind==found["R08"].kind=="uncertain_stamp"
    assert pkg.mrp.value!="1.00" and pkg.mrp.value!=1.0


def test_one_detached_date_cannot_fill_two_date_fields():
    pkg=panel([("PQ612A",.98),("18/06/26",.98),("",0),("40/-",.97),("1.00",.99)])
    assert not pkg.mfd.reliable and not pkg.use_by.reliable


def test_marketing_phrase_and_unread_allergen_list():
    p=structure_document([[blk("We believe in ingredients you can trust",15,20),
                           blk("ALLERGEN INFORMATION:",15,80)]])
    assert not p.ingredients.found and not p.allergen_declaration.reliable
    assert next(f for f in run_rules(p).findings if f.rule_id=="C05").status=="REVIEW"


def test_facility_list_survives_peanut_soy_boundary_and_does_not_cover_added_allergen():
    p=structure_document([[blk("INGREDIENTS: Wheat flour, rice, sugar.",10,20),
                           blk("Allergen information: Processed in a facility that handles Wheat, Peanut, Soybean, Mustard, Celery, Nuts and Dry Fruits.",10,150)]])
    assert p.allergen_declaration.value==["celery","mustard","nuts","peanut","soy","wheat"]
    found={f.rule_id:f for f in run_rules(p).findings}
    assert found["R11"].status=="PASS" and found["C05"].status=="REVIEW"


def test_low_confidence_direct_statement_requires_consistency_review():
    pkg = structure_document([[blk("Ingredients: Wheat flour, rice, sugar.", 10, 20),
                               blk("Contains: Wheat.", 10, 150, conf=0.5)]])
    assert pkg.allergen_declaration.found and not pkg.allergen_declaration.reliable
    result = next(f for f in run_rules(pkg).findings if f.rule_id == "C05")
    assert result.status == "REVIEW"
