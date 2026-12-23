"""Explicit reviewer transcription; immutable parent result and auditable rechecks."""
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from .structurer import Field, _statement
from .ocr_comparison import PENDING, set_nutrition_value
from .rule_engine import run_rules
from .explainer import explain_report, TemplateExplainer

EDITABLE = ("product_name", "ingredients", "allergen_declaration", "fssai_numbers", "batch_number", "mfd", "use_by", "mrp", "net_quantity", "customer_care_phone", "customer_care_email", "serving_size", "servings_per_pack")


def revise(original, changes, reason, animal_fat):
    result = deepcopy(original)
    audit = []
    for name, text in changes.items():
        comparison = result.ocr_comparison.get(name)
        nutrition_edit = name.startswith("nutrition.") and comparison and comparison["status"] in PENDING
        if name not in EDITABLE and not nutrition_edit:
            raise ValueError("Unsupported field: " + name)
        text = text.strip()
        if nutrition_edit:
            old, new = set_nutrition_value(result.pkg, name, text, confirmed=True)
        else:
            old = asdict(getattr(result.pkg, name))
            if name == "allergen_declaration" and text:
                value = _statement(text, 1.0)
                if not value.found:
                    raise ValueError("Allergen wording could not be interpreted; use the full declaration.")
            else:
                val = [s.strip() for s in text.split(";") if s.strip()] if name in ("ingredients", "fssai_numbers") else text
                value = Field(value=val or None, confidence=1.0 if text else 0.0, reliable=bool(text), found=bool(text))
            setattr(result.pkg, name, value)
            new = asdict(value)
        if comparison:
            comparison.update(status="reviewed", confirmed=text, source="reviewer")
        audit.append({"field": name, "before": old, "after": new, "reason": reason,
                      "timestamp": datetime.now(timezone.utc).isoformat(), "source": "manual_transcription"})
    result.report = run_rules(result.pkg, from_ocr=result.from_ocr, animal_fat=animal_fat,
                              ocr_comparison=result.ocr_comparison, preprint=result.preprint)
    result.report.notes = list(original.report.notes) + [n for n in result.report.notes if n not in original.report.notes]
    for entry in audit:
        result.report.notes.append("Reviewer transcription (%s): %s -> %s. Reason: %s. Time: %s. Confidence denotes reviewer confirmation, not OCR accuracy." % (entry["field"], entry["before"]["value"], entry["after"]["value"], reason, entry["timestamp"]))
    result.explanations = explain_report(result.report, TemplateExplainer())
    return result, audit
