"""Compare independent transcriptions without treating Gemini output as confirmed."""

import re
from copy import deepcopy
from decimal import Decimal

from .structurer import (
    NUTRITION_VALUE, Field, _split_top_level, _statement, check_nutrition, nutrition_amount_key,
)

FIELD_LABELS = {
    "product_name": "Product name",
    "ingredients": "Ingredients list without its heading",
    "allergen_declaration": "Full allergen declaration including precautionary wording",
    "fssai_numbers": "Printed FSSAI licence numbers",
    "batch_number": "Batch or lot number",
    "mfd": "Manufacturing or packing date",
    "use_by": "Use-by, expiry, or best-before wording or date",
    "mrp": "Maximum retail price",
    "net_quantity": "Net quantity including units",
    "serving_size": "Printed serving size including weight or volume unit, for example 20 g",
    "servings_per_pack": "Printed number of servings per pack, preserving 'about' or 'approx.' if printed. Do not calculate it.",
    "customer_care_phone": "Customer care phone number",
    "customer_care_email": "Customer care email address",
}
COLUMN_LABELS = {
    "per_100g": "Per 100 g", "per_100ml": "Per 100 ml",
    "per_serve": "Per serving", "rda_pct": "RDA % per serving",
}
NUTRITION_KEYS = (
    "energy", "protein", "carbohydrate", "total_sugars", "added_sugars", "total_fat",
    "saturated_fat", "trans_fat", "cholesterol", "sodium", "dietary_fibre",
    "monounsaturated_fat", "polyunsaturated_fat",
)
PENDING = {"conflict", "gemini_only", "uncertain"}


def _text(value):
    if not isinstance(value, str):
        return ""
    value = value.strip()
    return "" if "[unreadable]" in value.casefold() else value[:4000]


def _text_key(value, field):
    # Keep decimal marks, percent signs, operators, and hyphens meaningful.
    if field in ("mfd", "use_by"):
        value = re.sub(r"(?<=\d)[./-](?=\d)", "/", value)
    if field in ("ingredients", "allergen_declaration"):
        value = re.sub(r"(?<!\d),|,(?!\d)|;", "", value)
    return re.sub(r"\s+", "", value.casefold())


def nutrition_value(value):
    if len(value) > 32:
        return None
    value = value.strip().replace(" ", "").replace(",", ".").replace("≤", "<=").replace("≥", ">=")
    if not NUTRITION_VALUE.fullmatch(value):
        return None
    match = re.fullmatch(r"(<=|>=|<|>)?(\d+(?:\.\d+)?)", value)
    return (match[1] or "", Decimal(match[2])) if match else None


def _entry(label, local, gemini, equivalent, reliable):
    if local and gemini:
        status = ("agree" if reliable else "uncertain") if equivalent else "conflict"
    elif gemini:
        status = "gemini_only"
    elif local:
        status = "local_only" if reliable else "uncertain"
    else:
        status = "unreadable"
    return {"label": label, "local": local, "gemini": gemini, "status": status}


def compare_fields(pkg, reading):
    raw_fields = reading.get("fields")
    if not isinstance(raw_fields, dict):
        return {}
    compared = {}
    for name, label in FIELD_LABELS.items():
        field = getattr(pkg, name)
        value = field.value if field.found else None
        local = getattr(field, "wording", "") or (
            "; ".join(str(item) for item in value) if isinstance(value, list) else str(value or "")
        )
        gemini = _text(raw_fields.get(name))
        compared[name] = _entry(label.split(" without its heading")[0], local, gemini,
                                _text_key(local, name) == _text_key(gemini, name), field.reliable)

    cells = reading.get("nutrition")
    if not isinstance(cells, list):
        return compared
    gemini_cells = {}
    for cell in cells[:100]:
        if not isinstance(cell, dict):
            continue
        key, column, value = cell.get("nutrient"), cell.get("column"), _text(cell.get("value"))
        if key in NUTRITION_KEYS and isinstance(column, str) and column in COLUMN_LABELS and nutrition_value(value) is not None:
            gemini_cells.setdefault((key, column), set()).add(value)
    for key in NUTRITION_KEYS:
        row = pkg.nutrition.get(key, {})
        for column, basis in COLUMN_LABELS.items():
            value = row.get("printed", {}).get(column, row.get(column))
            local = str(value) if value is not None else ""
            alternatives = sorted(gemini_cells.get((key, column), ()))
            gemini = " / ".join(alternatives)
            if local or gemini:
                equivalent = len(alternatives) == 1 and nutrition_value(local) == nutrition_value(gemini)
                entry = _entry(
                    f"{key.replace('_', ' ').capitalize()} · {basis}",
                    local, gemini, equivalent, row.get("reliable", False),
                )
                opposite = {"per_100g": "per_100ml", "per_100ml": "per_100g"}.get(column)
                if local and not gemini and opposite and (key, opposite) in gemini_cells:
                    entry["status"] = "conflict"
                    entry["gemini"] = f"Read under {COLUMN_LABELS[opposite]}: " + " / ".join(
                        sorted(gemini_cells[key, opposite])
                    )
                entry["candidate"] = gemini if len(alternatives) == 1 else ""
                compared[f"nutrition.{key}.{column}"] = entry
    return compared


def prefer_gemini(pkg, reading, exact_pkg=None):
    """Use Gemini candidates as the working values and retain independent review evidence."""
    if not isinstance(reading.get("fields"), dict):
        return {}
    if exact_pkg:
        for name in FIELD_LABELS:
            exact = getattr(exact_pkg, name)
            if exact.found and exact.reliable:
                setattr(pkg, name, exact)
        pkg.nutrition.update(deepcopy(exact_pkg.nutrition))
        bases = {nutrition_amount_key(row) for row in pkg.nutrition.values()}
        pkg.nutrition_checks = check_nutrition(pkg.nutrition) if len(bases) == 1 else {}
    compared = compare_fields(pkg, reading)
    for name, entry in compared.items():
        entry["source"] = "local_ocr" if entry["local"] else None
        if name.startswith("nutrition."):
            _, nutrient, column = name.split(".")
            exact = exact_pkg.nutrition.get(nutrient, {}) if exact_pkg else {}
            if column in exact.get("printed", {}) or exact.get(column) is not None:
                entry.update(source="text_layer", status="exact_text")
            elif entry["candidate"]:
                set_nutrition_value(pkg, name, entry["candidate"], confirmed=False)
                entry["source"] = "gemini"
            continue

        existing = getattr(pkg, name)
        exact = getattr(exact_pkg, name, None)
        if exact and exact.found and exact.reliable:
            entry.update(source="text_layer", status="exact_text")
            continue
        text = entry["gemini"]
        if not text:
            continue
        confidence = existing.confidence if entry["status"] == "agree" else 0.0
        if name == "allergen_declaration":
            value = _statement(text, confidence)
        else:
            printed = text
            if name == "ingredients":
                printed = _split_top_level(text)
            elif name == "fssai_numbers":
                printed = re.findall(r"(?<!\d)\d{14}(?!\d)", text)
            value = Field(value=printed, confidence=confidence, reliable=entry["status"] == "agree",
                          found=bool(printed), label_seen=existing.label_seen)
        if value.found:
            setattr(pkg, name, value)
            entry["source"] = "gemini"
    return compared


def set_nutrition_value(pkg, field, text, confirmed):
    _, nutrient, column = field.split(".")
    parsed = nutrition_value(text) if text and len(text) <= 32 else None
    if text and parsed is None:
        raise ValueError("Enter the printed nutrition number or limit, without units.")
    row = pkg.nutrition.setdefault(nutrient, {"per_100g": None, "rda_pct": None})
    before = deepcopy(row)
    printed = row.setdefault("printed", {})
    for key in COLUMN_LABELS:
        if row.get(key) is not None:
            printed.setdefault(key, str(row[key]))
    if parsed is not None:
        bound, amount = parsed
        printed[column] = bound + str(amount)
        row[column] = None if bound else float(amount)
        if confirmed and len(printed) == 1:
            row["reliable"] = True
            row["confidence"] = 1.0
        elif not confirmed and nutrition_value(str(before.get("printed", {}).get(column, before.get(column)))) != parsed:
            row["reliable"] = False
            row["confidence"] = 0.0
        else:
            row.setdefault("reliable", False)
            row.setdefault("confidence", 0.0)
    else:
        printed.pop(column, None)
        row[column] = None
    row["columns"] = list(dict.fromkeys([*row.get("columns", []), *printed]))
    basis = [key for key in ("per_100g", "per_100ml") if key in printed]
    if basis:
        row["amount_key"] = next((key for key in basis if key == nutrition_amount_key(row)), basis[0])
    row.setdefault("reliable", False)
    row.setdefault("confidence", 0.0)
    if not printed:
        del pkg.nutrition[nutrient]
    bases = {nutrition_amount_key(item) for item in pkg.nutrition.values()}
    pkg.nutrition_checks = check_nutrition(pkg.nutrition) if len(bases) == 1 else {}
    return {"value": before.get("printed", {}).get(column, before.get(column))}, {"value": printed.get(column)}
