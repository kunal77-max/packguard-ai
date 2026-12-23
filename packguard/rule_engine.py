"""
rule_engine.py
--------------
Points 6-11 of the project overview: the deterministic Rule-Based Verification Engine.

Input : StructuredPackage (from structurer.py)
Output: VerificationReport = list of Findings (PASS / FLAG / REVIEW) + an overall result.

Principles
  * Deterministic: same input -> same output. No AI here (AI only explains afterwards).
  * Never claims legal compliance. The overall result describes what the automated
    checks found, nothing more.
  * "Not read" is not "not there": when the input came from OCR, an undetected field becomes
    REVIEW instead of FLAG, because the text may simply not have been read. Text-layer PDFs
    (exact text) keep FLAG. See `from_ocr`.
  * Rules are data (rules.yaml). Python only implements the check *types*.
"""

import os
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from decimal import Decimal
from .ocr_comparison import PENDING
from typing import Callable, Dict, List

import yaml

from .structurer import (
    QTY_RE, SERVING_COUNT_RE, _UNITS, AllergenStatement, StampReview, StructuredPackage,
    UnresolvedTitle, has_nutrition_amount, norm, nutrition_amount_key, read_coverage,
)

PASS, FLAG, REVIEW = "PASS", "FLAG", "REVIEW"
SYMBOL = {PASS: "✓", FLAG: "✗", REVIEW: "⚠"}
DEFAULT_RULES = os.path.join(os.path.dirname(__file__), "rules.yaml")


# ---------------------------------------------------------------------------
# Output shapes
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    rule_id: str
    category: str
    title: str
    status: str
    message: str
    evidence: dict = field(default_factory=dict)
    kind: str = ""          # "not_detected": the text was not read (a reading problem, not necessarily a label problem)
                            # "blank_label": label printed but no value (variable data applied at packing?)


@dataclass
class VerificationReport:
    findings: List[Finding]
    overall: str
    counts: Dict[str, int]
    notes: List[str] = field(default_factory=list)
    coverage: dict = field(default_factory=dict)   # {"read": n, "total": t, "missing": [names]}

    def to_dict(self):
        return asdict(self)

    def to_text(self) -> str:
        lines = [f"OVERALL: {self.overall}   "
                 f"(✓ {self.counts[PASS]}  ✗ {self.counts[FLAG]}  ⚠ {self.counts[REVIEW]})", ""]
        cat = None
        for f in self.findings:
            if f.category != cat:
                cat = f.category
                lines.append(f"[{cat}]")
            lines.append(f"  {SYMBOL[f.status]} {f.title}: {f.message}")
        lines += [""] + [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


UNREADABLE = "COULD NOT READ RELIABLY"
MIN_READ_FRACTION = 0.5       # OCR input: fewer required fields read than this -> results are not meaningful


def _overall(counts: Dict[str, int]) -> str:
    if counts[FLAG]:
        return "NEEDS CORRECTION"       # required information missing
    if counts[REVIEW]:
        return "NEEDS REVIEW"           # possible inconsistencies / unreadable text
    return "NO ISSUES DETECTED"         # by the automated checks only - not a compliance approval


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _missing_status(ctx) -> str:
    """Absent field: FLAG on exact text, REVIEW on OCR (it may just be unread)."""
    return REVIEW if ctx["from_ocr"] else FLAG


def _missing_msg(ctx) -> str:
    return ("not detected - may not have been read by OCR, verify on the artwork"
            if ctx["from_ocr"] else "missing")


_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _parse_date(s: str):
    """dd/mm/yyyy, dd-mm-yy, mm/yyyy, 'Jul 2026', '16 Jul 2026' -> datetime (None when it is not a date)."""
    s = s.strip()
    m = re.match(r"^(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{2,4})$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = re.match(r"^(\d{1,2})\s*[/\-.]\s*(\d{4})$", s)
        if m:
            d, mo, y = 1, int(m.group(1)), int(m.group(2))
        else:
            m = re.match(r"^(?:(\d{1,2})\s*)?([A-Za-z]{3})[a-z]*[\s,.\-/]*(\d{2,4})$", s)
            if not m or m.group(2).lower() not in _MONTHS:
                return None
            d, mo, y = int(m.group(1) or 1), _MONTHS[m.group(2).lower()], int(m.group(3))
    y += 2000 if y < 100 else 0
    try:
        return datetime(y, mo, d)
    except ValueError:
        return None


def _ingredient_items(pkg):
    return [norm(i) for i in (pkg.ingredients.value or [])]


# ---------------------------------------------------------------------------
# Check types  (signature: fn(pkg, rule, vocab, ctx) -> List[Finding])
# ---------------------------------------------------------------------------

def check_presence(pkg, rule, vocab, ctx):
    f = getattr(pkg, rule["field"])
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    if isinstance(f, StampReview):
        evidence = {"reading": f.value, "confidence": f.confidence}
        raw = f" OCR candidate: {f.value}." if f.value is not None else ""
        return [Finding(**base,status=REVIEW,kind="uncertain_stamp", evidence=evidence, message=f.reason + raw)]
    if isinstance(f, AllergenStatement) and f.reliable:
        return [Finding(**base, status=PASS, evidence={"value": f.value, "wording": f.wording},
                        message=("Statement with cross-contact wording: " if f.precautionary else
                                 "Declaration read: ") + f.wording)]
    if isinstance(f, UnresolvedTitle):
        return [Finding(**base, status=REVIEW, kind="ambiguous_title", evidence={"candidates": f.candidates},
                        message="Confirm the product name from these headings: " + " / ".join(f.candidates))]
    if f.found and f.reliable:
        message = f"Read: {f.value}" if rule.get("variable_data") else "present"
        return [Finding(**base, status=PASS, message=message, evidence={"value": f.value, "confidence": f.confidence})]
    if f.found:
        return [Finding(**base, status=REVIEW, evidence={"value": f.value, "confidence": f.confidence},
                        message=f"read with low confidence ({f.confidence}) - verify: {f.value}")]
    if f.label_seen:
        if ctx["preprint"] and rule.get("variable_data"):
            return [Finding(**base, status=PASS, kind="production_field_reserved",
                            message="Heading found on the artwork. Verify the printed value on the finished pack.")]
        extra = (" This is normal if the value is applied at packing (e.g. inkjet), otherwise add it."
                 if rule.get("variable_data") else "")
        return [Finding(**base, status=REVIEW, kind="blank_label",
                        message="the label is printed but no value was found next to it." + extra)]
    return [Finding(**base, status=_missing_status(ctx), message=_missing_msg(ctx),
                    kind="not_detected" if ctx["from_ocr"] else "")]


def _above_fat_threshold(row, threshold):
    if not row.get("reliable") or not row.get("confirmed_grams_per_100g"):
        return None
    value = row.get("per_100g")
    if value is not None:
        return value > threshold if 0 <= value <= 100 else None
    # Bounds may establish one side of the threshold without an exact value.
    bound = re.fullmatch(r"(<=|>=|[<>≤≥])(\d+(?:\.\d+)?)", row.get("printed", {}).get("per_100g", ""))
    if bound:
        amount = float(bound[2])
        if 0 <= amount <= 100:
            if bound[1] in ("<", "<=", "≤") and amount <= threshold:
                return False
            if bound[1] in (">", ">=", "≥") and (amount > threshold or (amount == threshold and bound[1] == ">")):
                return True
    return None


def check_nutrition_table_complete(pkg, rule, vocab, ctx):
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    req = list(rule["required"])
    nd = "not_detected" if ctx["from_ocr"] else ""
    if not pkg.nutrition:
        if "fat_threshold_percent" in rule:
            return [Finding(**base, status=REVIEW, kind="nutrition_scope",
                            message="No nutrition panel was read. Confirm the product category, claims and any applicable exemption.")]
        return [Finding(**base, status=_missing_status(ctx), kind=nd, message="nutrition table " + _missing_msg(ctx))]

    unresolved = []
    reasons = []
    scope_evidence = {}
    cholesterol_note = ""
    if "fat_threshold_percent" in rule:
        threshold = rule["fat_threshold_percent"]
        total_fat = pkg.nutrition.get("total_fat", {})
        above = _above_fat_threshold(total_fat, threshold)
        source = ctx["animal_fat"]
        checks = [(rule["above_fat_threshold"], above)]
        cholesterol = False if above is False or source == "absent" else (above if source == "present" else None)
        checks.append((rule["above_threshold_with_animal_fat"], cholesterol))
        for names, applies in checks:
            for name in names:
                row = pkg.nutrition.get(name, {})
                if applies is True:
                    req.append(name)
                elif applies is None:
                    if has_nutrition_amount(row):
                        req.append(name)
                    else:
                        unresolved.append(name)
        if unresolved and above is None:
            reasons.append(f"confirm total fat by weight against the {threshold:g}% threshold")
        if source == "unknown" and set(unresolved).intersection(rule["above_threshold_with_animal_fat"]):
            reasons.append("confirm whether the formulation contains fat of animal origin")
            amount = total_fat.get("per_100g")
            if above is True and amount is not None:
                scope_evidence["total_fat_g_per_100g"] = amount
            scope_evidence["total_fat_threshold_percent"] = threshold
        if source == "absent" and above is True and not has_nutrition_amount(pkg.nutrition.get("cholesterol", {})):
            cholesterol_note = " The reviewer confirmed the formulation contains no animal-derived fat, so a cholesterol row is not required by this check."

    missing = [k for k in req if not has_nutrition_amount(pkg.nutrition.get(k, {}))]
    if missing:
        count = len(pkg.nutrition)
        detail = ", ".join(missing)
        return [Finding(**base, status=_missing_status(ctx), evidence={"missing_rows": missing, "rows_read": count},
                        message=f"{count} nutrient rows read. Check the artwork for applicable amounts: {detail}.")]
    if unresolved:
        amount = scope_evidence.get("total_fat_g_per_100g")
        fat_context = ""
        if amount is not None:
            threshold = scope_evidence["total_fat_threshold_percent"]
            fat_context = f"The artwork lists {amount:g} g of total fat per 100 g, above the {threshold:g}% threshold. "
        return [Finding(**base, status=REVIEW, kind="nutrition_scope",
                        evidence={"conditional_rows": unresolved, **scope_evidence},
                        message=f"{fat_context}To decide whether {', '.join(unresolved)} must be declared, {' and '.join(reasons)}.")]
    unreliable = [k for k in req if not pkg.nutrition[k]["reliable"]]
    consistent = pkg.nutrition_checks.get("energy_matches_macros") is True
    macro_inputs = {"energy", "carbohydrate", "protein", "total_fat"}
    if consistent:
        unreliable = [name for name in unreliable if name not in macro_inputs]
    if not unreliable:
        cross_checked = consistent and any(name in macro_inputs and not pkg.nutrition[name]["reliable"] for name in req)
        note = "" if not cross_checked else " (low-confidence digits cross-validated by the energy/macro check)"
        return [Finding(**base, status=PASS, message=f"Applicable nutrient amounts are present{note}.{cholesterol_note}")]
    return [Finding(**base, status=REVIEW, evidence={"low_confidence_rows": unreliable},
                    message=f"Rows read with low confidence: {', '.join(unreliable)}.")]


def check_customer_care(pkg, rule, vocab, ctx):
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    got = [f for f in (pkg.customer_care_phone, pkg.customer_care_email) if f.found]
    ev = {"phone": pkg.customer_care_phone.value, "email": pkg.customer_care_email.value}
    if got and all(f.reliable for f in got):
        return [Finding(**base, status=PASS, message="present", evidence=ev)]
    if got:
        return [Finding(**base, status=REVIEW, evidence=ev, message="read with low confidence - verify")]
    return [Finding(**base, status=_missing_status(ctx), message=_missing_msg(ctx),
                    kind="not_detected" if ctx["from_ocr"] else "")]


def check_date_order(pkg, rule, vocab, ctx):
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    if not (pkg.mfd.found and pkg.use_by.found):
        return []                              # presence rules already report the missing date
    m, u = _parse_date(str(pkg.mfd.value)), _parse_date(str(pkg.use_by.value))
    ev = {"mfd": pkg.mfd.value, "use_by": pkg.use_by.value}
    if not (m and u):
        if re.search(r"(?i)month|day|week|year|printed elsewhere|see ", f"{pkg.mfd.value} {pkg.use_by.value}"):
            return []                          # a shelf-life statement or 'see top of pack': there are no two dates to compare
        return [Finding(**base, status=REVIEW, evidence=ev, message="date format not understood - verify manually")]
    if u > m:
        return [Finding(**base, status=PASS, evidence=ev, message=f"{pkg.mfd.value} -> {pkg.use_by.value} ({(u - m).days} days shelf life)")]
    return [Finding(**base, status=FLAG, evidence=ev, message="use-by date is not after manufacturing date")]


def check_serving_count(pkg, rule, vocab, ctx):
    fields = (pkg.net_quantity, pkg.serving_size, pkg.servings_per_pack)
    if not all(f.found for f in fields):
        return []
    net, serving, count = (str(f.value).strip() for f in fields)
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"],
                evidence={"net_quantity": net, "serving_size": serving, "servings_per_pack": count})
    if not all(f.reliable for f in fields):
        return [Finding(**base, status=REVIEW, message="Verify the pack quantity, serving size, and servings per pack on the artwork.")]

    quantities = [QTY_RE.fullmatch(value) for value in (net, serving)]
    servings = SERVING_COUNT_RE.fullmatch(count)
    if not all(quantities) or not servings or any(len(value) > 32 for value in (net, serving, count)):
        return [Finding(**base, status=REVIEW, message="Confirm the printed serving count and use comparable weight or volume units.")]

    units = [_UNITS.get(match[2].lower(), match[2].lower()) for match in quantities]
    base_units = {"g": "g", "kg": "g", "ml": "ml", "l": "ml"}
    if base_units[units[0]] != base_units[units[1]]:
        return [Finding(**base, status=REVIEW, message="The pack quantity and serving size use different measurement types. Verify the serving count manually.")]

    pack_amount, serving_amount = (
        Decimal(match[1]) * (1000 if unit in ("kg", "l") else 1)
        for match, unit in zip(quantities, units)
    )
    declared = Decimal(servings[2])
    if min(pack_amount, serving_amount, declared) <= 0:
        return [Finding(**base, status=REVIEW, message="The pack quantity, serving size, and serving count must be positive for the calculation.")]

    calculated = pack_amount / serving_amount
    # Allow rounding to the printed precision for fractional or explicitly approximate counts.
    tolerance = Decimal(0)
    if servings[1] or "." in servings[2]:
        tolerance = Decimal("0.5").scaleb(declared.as_tuple().exponent)
    matches = abs(calculated - declared) <= tolerance
    base["evidence"]["calculated_servings"] = format(calculated, ".4g")
    calculation = f"{net} ÷ {serving} gives {calculated:.4g} servings. The artwork declares {count}."
    return [Finding(**base, status=PASS if matches else REVIEW, message=calculation,
                    kind="" if matches else "servings_mismatch")]


def check_nutrition_self_check(pkg, rule, vocab, ctx):
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    c = pkg.nutrition_checks
    if not c:
        return []
    failed = [k for k, v in c.items() if v is False]
    if failed:
        if "fat_components_le_total" in failed:
            total_row = pkg.nutrition["total_fat"]
            total = total_row[nutrition_amount_key(total_row)]
            failed[failed.index("fat_components_le_total")] = (
                f"saturated, monounsaturated and polyunsaturated fat add to {c['fat_components_sum_g']:g} g, "
                f"above the listed total fat of {total:g} g")
        return [Finding(**base, status=REVIEW, evidence=c, message="Check the nutrition values: " + "; ".join(failed))]
    if c.get("energy_matches_macros") is None:
        return [Finding(**base, status=REVIEW, evidence=c, message="could not evaluate (energy, carbohydrate, protein or fat missing)")]
    return [Finding(**base, status=PASS, evidence=c,
                    message=f"energy matches macros (estimated {c['energy_estimated_kcal']} kcal vs printed {pkg.nutrition['energy'][nutrition_amount_key(pkg.nutrition['energy'])]:g})")]


def check_claim_protein(pkg, rule, vocab, ctx):
    claims = [c for c in pkg.claims if c["claim"] == "protein_g"]
    if not claims:
        return []                              # no numeric protein claim detected -> rule not applicable
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    claimed = claims[0]["value"]
    row = pkg.nutrition.get("protein")
    if row and nutrition_amount_key(row) == "per_100ml":
        return [Finding(**base, status=REVIEW, message="table is per 100 ml; confirm the basis of the protein claim")]
    if not row or row["per_100g"] is None:
        return [Finding(**base, status=REVIEW, message=f"claim of {claimed:g} g found but no protein value in the table")]
    table = row["per_100g"]
    tol = max(vocab["tolerances"]["protein_claim_abs_g"], vocab["tolerances"]["protein_claim_rel"] * claimed)
    ev = {"claimed_g": claimed, "table_per_100g": table}
    if abs(claimed - table) <= tol:
        return [Finding(**base, status=PASS, evidence=ev, message=f"claim {claimed:g} g matches table {table:g} g")]
    return [Finding(**base, status=REVIEW, evidence=ev,
                    message=f"front claims {claimed:g} g protein but the table shows {table:g} g per 100 g "
                            f"(check whether the claim is per serve and the table per 100 g)")]


def check_no_added_sugar(pkg, rule, vocab, ctx):
    if not any(c["claim"] == "no_added_sugar" for c in pkg.claims):
        return []
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    reasons = []
    sugar_row = pkg.nutrition.get("added_sugars", {})
    added = sugar_row.get(nutrition_amount_key(sugar_row))
    if added is not None and added > 0:
        reasons.append(f"table lists added sugars {added:g} g")
    words = vocab["vocab"]["added_sugar_words"]
    hits = sorted({orig.strip() for orig in (pkg.ingredients.value or []) if any(w in norm(orig) for w in words)})
    if hits:
        reasons.append("ingredients include: " + ", ".join(hits))
    if reasons:
        return [Finding(**base, status=REVIEW, evidence={"reasons": reasons}, message="; ".join(reasons))]
    if not pkg.ingredients.reliable:
        return [Finding(**base, status=REVIEW, kind="not_detected", message="ingredient list not read reliably - cannot verify the claim")]
    if added is None:
        return [Finding(**base, status=REVIEW, message="no 'Added Sugars' row found - cannot verify the claim")]
    return [Finding(**base, status=PASS, message="no added-sugar ingredients found and table shows 0 g added sugars")]


def check_claim_vs_ingredients(pkg, rule, vocab, ctx):
    """
    A claim such as "No palm oil" / "No preservatives" / "Gluten free" must not be contradicted by the
    ingredient list. Configured in rules.yaml: claim, words (substrings of normalised ingredient text),
    optional patterns (regexes on the same text). Never FLAG: a hit is something to review, not a verdict.
    """
    if not any(c["claim"] == rule["claim"] for c in pkg.claims):
        return []
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    words, patterns = rule.get("words", []), [re.compile(p) for p in rule.get("patterns", [])]
    hits = sorted({orig.strip() for orig in (pkg.ingredients.value or [])
                   if any(w in norm(orig) for w in words) or any(p.search(norm(orig)) for p in patterns)})
    if hits:
        return [Finding(**base, status=REVIEW, evidence={"ingredients": hits},
                        message="ingredients include: " + ", ".join(hits))]
    if not pkg.ingredients.reliable:
        return [Finding(**base, status=REVIEW, kind="not_detected",
                        message="ingredient list not read reliably - cannot verify the claim")]
    return [Finding(**base, status=PASS, message="no conflicting ingredient found in the ingredient list")]


def check_allergen_consistency(pkg, rule, vocab, ctx):
    base = dict(rule_id=rule["id"], category=rule["category"], title=rule["title"])
    cats = vocab["vocab"]["allergens"]
    declared = {c for c, words in cats.items() for d in (pkg.allergen_declaration.value or []) if d == c or d in words}
    if not pkg.ingredients.reliable:
        return [Finding(**base, status=REVIEW, kind="not_detected", evidence={"declared": sorted(declared)},
                        message="ingredient list not read reliably - cannot verify allergens against ingredients")]
    items = _ingredient_items(pkg)
    needed = {c for c, words in cats.items() if any(w in i for i in items for w in words)}
    undeclared = sorted(needed - declared)
    ev = {"in_ingredients": sorted(needed), "declared": sorted(declared)}
    if isinstance(pkg.allergen_declaration, AllergenStatement) and pkg.allergen_declaration.precautionary and needed - set(pkg.allergen_declaration.direct):
        return [Finding(**base,status=REVIEW,evidence=ev,
                        message="A precautionary statement was read. Check ingredient allergens against a direct declaration.")]
    if not pkg.allergen_declaration.reliable and (pkg.allergen_declaration.found or (not needed and ctx["from_ocr"])):
        return [Finding(**base,status=REVIEW,evidence=ev,
                        message="Allergen declaration unread or uncertain; check the artwork.")]
    if not needed:
        return [Finding(**base, status=PASS, evidence=ev, message="no common allergens found in ingredients")]
    if not pkg.allergen_declaration.found:
        return [Finding(**base, status=_missing_status(ctx), evidence=ev,
                        message=(f"ingredients contain {', '.join(sorted(needed))} but no allergen declaration was read "
                                 f"(it may not have been read by OCR: verify on the artwork)" if ctx["from_ocr"] else
                                 f"ingredients contain {', '.join(sorted(needed))} but the allergen declaration is missing"))]
    if undeclared:
        return [Finding(**base, status=REVIEW, evidence=ev,
                        message=f"ingredients suggest {', '.join(undeclared)} but "
                                f"{'it is' if len(undeclared) == 1 else 'they are'} not in the declaration")]
    return [Finding(**base, status=PASS, evidence=ev, message=f"declaration covers: {', '.join(sorted(needed))}")]


CHECKS: Dict[str, Callable] = {
    "presence": check_presence,
    "nutrition_table_complete": check_nutrition_table_complete,
    "customer_care": check_customer_care,
    "date_order": check_date_order,
    "nutrition_self_check": check_nutrition_self_check,
    "serving_count": check_serving_count,
    "claim_protein": check_claim_protein,
    "no_added_sugar": check_no_added_sugar,
    "claim_vs_ingredients": check_claim_vs_ingredients,
    "allergen_consistency": check_allergen_consistency,
}

OCR_DEPENDENCIES = {
    "customer_care": ("customer_care_phone", "customer_care_email"),
    "date_order": ("mfd", "use_by"),
    "nutrition_table_complete": ("nutrition.",),
    "nutrition_self_check": ("nutrition.",),
    "serving_count": ("net_quantity", "serving_size", "servings_per_pack"),
    "claim_protein": ("nutrition.protein.per_100g", "nutrition.protein.per_100ml"),
    "no_added_sugar": ("ingredients", "nutrition.added_sugars.per_100g", "nutrition.added_sugars.per_100ml"),
    "claim_vs_ingredients": ("ingredients",),
    "allergen_consistency": ("ingredients", "allergen_declaration"),
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_rules(path: str = DEFAULT_RULES) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for r in cfg["rules"]:
        if r["type"] not in CHECKS:
            raise ValueError(f"rule {r.get('id')}: unknown type '{r['type']}'")
    return cfg


def run_rules(pkg: StructuredPackage, rules_path: str = DEFAULT_RULES, from_ocr: bool = True,
              animal_fat: str = "unknown", ocr_comparison=None, preprint: bool = False) -> VerificationReport:
    """
    from_ocr=True  : input came (even partly) from OCR -> undetected fields become REVIEW.
    from_ocr=False : exact text-layer input -> undetected fields are FLAG.
    """
    cfg = load_rules(rules_path)
    if animal_fat not in ("unknown", "absent", "present"):
        raise ValueError("Unknown animal fat option")
    ctx = {"from_ocr": from_ocr, "animal_fat": animal_fat, "preprint": preprint}
    findings: List[Finding] = []
    pending = {key: entry for key, entry in (ocr_comparison or {}).items() if entry["status"] in PENDING}
    for rule in cfg["rules"]:
        if rule.get("enabled", True):
            checked = CHECKS[rule["type"]](pkg, rule, cfg, ctx)
            dependencies = OCR_DEPENDENCIES.get(rule["type"], (rule.get("field"),))
            affected = {
                key: entry for key, entry in pending.items()
                if any(dep and (key == dep or (dep.endswith(".") and key.startswith(dep))) for dep in dependencies)
            }
            if checked and affected:
                checked = [Finding(rule_id=rule["id"], category=rule["category"], title=rule["title"],
                                   status=REVIEW, kind="ocr_comparison", evidence=affected,
                                   message="Compare with the artwork before deciding: " +
                                           ", ".join(entry["label"] for entry in affected.values()) + ".")]
            findings += checked
    counts = {s: sum(1 for f in findings if f.status == s) for s in (PASS, FLAG, REVIEW)}
    n_read, n_total, missing = read_coverage(pkg)
    overall = _overall(counts)
    if from_ocr and n_read / n_total < MIN_READ_FRACTION:
        overall = UNREADABLE                    # garbage in: do not present a detailed-looking review of it
    notes = []
    if preprint:
        notes.append("Pre-print artwork review. Verify production-coded values on the finished pack.")
    if animal_fat != "unknown":
        notes.append(f"Reviewer supplied formulation detail: fat of animal origin {animal_fat}.")
    if from_ocr:
        notes.append("Input was read by OCR: fields reported as 'not detected' may exist on the artwork but were not read.")
    notes.append("Automated checks only - not a legal or regulatory approval.")
    return VerificationReport(findings=findings, overall=overall, counts=counts, notes=notes,
                              coverage={"read": n_read, "total": n_total, "missing": missing})
