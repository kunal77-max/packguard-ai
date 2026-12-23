"""
explainer.py
------------
Point 12-13 of the project overview: the AI/NLP layer = Explanation and Assistance.

It runs AFTER the Rule Engine. It receives findings and writes a human-readable explanation and a
recommendation for each non-PASS finding. It never changes a status and never makes a compliance
decision (the Rule Engine owns verification).

Two explainers share one interface:
  * TemplateExplainer - deterministic, offline, always available. Also the fallback.
  * LLMExplainer      - asks a language model for friendlier wording, but every answer is validated:
        - must be JSON with 'explanation' and 'recommendation'
        - every number it mentions must already appear in the finding (no invented values)
        - must not use legal-verdict language (illegal, non-compliant, violates, approved ...)
    If validation fails, or the call errors, the TemplateExplainer text is used instead.
"""

import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional

from .rule_engine import Finding, VerificationReport, PASS

BANNED = re.compile(r"\b(illegal|unlawful|non-?compliant|violat\w*|approved|guarantee\w*|legally)\b", re.I)
NUM = re.compile(r"\d+(?:\.\d+)?")
ALWAYS_OK_NUMBERS = {"100"}          # "per 100 g" is ubiquitous wording, not a claimed value

SYSTEM_PROMPT = """You write short explanations for a food-packaging pre-print checker.
You receive ONE finding produced by a deterministic rule engine. Your job is only to explain it
in plain language and recommend what the packaging team should check before printing.

Rules you must follow:
- Use only the facts and numbers in the finding. Never add, estimate or invent values.
- Never change or dispute the status. Never say the product is legal, illegal, compliant,
  non-compliant, approved or violating anything. You are not a regulator.
- Describe a REVIEW as something to verify, and a FLAG as information to add.
- If the finding says text may not have been read by OCR, say the team should check the artwork.
- 1-2 sentences for the explanation, 1-2 sentences for the recommendation.
Reply with JSON only: {"explanation": "...", "recommendation": "..."}"""


@dataclass
class Explanation:
    rule_id: str
    title: str
    status: str
    explanation: str
    recommendation: str
    source: str            # "template" | "llm" | "template_fallback"

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Deterministic explainer
# ---------------------------------------------------------------------------

class TemplateExplainer:
    def explain(self, f: Finding) -> Explanation:
        e, r = self._text(f)
        return Explanation(f.rule_id, f.title, f.status, e, r, "template")

    @staticmethod
    def _text(f: Finding):
        ev, rid = f.evidence or {}, f.rule_id
        ocr_hint = " Check the artwork directly." if "OCR" in f.message else ""

        if rid == "C03":
            return (f"The front of the pack claims {ev.get('claimed_g'):g} g protein, but the nutrition table "
                    f"shows {ev.get('table_per_100g'):g} g per 100 g.",
                    "Review the values before printing: confirm whether the claim is per serve or per 100 g, "
                    "and correct the claim or the table so they agree.") if ev else (f.message, "Verify the protein claim and table.")
        if rid == "C04":
            reasons = "; ".join(ev.get("reasons", [])) or f.message
            return (f'The pack says "No added sugar", but the checker found a possible inconsistency: {reasons}.',
                    'Review the claim against the ingredient list and the "Added Sugars" row before printing; '
                    "reword or remove the claim if it cannot be supported.")
        if rid == "C05":
            if ev.get("in_ingredients") and ev.get("declared") is not None and "not in the declaration" in f.message:
                return ("The allergen declaration appears to be incomplete: " + f.message + ".",
                        "Check the ingredient list against the allergen declaration and add any missing allergen.")
            return (f.message[0].upper() + f.message[1:] + ".",
                    "Confirm the ingredient list is complete and legible, then re-run the check.")
        if rid == "C01":
            return (f"The dates look inconsistent: manufacturing {ev.get('mfd')}, use-by {ev.get('use_by')}.",
                    "Correct the manufacturing or use-by date so the use-by date is later.")
        if rid == "C02":
            return ("The nutrition values do not add up with each other, so a figure may be misread or wrong on the artwork. "
                    f"Detail: {f.message}.",
                    "Re-check the nutrition table values against the source nutrition data.")
        if rid == "C09":
            return (f.message, "Check the net quantity, serving size, and servings per pack against the product specification before printing.")
        if rid == "R03" and f.kind == "nutrition_scope":
            if ev.get("conditional_rows") == ["cholesterol"]:
                return ("Cholesterol labelling depends on the source of the fat in the formulation.",
                        "Check the approved product specification and record the decision under Optional formulation details.")
            return (f.message, "Check the product specification and record the applicable conditions.")
        if rid == "R03" and "rows_read" in ev:
            return (f"The table was detected. The configured checklist also looks for: {', '.join(ev['missing_rows'])}.",
                    "Compare those rows with the artwork and confirm which checklist items apply to this product.")
        if rid == "R03":
            miss = ev.get("missing_rows") or ev.get("low_confidence_rows")
            return (f"The nutrition table is incomplete or hard to read: {f.message}.",
                    f"Make sure these rows are present and legible: {', '.join(miss)}." if miss
                    else "Make sure the nutrition table is present and legible.")

        # generic: mandatory-information (presence) rules
        t = _nice(f.title)
        if f.kind == "uncertain_stamp":
            return ("The printed label is present, but the stamp could not be verified.",
                    "Read the inkjet characters on the original or upload a sharp close-up of the complete box.")
        if f.kind == "ambiguous_title":
            return ("The artwork has separate prominent headings. One may be the brand.",
                    "Check both headings on the front panel and confirm the product name against the proof.")
        if f.kind == "blank_label":
            return (f"The label for {t} is printed but no value was found next to it.",
                    f"If {t} is applied at packing (for example by inkjet), make sure that area is reserved and "
                    "clear; otherwise print the value on the artwork.")
        if f.kind == "not_detected":
            return (f"{t[0].upper() + t[1:]} was not found in the text that was read. This can be a reading problem "
                    "(low resolution, small or stylised text, a sideways panel) and not a missing item.",
                    f"Check the artwork for {t}. If it is there, upload a text-based PDF export or a higher-resolution "
                    "image so it can be read.")
        if f.status == "FLAG":
            return (f"Required information is missing: {t}.", f"Add {t} to the packaging.")
        if "confidence" in f.message and "value" in ev:
            val = ", ".join(map(str, ev["value"])) if isinstance(ev["value"], (list, tuple)) else ev["value"]
            return (f"The text for {t} was detected but was hard to read "
                    f"(OCR confidence {ev.get('confidence')}); it was read as: {val}.",
                    f"Check {t} on the artwork: it must be printed clearly and read exactly as intended.")
        return (f"{t[0].upper() + t[1:]} could not be confirmed on the artwork ({f.message}).",
                f"Make sure {t} appears on the artwork and is legible." + ocr_hint)


def _nice(title: str) -> str:
    """Title in running text: lower-case the first word unless it is an acronym ('MRP', 'FSSAI')."""
    first, _, rest = title.partition(" ")
    first = first if (len(first) > 1 and first.isupper()) else first[:1].lower() + first[1:]
    return (first + " " + rest).strip()


# ---------------------------------------------------------------------------
# LLM explainer (validated)
# ---------------------------------------------------------------------------

def _numbers(text: str) -> set:
    return set(NUM.findall(text))


def validate_llm_output(raw: str, f: Finding) -> Optional[dict]:
    """Return {'explanation','recommendation'} if the model output is acceptable, else None."""
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else None
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k].strip()
                                             for k in ("explanation", "recommendation")):
        return None
    text = data["explanation"] + " " + data["recommendation"]
    if BANNED.search(text):
        return None
    allowed = _numbers(json.dumps({"m": f.message, "e": f.evidence, "t": f.title}, default=str)) | ALWAYS_OK_NUMBERS
    if not _numbers(text) <= allowed:
        return None                       # model mentioned a number that is not in the finding
    return {"explanation": data["explanation"].strip(), "recommendation": data["recommendation"].strip()}


class LLMExplainer:
    """
    complete(system, user) -> str   is any function that calls a model (keeps this testable offline).
    Use `anthropic_complete()` for the Anthropic API.
    """

    def __init__(self, complete: Callable[[str, str], str], fallback: Optional[TemplateExplainer] = None):
        self.complete = complete
        self.fallback = fallback or TemplateExplainer()

    def explain(self, f: Finding) -> Explanation:
        payload = {"rule_id": f.rule_id, "title": f.title, "status": f.status,
                   "message": f.message, "evidence": f.evidence}       # one finding only - nothing else leaves the engine
        try:
            raw = self.complete(SYSTEM_PROMPT, json.dumps(payload, default=str))
            ok = validate_llm_output(raw, f)
        except Exception:                                              # network/API/anything -> deterministic text
            ok = None
        if ok:
            return Explanation(f.rule_id, f.title, f.status, ok["explanation"], ok["recommendation"], "llm")
        fb = self.fallback.explain(f)
        fb.source = "template_fallback"
        return fb


def anthropic_complete(model: Optional[str] = None, max_tokens: int = 300) -> Callable[[str, str], str]:
    """Build a `complete` function for the Anthropic API (needs `pip install anthropic` and ANTHROPIC_API_KEY)."""
    import anthropic                                   # imported lazily so the package works without it
    client = anthropic.Anthropic()
    model = model or os.environ.get("PACKGUARD_MODEL", "claude-sonnet-5-5")

    def complete(system: str, user: str) -> str:
        msg = client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                     messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    return complete


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def explain_report(report: VerificationReport, explainer=None) -> Dict[str, Explanation]:
    """Explain every non-PASS finding. Returns {rule_id: Explanation}. The report itself is never modified."""
    explainer = explainer or TemplateExplainer()
    return {f.rule_id: explainer.explain(f) for f in report.findings if f.status != PASS}
