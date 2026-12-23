"""
structurer.py
-------------
Point 5 of the project overview: turn OCR text blocks into structured
fields the Rule Engine can validate.

Input : List[TextBlock]-like objects (.text, .confidence, .bbox) per page.
Output: StructuredPackage (plain dataclasses, JSON-serialisable).

Design lessons from real samples (Noice Date Bites photos):
  * OCR drops spaces and misspells labels ("Totol Sugors", "Contoins NutsMilk")
    -> every label match is FUZZY and runs on a normalised string.
  * Table rows arrive as separate blocks (label, value, value)
    -> rows are rebuilt from bounding-box geometry, not reading order.
  * Some text (ingredients on a coloured panel, stylised front text) reads badly
    -> every field carries a confidence; unreliable fields are marked so the
    Rule Engine can emit REVIEW ("could not read reliably") instead of a
    false FLAG ("missing") or a false PASS.

This module extracts only. It never decides PASS / FLAG (that is the Rule Engine).
"""

import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict

from rapidfuzz import fuzz

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

NUTRIENTS = {  # canonical key -> normalised label to fuzzy-match against
    "energy": "energy",
    "protein": "protein",
    "carbohydrate": "carbohydrate",
    "total_sugars": "totalsugars",
    "added_sugars": "addedsugars",
    "dietary_fibre": "dietaryfibre",
    "monounsaturated_fat": "monounsaturatedfat",
    "polyunsaturated_fat": "polyunsaturatedfat",
    "total_fat": "totalfat",
    "saturated_fat": "saturatedfat",
    "trans_fat": "transfat",
    "cholesterol": "cholesterol",
    "sodium": "sodium",
}
LABEL_MATCH_MIN = 70           # fuzz.ratio threshold for nutrient labels
KEYWORD_MATCH_MIN = 80         # fuzz.partial_ratio threshold for other labels
RELIABLE_CONFIDENCE = 0.80     # below this a field is marked reliable=False
# allergen words looked for inside an allergen STATEMENT, and the category each one reports as
ALLERGEN_WORDS = {"milk": "milk", "nuts": "nuts", "treenut": "nuts", "peanut": "peanut", "groundnut": "peanut",
                  "soy": "soy", "soya": "soy", "wheat": "wheat", "gluten": "gluten", "egg": "egg", "fish": "fish",
                  "shellfish": "shellfish", "crustacean": "shellfish", "sesame": "sesame", "almond": "almond",
                  "cashew": "cashew", "pistachio": "pistachio", "walnut": "walnut", "hazelnut": "hazelnut",
                  "mustard": "mustard", "celery": "celery", "lupin": "lupin", "sulphite": "sulphite",
                  "sulfite": "sulphite"}

NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
DATE_RE = re.compile(r"\b(\d{2}[/\-.]\d{2}[/\-.]\d{2,4})\b")
FSSAI_RE = re.compile(r"(?<!\d)\d{14}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[- ]?)?(?:0\d{2,4}[- ]?\d{6,8}|1[- ]?800[- ]?\d{3}[- ]?\d{3,4}|1800[- ]?\d{6,7})(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
QTY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|gms?|grams?|g|ml|ltrs?|litres?|l)\b", re.I)
# a short block of digits plus up to 3 characters ("909", "90 q", "9Og"): a quantity whose unit the OCR garbled
LOOSE_QTY_RE = re.compile(r"^\W*\d{1,4}(?:\.\d+)?\s*[A-Za-z0-9]{0,3}\W*$")
_UNITS = {"gm": "g", "gms": "g", "gram": "g", "grams": "g", "ltr": "l", "ltrs": "l", "litre": "l", "litres": "l"}
SERVING_COUNT_RE = re.compile(r"(?:(about|approx(?:imately)?\.?)\s*)?(\d+(?:\.\d+)?)(?![\d.])", re.I)
SERVING_LABELS = {
    "serving_size": (r"\b(?:serving|serve)\s*size\b", QTY_RE),
    "servings_per_pack": (
        r"\b(?:(?:no\.?|number)\s*(?:of\s*)?(?:servings|serves)|"
        r"(?:servings|serves)\s+per\s+(?:pack(?:age)?|container))\b",
        SERVING_COUNT_RE,
    ),
}


def _qty_text(text):
    m = QTY_RE.search(text)
    unit = m.group(2).lower()
    return f"{m.group(1)}{_UNITS.get(unit, unit)}"
MONEY_RE = re.compile(r"^\W*\d{1,6}\.\d{2}\W*$")

# --- label and value in ONE text line ("MFD: 16/07/2026", "Net Wt. 120 g"): the normal case in design-tool PDFs
MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
DATE_ANY = (r"(?:\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{2,4}"       # 16/07/2026, 16-07-26
            r"|\d{1,2}\s*[/\-.]\s*\d{4}"                                 # 07/2026
            r"|(?:\d{1,2}\s*)?" + MONTHS + r"[\s,.\-/]*\d{2,4})")           # 16 JUL 2026, JUL 2026
_L_MFD = r"(?:mfd|mfg|m\.f\.d|manufactur\w*(?:\s*date)?|date\s*of\s*manufactur\w*|pkd(?:\s*on)?|packed(?:\s*on)?|packing\s*date|date\s*of\s*packing)"
_L_USE = r"(?:use\s*by|use\s*before|best\s*before|expiry(?:\s*date)?|expires?|exp\.?)"
INLINE = {
    "batch_number": re.compile(r"(?i)\b(?:batch|lot)\s*(?:no|number|nr|#)?\.?\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-/]{3,})"),
    "mfd": re.compile(r"(?i)\b" + _L_MFD + r"\b\.?\s*[:\-]?\s*(" + DATE_ANY + ")"),
    "use_by": re.compile(r"(?i)\b" + _L_USE + r"\b\.?\s*[:\-]?\s*(" + DATE_ANY + ")"),
    "mrp": re.compile(r"(?i)\b(?:mrp|m\.\s*r\.\s*p\.?|maximum\s*retail\s*price)\b[^0-9\n]{0,25}?(\d{1,6}(?:\.\d{1,2})?)\b"),
    "net_quantity": re.compile(r"(?i)\b(?:net\s*(?:wt|weight|quantity|qty|content|contents|volume)s?|n\.?\s*wt)\b\.?\s*[:\-]?"
                               r"\s*(?:approx\.?\s*)?(\d+(?:\.\d+)?)\s*(kg|gms?|grams?|g|ml|ltrs?|litres?|l)\b"),
}
# "Best before 6 months from the date of manufacture": a shelf-life statement instead of a printed date
SHELF_LIFE = re.compile(r"(?i)\b(?:best\s*before|use\s*by|use\s*before|expiry|expires?)\b[^.;\n]{0,60}?(\d{1,2})\s*(month|day|week|year)s?")
# "Batch No., MFG date and MRP: see top of pack": variable data is declared to be printed elsewhere
SEE_PACK = re.compile(r"(?i)\b(?:see|refer|printed|embossed|marked|stamped|available|given)\s+(?:on\s+|at\s+|in\s+)?(?:the\s+)?"
                      r"(?:top|bottom|back|front|side|flap|seal|crimp|lid|base|neck|shoulder|pack|package)\b")
SEE_LABELS = {"batch_number": r"batch|\blot\b", "mfd": r"mfd|mfg|manufactur|pkd|packed|packing",
              "use_by": r"use\s*by|use\s*before|best\s*before|expiry|\bexp\b", "mrp": r"mrp|m\.\s*r\.\s*p|retail"}


# ---------------------------------------------------------------------------
# Output shapes
# ---------------------------------------------------------------------------

@dataclass
class Field:
    value: object = None
    confidence: float = 0.0
    reliable: bool = False   # False -> Rule Engine should say REVIEW, not PASS/FLAG
    found: bool = False
    label_seen: bool = False  # the label ("BATCH No.") was read but no value followed it (variable data not printed yet?)

    @property
    def seen(self) -> bool:
        """Something was read for this field: the value, or at least its label."""
        return self.found or self.label_seen


@dataclass
class StampReview(Field):
    reason: str = ""


@dataclass
class AllergenStatement(Field):
    wording: str = ""
    precautionary: bool = False
    direct: List[str] = field(default_factory=list)


@dataclass
class UnresolvedTitle(Field):
    """Legible competing headings. Neither has been identified as the product name."""
    candidates: List[str] = field(default_factory=list)

    @property
    def seen(self) -> bool:
        return bool(self.candidates)


@dataclass
class StructuredPackage:
    product_name: Field = field(default_factory=Field)
    ingredients: Field = field(default_factory=Field)           # value: List[str]
    allergen_declaration: Field = field(default_factory=Field)  # value: List[str]
    nutrition: Dict[str, dict] = field(default_factory=dict)    # key -> {per_100g, rda_pct, confidence}
    fssai_numbers: Field = field(default_factory=Field)         # value: List[str]
    batch_number: Field = field(default_factory=Field)
    mfd: Field = field(default_factory=Field)
    use_by: Field = field(default_factory=Field)
    mrp: Field = field(default_factory=Field)
    net_quantity: Field = field(default_factory=Field)
    serving_size: Field = field(default_factory=Field)
    servings_per_pack: Field = field(default_factory=Field)
    customer_care_phone: Field = field(default_factory=Field)
    customer_care_email: Field = field(default_factory=Field)
    claims: List[dict] = field(default_factory=list)            # {claim, confidence, source}
    nutrition_checks: dict = field(default_factory=dict)        # arithmetic self-consistency (see check_nutrition)
    page_roles: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Geometry / text helpers
# ---------------------------------------------------------------------------

def norm(s: str) -> str:
    """Lowercase, drop everything except letters/digits (OCR spacing is unreliable)."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


class Blk:
    """Block with geometry derived once."""
    def __init__(self, b):
        self.text, self.conf, self.raw = b.text, float(b.confidence), b
        xs = [p[0] for p in b.bbox]
        ys = [p[1] for p in b.bbox]
        self.x0, self.x1, self.y0, self.y1 = min(xs), max(xs), min(ys), max(ys)
        self.xc, self.yc = (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2
        self.h = self.y1 - self.y0
        self.n = norm(self.text)


def _field(value, conf):
    return Field(value=value, confidence=round(conf, 2), reliable=conf >= RELIABLE_CONFIDENCE, found=True)


def _find_label(blocks, keyword, min_score=KEYWORD_MATCH_MIN):
    """Best fuzzy match of a normalised keyword inside block text; None if weak."""
    k = norm(keyword)
    best, best_s = None, 0
    for b in blocks:
        if len(b.n) < max(3, len(k) - 2):
            continue
        s = fuzz.partial_ratio(k, b.n)
        if s >= min_score and s > best_s:
            best, best_s = b, s
    return best


def _value_right(blocks, label, pattern=None, tol=0.8):
    """Nearest block to the right of `label` on the same row (optionally matching `pattern`)."""
    cands = [b for b in blocks
             if b is not label and b.x0 >= label.x0 + 0.5 * (label.x1 - label.x0)
             and abs(b.yc - label.yc) <= tol * max(label.h, b.h)]
    if pattern:
        cands = [b for b in cands if pattern.search(b.text)]
    return min(cands, key=lambda b: abs(b.x0 - label.x1)) if cands else None


# ---------------------------------------------------------------------------
# Page classification (answers the "which page is front/back" TODO)
# ---------------------------------------------------------------------------

BACK_KEYWORDS = ["ingredients", "nutritional", "nutrition", "fssai", "batch", "mfd",
                 "manufactured", "marketed", "allergen", "netweight", "storage", "customercare"]


def classify_page(blocks) -> str:
    text = "".join(b.n for b in blocks)
    score = sum(1 for k in BACK_KEYWORDS if k in text or fuzz.partial_ratio(k, text) >= 90)
    return "back" if score >= 3 else "front"


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------

_CELL_NUMBER = r"(?:(?:[<>]=?|[≤≥])\s*)?\d+(?:[.,]\d+)?"
_CELL_TOKEN = rf"(?:{_CELL_NUMBER}|[-–—])"
_ROW_TAIL = re.compile(rf"^(?P<label>.*?[A-Za-z)%(])\s+(?P<vals>{_CELL_TOKEN}(?:\s+{_CELL_TOKEN}){{0,2}})\s*$")
NUTRITION_VALUE = re.compile(_CELL_NUMBER)
_NUTRIENT_ALIASES = {"totalcarbohydrate": "carbohydrate", "totalcarbohydrates": "carbohydrate",
                     "dietaryfiber": "dietary_fibre", "fibre": "dietary_fibre", "fiber": "dietary_fibre",
                     "monounsaturated": "monounsaturated_fat", "polyunsaturated": "polyunsaturated_fat"}


def _nutrient_key(text):
    text = re.sub(r"(?i)not\s+more\s+than|not\s+exceeding|at\s+most", "", text)
    n = re.sub(r"(?:kcal|kcol|mg|g)$", "", norm(text))
    if len(n) < 4:
        return None
    if n in _NUTRIENT_ALIASES:
        return _NUTRIENT_ALIASES[n]
    score, key = max((fuzz.ratio(n, t), k) for k, t in NUTRIENTS.items())
    return key if score >= LABEL_MATCH_MIN else None


def _split_row_blocks(blocks):
    """
    Text-layer PDFs often keep a whole table row as ONE string ("Energy (kcal)     476.0     23.8"). Split such a
    block into a label block and one block per number, placed along the original box in proportion to character
    position, so the geometry-based row logic below treats it like OCR output. Other blocks pass through.
    """
    out = []
    for b in blocks:
        m = _ROW_TAIL.match(b.text.strip()) if len(b.text) > 6 else None
        if not m:
            out.append(b)
            continue
        lab = m.group("label")
        if not _nutrient_key(lab):
            out.append(b)
            continue
        text = b.text.strip()
        cw = (b.x1 - b.x0) / max(len(b.text), 1)
        off = b.text.find(text[:1]) if text else 0

        def piece(t, c0, c1):
            x0, x1 = b.x0 + (off + c0) * cw, b.x0 + (off + c1) * cw
            return Blk(type("P", (), {"text": t, "confidence": b.conf,
                                      "bbox": ((x0, b.y0), (x1, b.y0), (x1, b.y1), (x0, b.y1))})())
        out.append(piece(lab, 0, len(lab)))
        for t in NUTRITION_VALUE.finditer(m.group("vals")):
            c0 = m.start("vals") + t.start()
            out.append(piece(t.group(0), c0, c0 + len(t.group(0))))
    return out


_BASIS = re.compile(r"(?:amount|nutrient)?per1[o0]{2}(ml|g)$")


def _nutrition_headers(blocks):
    basis = next((b for b in blocks if _BASIS.fullmatch(b.n)), None)
    amount = "per_100ml" if basis and basis.n.endswith("ml") else "per_100g"
    headers = {}
    if basis:
        headers[amount] = basis
    # "RDA % per serve" can be split over two lines. Only a separate serving
    # heading in a distinct column identifies an actual per-serving amount.
    band = [b for b in blocks if basis is None or abs(b.yc - basis.yc) <= 2 * max(basis.h, b.h)]
    rda = next((b for b in band if b.n.startswith("rda") and len(b.n) <= 18), None)
    if rda:
        headers["rda_pct"] = rda
    for b in band:
        if b.n not in ("serve", "serving", "perserve", "perserving", "amountperserving"):
            continue
        if rda and abs(rda.xc - b.xc) < max(b.h, rda.h):
            continue
        headers["per_serve"] = b
        break
    return amount, headers


def nutrition_amount_key(row):
    return row.get("amount_key", "per_100g")


def has_nutrition_amount(row):
    key = nutrition_amount_key(row)
    return (row.get(key) is not None or key in row.get("printed", {})
            or "per_serve" in row.get("printed", {}))


def nutrition_columns(table):
    keys = {key for row in table.values() for key in row.get("columns", ("per_100g", "rda_pct"))}
    labels = {"per_100g": "Per 100 g", "per_100ml": "Per 100 ml", "per_serve": "Per serving",
              "rda_pct": "RDA % per serving"}
    return {k: label for k, label in labels.items() if k in keys}


def extract_nutrition(blocks) -> Dict[str, dict]:
    """Associate cells by printed row and header position. Preserve limits as text."""
    blocks = _split_row_blocks(blocks)
    amount, headers = _nutrition_headers(blocks)
    basis = headers.get(amount)
    max_label_x = basis.x0 if basis and not basis.n.startswith("nutrient") else float("inf")
    nums = [b for b in blocks if NUTRITION_VALUE.fullmatch(b.text.strip())]
    table, used = {}, set()
    for b in blocks:
        if b.xc > max_label_x or len(b.n) < 4:
            continue
        key = _nutrient_key(b.text)
        if not key or key in table:
            continue
        center = b.yc
        if b.n in ("monounsaturated", "polyunsaturated"):
            tail = next((t for t in blocks if t.n in ("fat", "fatg") and abs(t.x0 - b.x0) <= b.h
                         and b.yc < t.yc <= b.yc + 1.5 * b.h), None)
            if tail:
                center = (b.yc + tail.yc) / 2
        row = sorted((n for n in nums if n not in used and n.x0 > b.x1
                      and abs(n.yc - center) <= 0.7 * max(b.h, n.h)), key=lambda n: n.x0)
        if not row:
            continue
        cells = {}
        if len(headers) >= 2 and basis:
            # Blank cells must stay blank. Snap to column centres independently
            # of how many values survive OCR on this particular row.
            for n in row:
                col = min(headers, key=lambda k: abs(n.xc - headers[k].xc))
                distance = abs(n.xc - headers[col].xc)
                pitch = min(abs(v.xc - headers[col].xc) for k, v in headers.items() if k != col)
                if distance <= 0.65 * pitch and (col not in cells or distance < abs(cells[col].xc - headers[col].xc)):
                    cells[col] = n
        elif "per_serve" in headers and not basis:
            if len(headers) == 1:
                cells["per_serve"] = row[0]
            else:
                for n in row:
                    col = min(headers, key=lambda k: abs(n.xc - headers[k].xc))
                    cells.setdefault(col, n)
        else:
            cells[amount] = row[0]
            if len(row) == 2 and "rda_pct" in headers:
                cells["rda_pct"] = row[1]
        if not cells:
            continue
        used.update(cells.values())
        printed = {col: n.text.strip().replace(" ", "").replace(",", ".") for col, n in cells.items()}
        # A printed upper bound is not an exact measurement. Attach only to
        # the amount column, never to a neighbouring RDA percentage.
        qualifiers = [q for q in blocks if re.search(r"(?i)not\s+more\s+than|not\s+exceeding|at\s+most", q.text)
                      and abs(q.yc - center) <= 0.7 * max(q.h, b.h)
                      and amount in cells and q.x0 < cells[amount].x0]
        if qualifiers and amount in printed and NUM_RE.fullmatch(printed[amount]):
            printed[amount] = "<=" + printed[amount]
        conf = min([b.conf] + [n.conf for n in cells.values()] + [q.conf for q in qualifiers])
        result = {"per_100g": None, "rda_pct": None, "amount_key": amount, "printed": printed,
                  "columns": list(dict.fromkeys([*headers, *cells])),
                  "confidence": round(conf, 2), "reliable": conf >= RELIABLE_CONFIDENCE and (amount in cells or "per_serve" in cells)}
        if key == "total_fat":
            # The ordinary display defaults to per 100 g when no header was detected.
            # A percent-by-weight decision needs positive evidence of the unit and basis.
            result["confirmed_grams_per_100g"] = bool(
                basis and amount == "per_100g" and basis.conf >= RELIABLE_CONFIDENCE
                and re.search(r"(?<![a-z])g(?:ram[s]?)?\s*\)?\s*$", b.text, re.I)
            )
        for col, value in printed.items():
            result[col] = float(value) if NUM_RE.fullmatch(value) else None
        table[key] = result
    return table


def nutrition_gaps(blocks):
    """
    Nutrient label blocks (Blk) whose row has no number, in a document whose table was otherwise read.
    The OCR often drops tiny numbers ('8', '0.1', '12'); the pipeline re-reads the strip to the right of these.
    """
    table = extract_nutrition(blocks)
    if len(table) < 3:
        return []                         # no table to speak of: do not hunt for labels in random text
    blocks = _split_row_blocks(blocks)
    hdr100 = next((b for b in blocks if re.match(r"^per1[o0]{2}g?", b.n) and len(b.n) <= 10), None)
    max_label_x = hdr100.x0 if hdr100 else float("inf")
    best = {}
    for b in blocks:
        if b.xc > max_label_x or len(b.n) < 4 or NUM_RE.match(b.text.strip().replace(",", ".")):
            continue
        key = _nutrient_key(b.text)
        if key and key not in table and key not in best:
            best[key] = b
    return list(best.values())


# A line that starts one of these ends an ingredient / allergen paragraph (a new section begins).
_STOP_COMMON = (r"nutrition|nutritional|storage|store|keep|manufactured|marketed|packed|bestbefore|usebefore|useby|netw|netq|"
                r"fssai|lic|batch|mfd|mfg|mrp|customer|forfeedback|complaints|directions|www|barcode|scan")
INGREDIENT_STOP = re.compile(r"(?:allergen|contains|maycontain|mayalsocontain|" + _STOP_COMMON + r")")
ALLERGEN_STOP = re.compile(r"(?:ingredient|" + _STOP_COMMON + r")")


def _flow_below(blocks, anchor, stop_re, max_lines=14, max_gap=1.1):
    """
    Lines that continue a paragraph starting at `anchor`: directly below, same left edge, no blank line
    in between, up to the first line that starts a new section (`stop_re`).
    """
    lh = max(anchor.h, 1.0)
    x_tol = max(2.5 * lh, 25.0)
    cands = sorted((b for b in blocks if b is not anchor and b.y0 >= anchor.y1 - 0.3 * lh
                    and abs(b.x0 - anchor.x0) <= x_tol), key=lambda b: b.y0)
    out, prev = [], anchor
    for b in cands:
        if b.y0 - prev.y1 > max_gap * max(prev.h, b.h):
            break                                    # blank line: paragraph over
        if stop_re.match(b.n):
            break
        out.append(b)
        prev = b
        if len(out) >= max_lines:
            break
    return out


def _same_row_right(blocks, label):
    """
    Blocks on the label's own row that CONTINUE it to the right (a bold 'Ingredients:' label followed by the text).
    Each block must start within about one line-height of where the previous piece ends: text further away is
    another column of the artwork (an address block sitting on the same row), not part of this paragraph.
    """
    cands = sorted((b for b in blocks if b is not label and b.x0 >= label.x1 - 5
                    and abs(b.yc - label.yc) <= 0.6 * max(label.h, b.h)), key=lambda b: b.x0)
    out, right = [], label.x1
    for b in cands:
        if b.x0 - right > 1.0 * max(label.h, b.h):
            break
        out.append(b)
        right = max(right, b.x1)
    return out


def _split_top_level(text):
    """Split on commas/semicolons that are not inside brackets: 'Raising Agents (500(ii), 503(ii))' stays one item."""
    items, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch in ",;" and depth == 0:
            items.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    items.append("".join(cur))
    items = [i.strip(" .\n") for i in items if i.strip(" .\n")]
    if len(items) < 2 and "," in text:               # unbalanced bracket from OCR noise swallowed the list
        items = [i.strip(" .\n") for i in re.split(r"[,;]", text) if i.strip(" .\n")]
    return items


def _find_start_label(blocks, keyword, min_score):
    """Block that holds the section label; blocks that START with it beat blocks that merely mention it."""
    k = norm(keyword)
    best, best_key = None, (-1, -1.0)
    for b in blocks:
        if len(b.n) < max(3, len(k) - 2):
            continue
        s = fuzz.partial_ratio(k, b.n)
        if s < min_score:
            continue
        starts = 1 if fuzz.ratio(b.n[:len(k)], k) >= 80 else 0
        if not starts:
            continue
        key = (starts, s)
        if key > best_key:
            best, best_key = b, key
    return best


def extract_ingredients(blocks):
    """
    Text after the 'Ingredients' label, through the paragraph's last line (before 'Contains...', 'Allergen...',
    'Nutrition...', a blank line, and so on). Works for any layout: no fixed end marker is assumed.
    """
    lab = _find_start_label(blocks, "ingredients", 85)
    if not lab:
        return Field()
    pieces = [lab] + _same_row_right(blocks, lab)
    last = max(pieces, key=lambda b: b.y1)
    pieces += _flow_below(blocks, last if last is not lab else lab, INGREDIENT_STOP)
    text = " ".join(b.text for b in pieces)
    text = re.sub(r"(?i)^\s*ingredients?\s*[:.\-]*\s*", "", text)
    items = _split_top_level(text)
    if not items:
        return Field(confidence=round(lab.conf, 2), label_seen=True)
    conf = sum(b.conf for b in pieces) / len(pieces)
    f = _field(items, conf)
    f.reliable = f.reliable and len(items) >= 3          # a 1-2 item "list" is almost certainly a misread
    return f


def _allergen_tokens(text):
    t = norm(re.sub(r"(?i)\b(pea|ground)nuts\b", r"\1nut", text))
    return sorted({cat for w, cat in ALLERGEN_WORDS.items() if w in t})


def _statement(text, confidence):
    tokens = _allergen_tokens(text)
    explicit_none = bool(re.search(r"(?i)\bnone\b|no known allergens", text))
    field = AllergenStatement(value=tokens, found=bool(tokens or explicit_none), confidence=round(confidence, 2),
                              reliable=confidence >= RELIABLE_CONFIDENCE and bool(tokens or explicit_none),
                              label_seen=True, wording=text)
    before = re.split(r"facilit|may(?:also)?contain|sharedequipment", norm(text), maxsplit=1)
    field.precautionary = len(before) > 1
    field.direct = _allergen_tokens(before[0]) if field.precautionary else tokens
    return field


def extract_allergens(blocks):
    """
    The allergen statement: 'Allergen information / declaration / advice: ...' or a 'Contains ... / May contain ...' line.
    """
    lab = _find_start_label(blocks, "allergen", 85)
    if lab:
        pieces = [lab] + _same_row_right(blocks, lab)
        last = max(pieces, key=lambda b: b.y1)
        pieces += _flow_below(blocks, last, ALLERGEN_STOP, max_lines=3)
        text = " ".join(b.text for b in pieces)
        return _statement(text, min(b.conf for b in pieces))
    for b in sorted(blocks, key=lambda b: b.y0):             # no label: a 'Contains <allergen>' sentence still declares
        if re.match(r"(?:contains|maycontain|mayalsocontain)", b.n):
            toks = _allergen_tokens(b.text)
            if toks:
                return _statement(b.text, b.conf)
    return Field()


# ---- claims -------------------------------------------------------------------------------------------

CLAIM_PATTERNS = {   # claim -> regex on normalised (letters+digits only) text
    "no_added_sugar": r"no(?:t)?added?sugars?|withoutaddedsugars?|zeroaddedsugars?|nosugaradded",
    "sugar_free": r"sugarfree|zerosugar",
    "no_palm_oil": r"nopalm|palmoilfree|withoutpalm|zeropalm",
    "no_preservatives": r"no(?:added|artificial|chemical)?preservative|preservativefree|withoutpreservative|withoutaddedpreservative|zeropreservative",
    "gluten_free": r"glutenfree",
    "high_protein": r"highprotein",
    "no_artificial": r"noartificial",
    "vegan": r"vegan|100plantbased",
    "all_natural": r"100natural|allnatural",
}


def _clusters(blocks):
    """
    Group blocks that sit next to each other (same row, or stacked lines). A claim is often split over
    several blocks - 'NO' / 'PALM' / 'OIL' in a badge, or a sentence wrapped across two lines.
    """
    n = len(blocks)
    if n == 0:
        return []
    if n > 1500:                                              # tiled pages: skip the O(n^2) grouping
        return [[b] for b in blocks]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        bi = blocks[i]
        for j in range(i + 1, n):
            bj = blocks[j]
            h = max(bi.h, bj.h, 1.0)
            vgap = max(bj.y0 - bi.y1, bi.y0 - bj.y1)
            hgap = max(bj.x0 - bi.x1, bi.x0 - bj.x1)
            if vgap <= 0.8 * h and hgap <= 1.5 * h:
                parent[find(i)] = find(j)
    groups = {}
    for i, b in enumerate(blocks):
        groups.setdefault(find(i), []).append(b)
    return list(groups.values())


def _reading_order(cluster):
    """Top-to-bottom rows, left-to-right inside a row."""
    rows = []
    for b in sorted(cluster, key=lambda b: b.yc):
        if rows and abs(b.yc - rows[-1][0].yc) <= 0.5 * max(b.h, rows[-1][0].h):
            rows[-1].append(b)
        else:
            rows.append([b])
    return [b for row in rows for b in sorted(row, key=lambda b: b.x0)]


def extract_claims(blocks, source):
    """
    Marketing claims, found in text clusters so a claim split over several lines/blocks is still seen.
    Confidence = lowest OCR confidence among the blocks that carry the claim.
    A claim in text that OCR never read cannot be found here: callers must treat 'not found' as 'not read',
    never as 'not claimed'.
    """
    found = {}
    numeric = {}
    for cl in _clusters(blocks):
        ordered = _reading_order(cl)
        spans, s = [], ""
        for b in ordered:
            spans.append((len(s), len(s) + len(b.n), b))
            s += b.n
        for name, pat in CLAIM_PATTERNS.items():
            m = re.search(pat, s)
            if m:
                hit = [b for st, en, b in spans if st < m.end() and en > m.start()]
                conf = min((b.conf for b in hit), default=0.0)
                if name not in found or conf > found[name]:
                    found[name] = conf
        raw = " ".join(b.text for b in ordered)
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*g\s*(?:of\s*)?protein", raw, re.I):
            if re.search(r"per\s*$", raw[max(0, m.start() - 8):m.start()], re.I):
                continue                                       # 'per 100 g protein' is a table heading, not a claim
            val = float(m.group(1))
            conf = min((b.conf for b in ordered), default=0.0)
            numeric[val] = max(numeric.get(val, 0.0), conf)
    out = [{"claim": n, "confidence": round(c, 2), "source": source} for n, c in found.items()]
    out += [{"claim": "protein_g", "value": v, "confidence": round(c, 2), "source": source} for v, c in numeric.items()]
    return out


# a batch code must contain a digit: otherwise the next printed word ("Sodium (mg)") is read as the code
BATCH_VALUE_RE = re.compile(r"(?<![A-Za-z0-9\-/])(?!\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b)(?=[A-Za-z0-9\-/]*\d)[A-Za-z0-9][A-Za-z0-9\-/]{5,}")

NAME_STOP = re.compile(
    r"marketedby|manufacturedby|manufacturedfor|packedby|privatelimited|limited|ltd|pvt|street|road|licno|licence|license|"
    r"fssai|mrp|batchno|netweight|netquantity|netwt|ingredients|nutrition|storageinstr|customercare|bestbefore|useby|"
    r"mfd|allergen|complaints|feedback|www|@|dot ?com")


def _title_like(text):
    """A second title line ('Protein Bar', 'DATE BITES') is short and capitalised word by word; a tagline
    ('Baked with real oats & jaggery', 'Loaded with Almonds, Cashews') has lowercase words, commas or glued words."""
    t = text.strip()
    words = t.split()
    return (bool(words) and len(t) <= 24 and all(w[0].isupper() or w[0].isdigit() for w in words)
            and not re.search(r"[,&;]", t) and not re.search(r"[a-z]{4,}[A-Z][a-z]", t))


def _title_column(a, b):
    width = min(a.x1 - a.x0, b.x1 - b.x0)
    overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    # Left-aligned and centred titles are both common. Scale with the text, so the
    # same artwork behaves similarly in PDF points and photo pixels.
    return (width > 0 and overlap >= 0.65 * width
            and min(abs(a.x0 - b.x0), abs(a.xc - b.xc)) <= 0.25 * width)


def extract_product_name(front_blocks):
    """Choose a prominent title or compact title stack. An isolated logo can be taller
    than the product name. Nearby aligned title lines provide additional evidence."""
    candidates = [b for b in front_blocks
                  if b.conf >= RELIABLE_CONFIDENCE and len(b.n) >= 4 and len(b.text) <= 40
                  and b.h > 0 and not NAME_STOP.search(b.n) and not NAME_STOP.search(b.text.lower())]
    if not candidates:
        return Field()

    eligible_lines = {b for b in candidates if _title_like(b.text)}
    best_parts, best_score = [], 0
    stack_bonus = 1.8
    for core in sorted(candidates, key=lambda b: b.h, reverse=True):
        if core.h * stack_bonus < best_score:
            break
        parts = [core]
        # A single CamelCase heading can introduce a second line (e.g. PowerFuel).
        if core in eligible_lines or re.fullmatch(r"[A-Z][a-z]+[A-Z][a-z]+", core.text.strip()):
            # Use immediate neighbours, including ineligible text as a boundary.
            # This keeps the last capitalised line of a description out of the name.
            column = [b for b in front_blocks if b is not core and _title_column(core, b)]
            above = max((b for b in column if b.yc < core.yc), key=lambda b: b.yc, default=None)
            below = min((b for b in column if b.yc > core.yc), key=lambda b: b.yc, default=None)
            for line in (above, below):
                if line not in eligible_lines or line.h > core.h:
                    continue
                gap = core.y0 - line.y1 if line is above else line.y0 - core.y1
                # OCR boxes can overlap slightly on tightly stacked/slanted headings.
                if line.h >= 0.2 * core.h and -0.3 * line.h <= gap <= 0.7 * line.h:
                    parts.append(line)

        confidence = min(p.conf for p in parts)
        score = core.h * confidence * (stack_bonus if len(parts) > 1 else 1)
        if score > best_score:
            best_score = score
            best_parts = sorted(parts, key=lambda b: b.yc)
    if len(best_parts) == 1 and len(best_parts[0].text.split()) == 1:
        # A large, isolated word could be the brand. When a second substantial
        # heading is legible, preserve both readings for the human reviewer.
        main = best_parts[0]
        alternatives = [b for b in candidates if b in eligible_lines and len(b.text.split()) > 1
                        and b.h >= 0.45 * main.h and b.n != main.n
                        and not any(re.search(pat, b.n) for pat in CLAIM_PATTERNS.values())]
        if alternatives:
            other = max(alternatives, key=lambda b: b.h * b.conf)
            return UnresolvedTitle(candidates=[main.text, other.text])
    return _field(" ".join(p.text for p in best_parts), min(p.conf for p in best_parts))


def check_nutrition(table: Dict[str, dict], energy_tol: float = 0.05) -> dict:
    """
    Self-consistency of the nutrition panel, independent of OCR confidence.
    Atwater estimate: energy ~= 4*carbohydrate + 4*protein + 9*fat (kcal per 100 g).
    If the OCR'd numbers satisfy it, a misread digit is very unlikely; if not, either a value
    was misread or the label itself is inconsistent -> the Rule Engine should say REVIEW.
    Sensitivity: a single wrong digit in energy, carbohydrate or fat is caught; a small error in
    protein (the smallest energy contributor) can slip under the tolerance, so this raises trust
    in the table, it does not prove every digit. Real labels with fibre can deviate a few percent.
    Returns {check: True/False/None}; None = inputs missing, cannot evaluate.
    """
    def g(key):
        row = table.get(key, {})
        return row.get(nutrition_amount_key(row))
    out = {}
    e, c, p, f = g("energy"), g("carbohydrate"), g("protein"), g("total_fat")
    if None not in (e, c, p, f) and e > 0:
        est = 4 * c + 4 * p + 9 * f
        out["energy_matches_macros"] = abs(est - e) / e <= energy_tol
        out["energy_estimated_kcal"] = round(est, 1)
    else:
        out["energy_matches_macros"] = None
    ts, ad = g("total_sugars"), g("added_sugars")
    out["sugars_le_carbohydrate"] = (ts <= c) if None not in (ts, c) else None
    out["added_le_total_sugars"] = (ad <= ts) if None not in (ad, ts) else None
    sf, tf = g("saturated_fat"), g("trans_fat")
    out["sat_plus_trans_le_total_fat"] = (sf + tf <= f) if None not in (sf, tf, f) else None
    components = [sf, g("monounsaturated_fat"), g("polyunsaturated_fat")]
    if f is not None and all(value is not None for value in components):
        # Disjoint components on the same reference basis; tolerate printed rounding.
        out["fat_components_sum_g"] = round(sum(components), 3)
        out["fat_components_le_total"] = sum(components) <= f + max(0.2, 0.02 * f)
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _rank(f: Field) -> float:
    return 3 if (f.found and f.reliable) else 2 if f.found else 1 if f.label_seen else 0


def _better(a: Field, b: Field) -> Field:
    return b if _rank(b) > _rank(a) else a


# Where one label starts inside a line. Short codes need no word boundary: OCR often drops the space
# ("Batch No: B2611AMFD: 12/10/2026"), and a value must stop where the next label begins.
LABEL_START = re.compile(r"(?i)(?:mfd|mfg|pkd|mrp)(?![a-z])|\b(?:batch|lot|use\s*by|use\s*before|best\s*before|expiry|exp|"
                         r"packed\s*on|packing\s*date|net\s*(?:wt|weight|quantity|qty|content|contents|volume))\b")


def _segments(text):
    """Split 'Batch No: CN9902  MFD: 01/11/2026  Use by: 01/05/2027' into one piece per label."""
    cuts = sorted({m.start() for m in LABEL_START.finditer(text)})
    if not cuts:
        return [text]
    cuts = [0] + cuts if cuts[0] != 0 else cuts
    return [text[a:b] for a, b in zip(cuts, cuts[1:] + [len(text)])]


def _inline_value(blocks, name):
    """Field whose label and value share one text line ("MFD: 16/07/2026"); None when no such line exists."""
    pat, best = INLINE[name], None
    for b, seg in ((b, seg) for b in blocks for seg in _segments(b.text)):
        m = pat.search(seg)
        if not m:
            continue
        g = m.group(1)
        if name == "batch_number":
            if not re.search(r"\d", g) or re.fullmatch(DATE_ANY, g):   # 'Batch No. Printed on pack' / a date is no code
                continue
            value = g.strip(" .-/")
        elif name in ("mfd", "use_by"):
            value = re.sub(r"\s*([/\-.])\s*", r"\1", g).strip()
        elif name == "mrp":
            value = float(g)
        else:
            unit = _UNITS.get(m.group(2).lower(), m.group(2).lower())
            value = f"{g}{unit}"
        if best is None or b.conf > best[0].conf:
            best = (b, value)
    return _field(best[1], best[0].conf) if best else None


def _shelf_life(blocks):
    """'Best before 6 months from the date of manufacture' counts as a use-by statement."""
    best = None
    for b in blocks:
        m = SHELF_LIFE.search(b.text)
        if m and (best is None or b.conf > best[0].conf):
            best = (b, m)
    if not best:
        return None
    n, unit = int(best[1].group(1)), best[1].group(2).lower()
    return _field(f"{n} {unit}{'s' if n != 1 else ''} (best-before statement)", best[0].conf)


def _see_pack(blocks, label_re):
    """'Batch No., MFG date, MRP: see top of pack' declares where the variable data is printed."""
    for b in blocks:
        if SEE_PACK.search(b.text) and re.search(label_re, b.text, re.I):
            return _field("printed elsewhere on the pack", b.conf)
    return None


def _extract_page(blocks) -> StructuredPackage:
    """
    Everything extractable from ONE page. Geometry (rows, "value to the right of a label") only makes
    sense inside a single page's coordinate system, so nothing here mixes blocks from different pages.
    """
    pkg = StructuredPackage()
    pkg.nutrition = extract_nutrition(blocks)
    pkg.ingredients = extract_ingredients(blocks)
    pkg.allergen_declaration = extract_allergens(blocks)
    for name, (label_pattern, value_pattern) in SERVING_LABELS.items():
        for block in blocks:
            label = re.search(label_pattern, block.text, re.I)
            if not label:
                continue
            tail = block.text[label.end():].lstrip(" \t:.=-")
            value = value_pattern.match(tail)
            confidence = block.conf
            if not tail:
                neighbour = _value_right(blocks, block)
                if neighbour:
                    value = value_pattern.fullmatch(neighbour.text.strip())
                    confidence = min(confidence, neighbour.conf)
            if value:
                setattr(pkg, name, _better(getattr(pkg, name), _field(value[0], confidence)))

    fs = [(m, b.conf) for b in blocks for m in FSSAI_RE.findall(b.text.replace(" ", ""))]
    if fs:
        pkg.fssai_numbers = _field(sorted({m for m, _ in fs}), min(c for _, c in fs))

    def first(*specs):
        """Try (keyword, value-pattern, min_score, tol) in order -> (label, value). Label alone = blank value."""
        seen = None
        for kw, pat, ms, tol in specs:
            lab = _find_label(blocks, kw, ms)
            val = _value_right(blocks, lab, pat, tol) if lab else None
            if val:
                return lab, val
            seen = seen or lab
        return seen, None

    def put(name, lab, val, make):
        if val:       # the value is format-validated by its pattern, so its own OCR confidence is what counts
            setattr(pkg, name, _field(make(val), val.conf))
        elif lab:
            setattr(pkg, name, Field(confidence=round(lab.conf, 2), label_seen=True))

    K = KEYWORD_MATCH_MIN
    put("batch_number", *first(("batchno", BATCH_VALUE_RE, K, 0.8)), lambda v: BATCH_VALUE_RE.search(v.text).group(0).strip(" .-/"))
    put("mfd", *first(("mfd", DATE_RE, K, 0.8), ("manufacturingdate", DATE_RE, K, 0.8), ("packedon", DATE_RE, K, 0.8)),
        lambda v: DATE_RE.search(v.text).group(1))
    put("use_by", *first(("useby", DATE_RE, K, 0.8), ("bestbefore", DATE_RE, K, 0.8), ("expiry", DATE_RE, K, 0.8)),
        lambda v: DATE_RE.search(v.text).group(1))
    # MRP label is two lines ("MRP Rs / (inclusive of all taxes)") so its value sits lower: wider tolerance
    put("mrp", *first(("mrp", MONEY_RE, 70, 2.2)), lambda v: float(re.search(r"\d+\.\d{2}", v.text).group(0)))
    nq_label, nq_val = first(("netweight", QTY_RE, K, 0.8), ("netquantity", QTY_RE, K, 0.8), ("netwt", QTY_RE, K, 0.8),
                                  ("netcontent", QTY_RE, K, 0.8), ("netvolume", QTY_RE, K, 0.8))
    put("net_quantity", nq_label, nq_val, lambda v: _qty_text(v.text))
    if nq_label and not nq_val:
        # the label and something digit-like beside it: show what was read for a human to verify, rather than
        # claiming nothing was found (a big stylised "90g" is easily read as "909" or "90 q")
        loose = _value_right(blocks, nq_label, LOOSE_QTY_RE, 0.8)
        if loose:
            pkg.net_quantity = _field(loose.text.strip(), min(loose.conf, 0.60))

    from .stamp import read_stamp
    for name, reading in read_stamp(blocks).items():
        setattr(pkg, name, reading)

    # label and value on ONE line (design-tool PDFs): beats a label that was only seen, or a doubtful value
    for name in INLINE:
        hit = _inline_value(blocks, name)
        if hit and hit.found:        # label and value in one segment is the strongest evidence: it wins over a
            setattr(pkg, name, hit)  # value picked by position (which can be the NEXT label's value)
    if not pkg.use_by.found:
        pkg.use_by = _shelf_life(blocks) or pkg.use_by
    for name, label_re in SEE_LABELS.items():
        if not getattr(pkg, name).found:
            pkg.__dict__[name] = _see_pack(blocks, label_re) or getattr(pkg, name)

    for b in blocks:
        m = EMAIL_RE.search(b.text)
        if m and not pkg.customer_care_email.found:
            addr = re.sub(r"(?i)^(?:e-?mail|mail)(?:to|:)?", "", m.group(0)) or m.group(0)
            pkg.customer_care_email = _field(addr, b.conf)
        m = PHONE_RE.search(b.text)
        if m and not pkg.customer_care_phone.found:
            pkg.customer_care_phone = _field(m.group(0), b.conf)
    return pkg


SIMPLE_FIELDS = ("ingredients", "allergen_declaration", "batch_number", "mfd", "use_by", "mrp", "net_quantity",
                 "customer_care_phone", "customer_care_email", "serving_size", "servings_per_pack")


def structure_document(pages, *, front_titles=None) -> StructuredPackage:
    """
    pages: List[List[TextBlock]] (one list of blocks per page/image).

    Each page is extracted on its own, then the results are merged (best reading of each field wins).
    Page role (front/back) only decides where the product name is taken from and how claims are
    labelled; it never gates extraction, so a single-sheet artwork (front + back on one page) or a
    page mis-classified as "front" still gets its nutrition table, ingredients and dates read.
    """
    blks = [[Blk(b) for b in p if b.text and b.text.strip()] for p in pages]
    roles = [classify_page(p) for p in blks]
    parts = [_extract_page(p) for p in blks]

    pkg = StructuredPackage(page_roles=roles)
    # on a tie, the reading that understood the whole page best wins (a sideways page read upright is mostly junk)
    by_quality = sorted(parts, key=lambda pt: -read_coverage(pt)[0])
    for name in SIMPLE_FIELDS:
        best = Field()
        for part in by_quality:
            best = _better(best, getattr(part, name))
        setattr(pkg, name, best)

    # nutrition: the page that produced the most rows (rows from different pages are never mixed)
    if parts:
        pkg.nutrition = max((pt.nutrition for pt in parts), key=len)
    pkg.nutrition_checks = check_nutrition(pkg.nutrition) if pkg.nutrition else {}

    fs = [(v, pt.fssai_numbers.confidence) for pt in parts if pt.fssai_numbers.found for v in pt.fssai_numbers.value]
    if fs:
        pkg.fssai_numbers = _field(sorted({v for v, _ in fs}), min(c for _, c in fs))

    # product name: prefer front pages; otherwise whichever page yields one
    names = [front_titles[i] if front_titles and front_titles[i] is not None else extract_product_name(p)
             for i, p in enumerate(blks)]
    for want_front in (True, False):
        pool = [n for n, r in zip(names, roles) if n.seen and ((r == "front") == want_front or not want_front)]
        if pool:
            pkg.product_name = max(pool, key=lambda f: (f.reliable, f.confidence))
            break

    for p, r in zip(blks, roles):
        pkg.claims += extract_claims(p, r)
    return pkg


# ---------------------------------------------------------------------------
# Read coverage: how much of what a label normally carries did we manage to read?
# ---------------------------------------------------------------------------

def _w(f: Field) -> float:
    """Weight of one field in the read score: a confident value counts fully; a doubtful value or a
    label with no value counts half (it was seen, but we cannot trust or use it); nothing counts zero."""
    return 1.0 if (f.found and f.reliable) else 0.5 if f.seen else 0.0


def _nutrition_w(p: StructuredPackage) -> float:
    reliable = sum(1 for r in p.nutrition.values() if r.get("reliable"))
    return 1.0 if reliable >= 5 else 0.5 if len(p.nutrition) >= 5 else 0.0


COVERAGE_FIELDS = [
    ("product name", lambda p: _w(p.product_name)),
    ("ingredients", lambda p: _w(p.ingredients)),
    ("nutrition table", _nutrition_w),
    ("FSSAI number", lambda p: _w(p.fssai_numbers)),
    ("batch number", lambda p: _w(p.batch_number)),
    ("manufacturing date", lambda p: _w(p.mfd)),
    ("use-by date", lambda p: _w(p.use_by)),
    ("MRP", lambda p: _w(p.mrp)),
    ("net quantity", lambda p: _w(p.net_quantity)),
    ("customer care", lambda p: max(_w(p.customer_care_phone), _w(p.customer_care_email))),
    ("allergen declaration", lambda p: _w(p.allergen_declaration)),
]


def read_coverage(pkg: StructuredPackage):
    """
    (score, total, names of fields not read at all). score = sum of field weights (0..total), so garbled
    text that merely fuzzy-matches a label cannot make a page look well read.
    """
    weights = [(name, fn(pkg)) for name, fn in COVERAGE_FIELDS]
    return round(sum(w for _, w in weights), 1), len(weights), [n for n, w in weights if w == 0]
