"""
report.py
---------
Point 14 of the project overview: the Final Compliance Report (PDF).

Combines the deterministic Rule Engine findings with the explanations/recommendations from the
explainer. Sections follow the overview: overall result, mandatory-information checks, marketing
claim analysis, detected issues and warnings (with explanations), recommended corrections.
An appendix lists the extracted values so a human can verify them against the artwork.

Wording note: the report says what the AUTOMATED CHECKS found. It never states that a product is
legally compliant or approved for printing.
"""

import datetime as dt
from typing import Dict, List, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle, KeepTogether)

from .rule_engine import VerificationReport, PASS, FLAG, REVIEW
from .explainer import Explanation
from .structurer import nutrition_columns

# status -> (label, background, text)
STATUS_STYLE = {
    PASS: ("PASS", colors.HexColor("#DDF3E4"), colors.HexColor("#14632E")),
    FLAG: ("FLAG", colors.HexColor("#FBE0DE"), colors.HexColor("#9B1C1C")),
    REVIEW: ("REVIEW", colors.HexColor("#FFF0CC"), colors.HexColor("#7A5200")),
}
OVERALL_STYLE = {
    "NEEDS CORRECTION": (colors.HexColor("#FBE0DE"), colors.HexColor("#9B1C1C"),
                         "Required information is missing. Fix the flagged items before printing."),
    "NEEDS REVIEW": (colors.HexColor("#FFF0CC"), colors.HexColor("#7A5200"),
                     "No required item is confirmed missing, but some items need a human check before printing."),
    "COULD NOT READ RELIABLY": (colors.HexColor("#E8EAF0"), colors.HexColor("#3B4252"),
                                "Most expected fields were not detected, so the findings below are incomplete. "
                                "Check the file quality first: upload a text-based PDF export or a higher-resolution image."),
    "NO ISSUES DETECTED": (colors.HexColor("#DDF3E4"), colors.HexColor("#14632E"),
                           "The automated checks found no issues. This is not a legal or regulatory approval."),
}
INK, MUTED, RULE = colors.HexColor("#1F2933"), colors.HexColor("#6B7785"), colors.HexColor("#D5DAE0")
CLAIM_NAMES = {"no_added_sugar": "No added sugar", "no_palm_oil": "No palm oil",
               "no_preservatives": "No preservatives", "high_protein": "High protein", "protein_g": "Protein amount"}
NUTRIENT_NAMES = {"energy": "Energy (kcal)", "protein": "Protein (g)", "carbohydrate": "Carbohydrate (g)",
                  "total_sugars": "Total sugars (g)", "added_sugars": "Added sugars (g)", "total_fat": "Total fat (g)",
                  "saturated_fat": "Saturated fat (g)", "trans_fat": "Trans fat (g)",
                  "cholesterol": "Cholesterol (mg)", "sodium": "Sodium (mg)", "dietary_fibre": "Dietary fibre (g)",
                  "monounsaturated_fat": "Monounsaturated fat (g)", "polyunsaturated_fat": "Polyunsaturated fat (g)"}


def _styles():
    ss = getSampleStyleSheet()
    base = dict(fontName="Helvetica", textColor=INK, leading=13)
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24,
                                alignment=0, textColor=INK, spaceAfter=2),
        "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=9.5, leading=13, textColor=MUTED),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=INK,
                            spaceBefore=14, spaceAfter=6),
        "body": ParagraphStyle("b", fontSize=9.5, **base),
        "cell": ParagraphStyle("c", fontSize=8.8, **{**base, "leading": 11.5}),
        "cellb": ParagraphStyle("cb", fontSize=8.8, **{**base, "leading": 11.5, "fontName": "Helvetica-Bold"}),
        "small": ParagraphStyle("s", fontName="Helvetica", fontSize=8, leading=11, textColor=MUTED),
        "badge": ParagraphStyle("bd", fontName="Helvetica-Bold", fontSize=8, leading=10, alignment=TA_CENTER),
        "overall": ParagraphStyle("o", fontName="Helvetica-Bold", fontSize=16, leading=20),
    }


def _p(text, style):
    return Paragraph(escape(str(text)), style)


def _badge(status, st):
    label, bg, fg = STATUS_STYLE[status]
    return Paragraph(f'<font color="{fg.hexval().replace("0x", "#")}">{label}</font>', st["badge"]), bg


def _findings_table(findings, st, explanations=None, width=170 * mm):
    """Rows: status | check | detail."""
    if not findings:
        return _p("No checks in this section.", st["small"])
    rows, style_cmds = [], [("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for i, f in enumerate(findings):
        badge, bg = _badge(f.status, st)
        style_cmds.append(("BACKGROUND", (0, i), (0, i), bg))
        rows.append([badge, _p(f.title, st["cellb"]), _p(f.message, st["cell"])])
    t = Table(rows, colWidths=[20 * mm, 58 * mm, width - 78 * mm], repeatRows=0)
    t.setStyle(TableStyle(style_cmds))
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 11 * mm, "PackGuard AI - automated pre-print checks; not a legal or regulatory approval.")
    canvas.drawRightString(190 * mm, 11 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.line(20 * mm, 15 * mm, 190 * mm, 15 * mm)
    canvas.restoreState()


def build_pdf_report(path: str, report: VerificationReport, explanations: Dict[str, Explanation],
                     pkg=None, product_name: Optional[str] = None, sources: Optional[List[str]] = None,
                     from_ocr: bool = True) -> str:
    st = _styles()
    name = product_name or (pkg.product_name.value if pkg is not None and pkg.product_name.found else None)
    if not name:
        pending = any(f.kind == "ambiguous_title" for f in report.findings)
        name = "Product name needs confirmation" if pending else "Unnamed product"
    doc = BaseDocTemplate(path, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                          bottomMargin=20 * mm, title=f"PackGuard AI report - {name}", author="PackGuard AI")
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width,
                                                             doc.height, id="f")], onPage=_footer)])
    W = doc.width
    S = []

    # ---- header
    S.append(_p("Packaging Verification Report", st["title"]))
    S.append(_p(name, ParagraphStyle("pn", parent=st["sub"], fontSize=12, leading=16, textColor=INK)))
    meta = [f"Generated {dt.datetime.now().strftime('%d %b %Y, %H:%M')}",
            f"Input: {'read by OCR' if from_ocr else 'exact text layer'}"]
    if sources:
        meta.append("Files: " + ", ".join(sources))
    S.append(_p("  |  ".join(meta), st["sub"]))
    S.append(Spacer(1, 10))

    # ---- 1. overall result
    bg, fg, blurb = OVERALL_STYLE[report.overall]
    c = report.counts
    rows = [[Paragraph(f'<font color="{fg.hexval().replace("0x", "#")}">{report.overall}</font>', st["overall"])],
            [_p(blurb, st["body"])],
            [_p(f"{c[PASS]} passed   |   {c[FLAG]} flagged (missing)   |   {c[REVIEW]} to review", st["cellb"])]]
    cov = getattr(report, "coverage", None)
    if from_ocr and cov:
        rows.append([_p(f"Read {cov['read']:g} of {cov['total']} expected label fields", st["small"])])
    box = Table(rows, colWidths=[W])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 12),
                             ("TOPPADDING", (0, 0), (0, 0), 10), ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
                             ("TOPPADDING", (0, 1), (-1, -1), 2)]))
    S.append(_p("1. Overall result", st["h"]))
    S.append(box)
    S.append(Spacer(1, 5))
    for n in report.notes:
        S.append(_p(n, st["small"]))
        S.append(Spacer(1, 2))

    by_cat: Dict[str, list] = {}
    for f in report.findings:
        by_cat.setdefault(f.category, []).append(f)

    # ---- 2. mandatory information
    S.append(_p("2. Mandatory information checks", st["h"]))
    S.append(_findings_table(by_cat.get("Mandatory information", []), st, width=W))

    # ---- 3. nutrition, dates, allergens
    other = [f for cat in ("Nutrition checks", "Date checks", "Allergens") for f in by_cat.get(cat, [])]
    S.append(_p("3. Nutrition, date and allergen checks", st["h"]))
    S.append(_findings_table(other, st, width=W))

    # ---- 4. marketing claims
    S.append(_p("4. Marketing claim analysis", st["h"]))
    claims = list(getattr(pkg, "claims", []) or []) if pkg is not None else []
    if claims:
        rows = [[_p("Claim detected", st["cellb"]), _p("Where", st["cellb"]), _p("OCR confidence", st["cellb"])]]
        for cl in claims:
            label = CLAIM_NAMES.get(cl["claim"], cl["claim"])
            if "value" in cl:
                label += f" ({cl['value']:g} g)"
            rows.append([_p(label, st["cell"]), _p(cl["source"] + " of pack", st["cell"]), _p(cl["confidence"] if from_ocr else "exact text", st["cell"])])
        t = Table(rows, colWidths=[70 * mm, 50 * mm, W - 120 * mm])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F3F5")),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        S.append(t)
    else:
        S.append(_p("No marketing claims were detected in the text that was read.", st["body"]))
    claim_checks = by_cat.get("Marketing claims", [])
    if claim_checks:
        S.append(Spacer(1, 5))
        S.append(_findings_table(claim_checks, st, width=W))
    elif claims:
        S.append(Spacer(1, 4))
        S.append(_p("No cross-check rules applied to the claims detected above.", st["small"]))
    if from_ocr:
        S.append(Spacer(1, 4))
        S.append(_p("Note: a claim printed in text the OCR could not read cannot be listed here. "
                    "'Not detected' does not mean 'not claimed'.", st["small"]))

    # ---- 5. detected issues + explanations
    issues = [f for f in report.findings if f.status != PASS]
    unread = [f for f in issues if f.kind == "not_detected"]
    group = len(unread) >= 3                       # many near-identical "not read" items are one problem, not many
    listed = [f for f in issues if not (group and f.kind == "not_detected")]
    S.append(_p("5. Detected issues and warnings", st["h"]))
    if not issues:
        S.append(_p("No issues or warnings.", st["body"]))
    if group:
        badge, bg = _badge(REVIEW, st)
        head = Table([[badge, _p(f"Not read ({len(unread)} items)", st["cellb"])]], colWidths=[20 * mm, W - 20 * mm])
        head.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), bg), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                  ("LEFTPADDING", (1, 0), (1, 0), 8)]))
        S.append(KeepTogether([head, Spacer(1, 3),
                               _p("These items were not found in the text that was read: "
                                  + ", ".join(f.title for f in unread) + ".", st["cell"]),
                               Spacer(1, 2),
                               _p("This is usually a reading problem (low resolution, small or stylised text, a sideways "
                                  "panel, or a flattened artwork), not proof that the items are missing from the pack.",
                                  st["cell"]), Spacer(1, 9)]))
    for f in listed:
        e = explanations.get(f.rule_id)
        badge, bg = _badge(f.status, st)
        head = Table([[badge, _p(f.title, st["cellb"])]], colWidths=[20 * mm, W - 20 * mm])
        head.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), bg), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                  ("LEFTPADDING", (1, 0), (1, 0), 8)]))
        parts = [head, Spacer(1, 3), _p("Finding: " + f.message, st["cell"])]
        if e:
            tag = "AI-assisted explanation" if e.source == "llm" else "Explanation"
            parts += [Spacer(1, 2), _p(f"{tag}: {e.explanation}", st["cell"])]
        parts.append(Spacer(1, 9))
        S.append(KeepTogether(parts))

    # ---- 6. recommended corrections
    S.append(_p("6. Recommended corrections", st["h"]))
    recs = [(f.title, explanations[f.rule_id].recommendation) for f in listed if f.rule_id in explanations]
    if group:
        recs.insert(0, ("Items that were not read", "Check the artwork for each of them. If they are present, upload a "
                        "text-based PDF export (not a flattened image) or a higher-resolution image and run the check again."))
    if not recs:
        S.append(_p("No corrections recommended.", st["body"]))
    for n, (title, rec) in enumerate(recs, 1):
        S.append(_p(f"{n}.  {title} - {rec}", st["body"]))
        S.append(Spacer(1, 3))

    # ---- appendix: extracted values
    if pkg is not None and getattr(pkg, "nutrition", None):
        S.append(_p("Appendix: values extracted from the artwork", st["h"]))
        S.append(_p("Please compare these with the artwork. '(low)' marks OCR confidence below 0.80; the energy/macro check in section 3 can still confirm the values are consistent.", st["small"]))
        S.append(Spacer(1, 4))
        columns = nutrition_columns(pkg.nutrition)
        rows = [[_p(text, st["cellb"]) for text in ["Nutrient", *columns.values(), "OCR confidence"]]]
        for k, label in NUTRIENT_NAMES.items():
            r = pkg.nutrition.get(k)
            if not r:
                continue
            cells = [r.get("printed", {}).get(col, r.get(col)) for col in columns]
            confidence = str(r["confidence"]) + ("" if r["reliable"] else " (low)") if from_ocr else "exact text"
            rows.append([_p(x if x is not None else "-", st["cell"]) for x in [label, *cells, confidence]])
        t = Table(rows, colWidths=[50 * mm] + [(W - 50 * mm) / (len(columns) + 1)] * (len(columns) + 1),
                  repeatRows=1)
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F3F5")),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        S.append(t)

    doc.build(S)
    return path
