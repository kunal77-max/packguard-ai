"""Match the two columns of a variable-data panel using its two date rows as anchors."""
import logging
import re
from datetime import date
from statistics import median

_LABELS = {
    "batch_number": r"(?:batch|lot)(?:no|number|code)?",
    "mfd": r"(?:mfg|mfd|mfgd|manufacturing|manufacture|packedon|pkdon)(?:date)?",
    "use_by": r"(?:exp|expiry|expiration|useby|bestbefore)(?:date)?",
    "mrp": r"(?:mrp|maximumretailprice)(?:rs|inr)?",
    "unit_price": r"(?:usp|unit(?:sale)?price)(?:per)?(?:g|kg|ml|l)?",
}
_DATE = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})")


def _valid_date(text):
    match = _DATE.fullmatch(text.strip())
    if not match:
        return False
    day, _, month, year = match.groups()
    try:
        date(int(year) + (2000 if len(year) == 2 else 0), int(month), int(day))
        return True
    except ValueError:
        return False


def _panel(blocks):
    labels = [(name, b) for b in blocks for name, pattern in _LABELS.items() if re.fullmatch(pattern, b.n)]
    for name, anchor in labels:
        if name != "mfd":
            continue
        nearby = [(key, b) for key, b in labels if abs(b.x0 - anchor.x0) < 1.8 * anchor.h
                  and abs(b.yc - anchor.yc) < 11 * anchor.h]
        group = dict(nearby)
        if len(group) == len(nearby) and "use_by" in group and len(group) >= 3:
            return group
    return {}


def read_stamp(blocks, reread=None):
    # Imports are local because the structurer calls this module after constructing its blocks.
    from .structurer import StampReview, _field
    group = _panel(blocks)
    if not group:
        return {}
    dates = sorted(("mfd", "use_by"), key=lambda key: group[key].yc)
    first, second = (group[k] for k in dates)
    pitch = second.yc - first.yc
    if pitch < 0.65 * min(first.h, second.h):
        return {}
    typical = median(b.h for b in group.values())
    right = max(first.x1, second.x1)
    region = [b for b in blocks if right < b.xc < right + 18 * typical
              and min(l.yc for l in group.values()) - 2 * pitch < b.yc < max(l.yc for l in group.values()) + 2 * pitch]
    dated = sorted((b for b in region if _valid_date(b.text)), key=lambda b: b.yc)
    pairs = [(a,b) for i,a in enumerate(dated) for b in dated[i+1:]
             if abs(a.x0-b.x0) < 1.4 * typical and 0.45*pitch < b.yc-a.yc < 1.65*pitch
             and abs(a.yc-first.yc) <= 2.0*typical+0.5*pitch]
    if len(pairs) != 1:
        # Inline values are handled separately. A single detached date does not
        # establish whether the value column slipped down by one row.
        return {k: StampReview(label_seen=True, reason="The date values could not be paired uniquely with the printed labels.")
                for k in dates} if dated else {}

    a, b = pairs[0]
    if max(abs(a.yc-first.yc), abs(b.yc-second.yc)) < 0.35 * typical:
        # The established same-row reader handles aligned labels (including text PDFs).
        return {}
    result = {k: _field(v.text.strip(), min(v.conf,group[k].conf)) for k,v in zip(dates,(a,b))}
    scale = (b.yc-a.yc)/pitch
    projected = {k: a.yc + (label.yc-first.yc)*scale for k,label in group.items()}
    x = (a.x0+b.x0)/2
    # Re-read the entire short value column once. Keeping neighbouring date rows
    # in view gives the recogniser more context than tightly clipping one glyph.
    confirmed = reread(region, x, projected, typical) if reread else []
    for key in ("batch_number","mrp"):
        if key not in group:
            continue
        label = group[key]
        near = [n for n in region if n not in dated and abs(n.x0-x) <= 1.8*typical
                and abs(n.yc-projected[key]) <= 1.15*typical
                and min(projected,key=lambda k: abs(projected[k]-n.yc)) == key
                and re.fullmatch(r"(?:₹|Rs\.?|INR)?\s*[A-Z0-9./()\-]+", n.text.strip(),re.I)
                and re.search(r"\d",n.text)]
        if len(near) != 1:
            result[key] = StampReview(label_seen=True, reason="The printed label was read; its stamped value could not be isolated.")
            continue
        n = near[0]
        raw = n.text.strip()
        alternatives = [v for v in confirmed if abs(v.yc-n.yc) < typical*0.7 and abs(v.x0-n.x0)<typical]
        second_read = alternatives[0].text.strip() if len(alternatives) == 1 else None
        if second_read is not None and second_read != raw:
            reason = f"The full panel read '{raw}' and a closer read gave '{second_read}'. Check the stamp."
        else:
            reason = "Verify the characters in the stamp; the value is uncertain."
            if key == "batch_number":
                if re.fullmatch(r"(?=[A-Z0-9/-]*\d)[A-Z0-9][A-Z0-9/-]{2,23}",raw,re.I) and n.conf >= 0.90:
                    result[key] = _field(raw, min(n.conf,label.conf))
                    continue
            else:
                price = re.fullmatch(r"(?:₹|Rs\.?|INR)?\s*(\d+(?:\.\d{1,2})?)\s*(/-?)?",raw,re.I)
                agreed = second_read == raw and n.conf >= 0.95 and alternatives[0].conf >= 0.95
                if price and (agreed or price[2] or "." in price[1] or re.search(r"₹|rs|inr",raw,re.I)):
                    result[key] = _field(float(price[1]), min(n.conf,label.conf))
                    continue
        result[key] = StampReview(value=raw,found=True,label_seen=True,confidence=round(n.conf,2),
                                  reason=reason)
    return result


def verify_stamp(engine, image, page):
    from .structurer import Blk
    from .ocr_escalation import _shifted
    import cv2

    def reread(region, x, projected, height):
        h, w = image.shape[:2]
        left, right = max(0,int(x-1.3*height)), min(w,int(x+5.5*height))
        top, bottom = max(0,int(min(projected.values())-1.5*height)), min(h,int(max(projected.values())+1.4*height))
        if right <= left or bottom <= top:
            return []
        crop = cv2.resize(image[top:bottom,left:right],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        try:
            got = engine.run(crop, page.page_number).blocks
        except Exception:
            logging.getLogger(__name__).warning("Optional stamp reread failed", exc_info=True)
            return []
        return [Blk(v) for v in _shifted(got,lambda px,py:(px/2+left,py/2+top))]

    return read_stamp([Blk(b) for b in page.blocks if b.text.strip()],reread)
