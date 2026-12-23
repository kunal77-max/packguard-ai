#!/usr/bin/env python
"""
tools/diagnose.py - see exactly what PackGuard read from a file, and why a check turned out the way it did.

    python tools/diagnose.py path/to/artwork.pdf
    python tools/diagnose.py front.jpg back.jpg --engine rapidocr
    python tools/diagnose.py artwork.pdf --no-escalate          # one OCR pass only (see the raw reading)

Prints a summary and writes to ./debug_out/ :
    <name>_blocks.json     every text block the OCR / text layer produced: text, confidence, box (use this to
                           improve the parser: it is the real evidence of how an engine splits lines)
    <name>_overlay_N.png   the page with every box drawn (green >= 0.90, orange 0.80-0.90, red < 0.80)
    <name>_result.json     the extracted fields, the findings and the read coverage

When something looks wrong, zip the debug_out folder and share it (it contains the text and images of the files
you ran it on, so only share what you are comfortable sharing).
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2          # noqa: E402
import numpy as np  # noqa: E402

FIELDS = ["product_name", "ingredients", "allergen_declaration", "fssai_numbers", "batch_number", "mfd",
          "use_by", "mrp", "net_quantity", "customer_care_phone", "customer_care_email"]
ROTATIONS = {"rotated 90° clockwise": cv2.ROTATE_90_CLOCKWISE, "rotated 90° counter-clockwise": cv2.ROTATE_90_COUNTERCLOCKWISE}


def _bounds(b):
    xs, ys = [p[0] for p in b.bbox], [p[1] for p in b.bbox]
    return min(xs), min(ys), max(xs), max(ys)


def page_stats(page):
    confs = [b.confidence for b in page.blocks]
    return {"label": page.label, "frame": page.frame, "frame_note": page.frame_note, "source": page.source,
            "seconds": page.seconds, "n_blocks": len(page.blocks), "mean_confidence": round(float(np.mean(confs)), 3) if confs else None,
            "low_confidence_blocks": sum(1 for c in confs if c < 0.8)}


def blocks_json(page):
    return [{"i": i, "text": b.text, "confidence": round(float(b.confidence), 3),
             "bbox": [[round(float(x), 1), round(float(y), 1)] for x, y in b.bbox]} for i, b in enumerate(page.blocks)]


def base_image(page, images, paths_by_name):
    """The image to draw a page's boxes on, in the same coordinate frame as the blocks (or None)."""
    if page.source == "ocr_fallback":
        img = images.get(page.label)
        if img is None:
            return None, 1.0
        if page.frame_note in ROTATIONS:
            img = cv2.rotate(img, ROTATIONS[page.frame_note])
        return img.copy(), 1.0
    # text layer: coordinates are PDF points, so render the page at 1.5x and scale the boxes
    try:
        import pymupdf
        name = page.label.split(" of ", 1)[-1]
        doc = pymupdf.open(paths_by_name[name])
        pix = doc[page.page_number].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), colorspace=pymupdf.csRGB)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)[:, :, ::-1].copy()
        return img, 1.5
    except Exception:
        return None, 1.0


def draw_overlay(page, img, scale):
    for i, b in enumerate(page.blocks):
        pts = (np.array(b.bbox, dtype=np.float32) * scale).astype(np.int32)
        col = (60, 170, 60) if b.confidence >= 0.9 else (0, 140, 255) if b.confidence >= 0.8 else (40, 40, 230)
        cv2.polylines(img, [pts], True, col, 2)
        cv2.putText(img, str(i), (int(pts[:, 0].min()), max(12, int(pts[:, 1].min()) - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    longest = max(img.shape[:2])
    if longest > 2400:
        f = 2400 / longest
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img


def fmt(v, n=70):
    s = ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
    return s if len(s) <= n else s[: n - 1] + "…"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--engine", choices=["auto", "paddle", "rapidocr"], help="OCR engine (default: auto = RapidOCR, then PaddleOCR)")
    ap.add_argument("--no-escalate", action="store_true", help="single OCR pass, no extra tiles/rotations")
    ap.add_argument("--out", default="debug_out")
    args = ap.parse_args(argv)
    if args.engine:
        os.environ["PACKGUARD_OCR"] = args.engine

    from packguard.pipeline import analyze
    from packguard.structurer import read_coverage, nutrition_amount_key

    paths_by_name = {os.path.basename(p): p for p in args.files}
    debug = {}
    result = analyze(args.files, debug=debug, escalate=False if args.no_escalate else None)
    stem = "_".join(os.path.splitext(os.path.basename(p))[0] for p in args.files)[:60]
    os.makedirs(args.out, exist_ok=True)

    print(f"\n=== {', '.join(os.path.basename(p) for p in args.files)} ===")
    for n in result.ocr_notes:
        print("  note:", n)
    stats = [page_stats(p) for p in result.pages]
    for s in stats:
        extra = f" [{s['frame_note']}]" if s["frame_note"] else ""
        print(f"  page: {s['label']}{extra}  source={s['source']}  blocks={s['n_blocks']}  ocr_seconds={s['seconds']}  "
              f"mean_conf={s['mean_confidence']}  low_conf_blocks={s['low_confidence_blocks']}")

    n_read, total, missing = read_coverage(result.pkg)
    print(f"\n  OVERALL: {result.report.overall}   read coverage: {n_read:g}/{total}"
          + (f"   not read at all: {', '.join(missing)}" if missing else ""))
    print("  roles:", result.pkg.page_roles)

    print("\n  FIELDS")
    for name in FIELDS:
        f = getattr(result.pkg, name)
        state = ("OK " if f.found and f.reliable else "LOW" if f.found else "LBL" if f.label_seen else "---")
        print(f"   {state} {name:22s} conf={f.confidence:<5} {fmt(f.value) if f.found else ''}")
    print(f"   nutrition rows: {len(result.pkg.nutrition)}  "
          + ", ".join(f"{k}={v.get('printed', {}).get(nutrition_amount_key(v), v.get(nutrition_amount_key(v)))}" for k, v in result.pkg.nutrition.items()))
    print("   claims:", [(c['claim'], c.get('value')) for c in result.pkg.claims] or "none")

    print("\n  FINDINGS needing attention")
    for f in result.report.findings:
        if f.status != "PASS":
            print(f"   {f.status:6s} {f.title}: {fmt(f.message, 110)}" + (f"   [{f.kind}]" if f.kind else ""))

    # evidence files
    with open(os.path.join(args.out, f"{stem}_blocks.json"), "w", encoding="utf-8") as fh:
        json.dump([{**page_stats(p), "blocks": blocks_json(p)} for p in result.pages], fh, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, f"{stem}_result.json"), "w", encoding="utf-8") as fh:
        json.dump({"overall": result.report.overall, "coverage": result.report.coverage, "notes": result.report.notes,
                   "package": result.pkg.to_dict(),
                   "findings": [f.__dict__ for f in result.report.findings]}, fh, ensure_ascii=False, indent=1, default=str)
    written = []
    for k, p in enumerate(result.pages, 1):
        img, scale = base_image(p, debug.get("images", {}), paths_by_name)
        if img is not None:
            out = os.path.join(args.out, f"{stem}_overlay_{k}.png")
            cv2.imwrite(out, draw_overlay(p, img, scale))
            written.append(out)
    print(f"\n  wrote {stem}_blocks.json, {stem}_result.json" + "".join(f", {os.path.basename(w)}" for w in written)
          + f" to {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
