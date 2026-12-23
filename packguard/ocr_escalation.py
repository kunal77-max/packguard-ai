"""
ocr_escalation.py
-----------------
Adaptive OCR: one cheap pass first; extra passes ONLY when the document reads badly.

Why not always run several passes: every pass costs seconds on CPU, and merging extra passes can add
noise. On the sample photos, blind tiling helped one measure and lost another, so extra passes are a
repair for pages that read poorly, not a default.

Ladder (stops as soon as `goal(blocks) >= target`):
  1. zoomed tiles   - small text (nutrition tables, fine print) and engines that downscale huge pages
  2. widened tiles  - condensed lettering
  3. rotated 90 CW  - artwork whose panels are laid out sideways (flat dielines)
  4. rotated 90 CCW

When the first reading is mostly vertical, try the quarter turns before zooming.

Coordinate frames matter. The structurer rebuilds table rows and "value to the right of a label" from
box positions, which only works when text lines are horizontal. So:
  * tiles read the SAME frame as the page -> their blocks are mapped back and merged into the page
    (confident, non-overlapping blocks only, so garbage cannot creep in);
  * a rotated pass is read in ITS OWN upright frame and kept as an extra virtual page. It is NOT mapped
    back into the sideways frame, where its lines would be vertical and the geometry meaningless. The
    structurer extracts each frame separately and merges the best reading of every field.
"""

import math
import re
import time
from typing import Callable, List, Optional

import cv2
import numpy as np

from .ocr_engine import PageOCRResult, TextBlock

TARGET_COVERAGE = 0.70       # stop escalating once this fraction of expected fields has been read (a clean read scores ~0.8)
MIN_ADDED_CONF = 0.70        # blocks from extra passes below this confidence are ignored
MAX_TILES = 30
SIDEWAYS_THRESHOLD = 0.8


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def _bounds(b: TextBlock):
    xs = [p[0] for p in b.bbox]
    ys = [p[1] for p in b.bbox]
    return min(xs), min(ys), max(xs), max(ys)


def _area(r):
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _overlap(a, b) -> float:
    """Intersection area / area of the smaller box (1.0 = one box inside the other)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / max(1e-9, min(_area(a), _area(b)))


def _shifted(blocks: List[TextBlock], fn: Callable[[float, float], tuple]) -> List[TextBlock]:
    return [TextBlock(text=b.text, confidence=b.confidence, bbox=tuple(fn(x, y) for x, y in b.bbox))
            for b in blocks if b.bbox]


def _starts(length: int, tile: int, step: int) -> List[int]:
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, step))
    s.append(length - tile)
    return s


def tile_plan(h: int, w: int):
    """[(x0, y0, x1, y1, scale)] overlapping tiles. Small images are zoomed 2x; big pages are cut at native size."""
    longest = max(h, w)
    if longest <= 2000:
        tile, scale = 700, 2.0
    else:
        tile, scale = (1400 if longest <= 4200 else 2000), 1.0
    step = int(tile * 0.8)                                   # 20% overlap so a text line is whole in some tile
    plan = [(x, y, min(x + tile, w), min(y + tile, h), scale)
            for y in _starts(h, tile, step) for x in _starts(w, tile, step)]
    return plan[:MAX_TILES]


# ---------------------------------------------------------------------------
# merging
# ---------------------------------------------------------------------------

def _n(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def merge_blocks(base: List[TextBlock], extra: List[TextBlock], min_conf: float = MIN_ADDED_CONF) -> List[TextBlock]:
    """Add confident, non-overlapping blocks; replace an overlapped block only by a clearly better full reading."""
    out = list(base)
    rects = [_bounds(b) for b in out]
    for nb in sorted(extra, key=lambda b: -b.confidence):
        if nb.confidence < min_conf or not nb.text.strip() or not nb.bbox:
            continue
        r = _bounds(nb)
        hits = [i for i, q in enumerate(rects) if _overlap(r, q) > 0.5]
        if not hits:
            out.append(nb)
            rects.append(r)
        elif len(hits) == 1:
            i = hits[0]
            old = out[i]
            if nb.confidence >= old.confidence + 0.10 and len(_n(nb.text)) >= 0.8 * len(_n(old.text)):
                out[i], rects[i] = nb, r
    return out


# ---------------------------------------------------------------------------
# passes
# ---------------------------------------------------------------------------

def _out_of_time(deadline: Optional[float]) -> bool:
    return deadline is not None and time.monotonic() > deadline


WIDE_STRETCH = 1.5     # horizontal stretch for condensed type (measured: lines unreadable at 2x became ~0.85 confident)


def _pass_tiles(engine, image: np.ndarray, page_number: int, deadline: Optional[float] = None,
                stretch: float = 1.0) -> List[TextBlock]:
    """Read overlapping zoomed tiles. stretch > 1 also widens the tile horizontally: condensed typefaces (common
    on food packs) are read far better by the recogniser when their letters are not squeezed together."""
    h, w = image.shape[:2]
    out: List[TextBlock] = []
    for x0, y0, x1, y1, scale in tile_plan(h, w):
        if _out_of_time(deadline):
            break                                  # keep the tiles read so far: partial coverage still helps
        crop = image[y0:y1, x0:x1]
        sx, sy = scale * stretch, scale
        if sx != 1.0 or sy != 1.0:
            crop = cv2.resize(crop, None, fx=sx, fy=sy, interpolation=cv2.INTER_CUBIC)
        blocks = engine.run(crop, page_number).blocks
        out += _shifted(blocks, lambda x, y, x0=x0, y0=y0, sx=sx, sy=sy: (x / sx + x0, y / sy + y0))
    # neighbouring tiles overlap by 20%, so a line in the overlap is read twice: keep the best reading of each
    return merge_blocks([], out, min_conf=0.0)


def _texty(b: TextBlock) -> bool:
    """Mostly letters. Stretching helps words but distorts short numbers (decimal points vanish, '90g' reads
    as '606'), so the wide pass contributes text lines only and never touches numeric values."""
    alnum = [c for c in b.text if c.isalnum()]
    letters = sum(c.isalpha() for c in alnum)
    return letters >= 4 and letters >= 0.7 * len(alnum)


def _pass_wide_tiles(engine, image, page_number, deadline=None):
    return [b for b in _pass_tiles(engine, image, page_number, deadline, stretch=WIDE_STRETCH) if _texty(b)]


def _pass_rotated(kind: str):
    code = cv2.ROTATE_90_CLOCKWISE if kind == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE

    def run(engine, image: np.ndarray, page_number: int, deadline: Optional[float] = None) -> List[TextBlock]:
        # blocks stay in the rotated (upright-text) frame on purpose - see module docstring
        return engine.run(cv2.rotate(image, code), page_number).blocks
    return run


# name -> (title for the report, "same_frame" | "new_frame", function)
PASSES = {
    "tiles": ("zoomed tiles", "same_frame", _pass_tiles),
    "wide": ("wide zoom for condensed type", "same_frame", _pass_wide_tiles),
    "rot_cw": ("rotated 90° clockwise", "new_frame", _pass_rotated("cw")),
    "rot_ccw": ("rotated 90° counter-clockwise", "new_frame", _pass_rotated("ccw")),
}
DEFAULT_LADDER = ("tiles", "wide", "rot_cw", "rot_ccw")


def sideways_share(blocks, min_chars: int = 6) -> float:
    """Share of text blocks (longer than min_chars) that are taller than they are wide. Normal horizontal
    text is ~0; a page that is rotated 90 degrees reads as ~1, and the words in such a reading are not
    in any order the structurer can follow, so values taken from it are unreliable."""
    tall = wide = 0
    for b in blocks:
        if not b.bbox or len(b.text.strip()) < min_chars:
            continue
        xs, ys = [p[0] for p in b.bbox], [p[1] for p in b.bbox]
        if (max(ys) - min(ys)) > (max(xs) - min(xs)):
            tall += 1
        else:
            wide += 1
    return tall / (tall + wide) if (tall + wide) else 0.0


MAX_ROW_REREADS = 12


def recover_nutrition_values(engine, image: np.ndarray, blocks: List[TextBlock], page_number: int = 0,
                             deadline: Optional[float] = None, zoom: float = 3.0):
    """
    Re-read the strip to the right of every nutrient label that has no number in its row, zoomed in, and keep
    only the numbers found. Returns (blocks, n_recovered). Tiny single-digit values are the thing the first
    full-page pass drops most often, and a missing number turns a whole table row into 'not found'.
    """
    from .structurer import Blk, nutrition_gaps, NUTRITION_VALUE
    gaps = nutrition_gaps([Blk(b) for b in blocks if b.text.strip()])[:MAX_ROW_REREADS]
    h, w = image.shape[:2]
    extra: List[TextBlock] = []
    for g in gaps:
        if _out_of_time(deadline):
            break
        pad = 0.3 * g.h
        y0, y1 = int(max(0, g.y0 - pad)), int(min(h, g.y1 + pad))
        x0 = int(min(w - 1, g.x1))
        if y1 - y0 < 4 or w - x0 < 8:
            continue
        crop = cv2.resize(image[y0:y1, x0:w], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        got = engine.run(crop, page_number).blocks
        nums = [b for b in got if NUTRITION_VALUE.fullmatch(b.text.strip())]
        for nb in _shifted(nums, lambda x, y, x0=x0, y0=y0: (x / zoom + x0, y / zoom + y0)):
            bx0, by0, bx1, by1 = _bounds(nb)
            # the recogniser can box the whole strip: keep the number just right of its label and as wide as its text
            bx0 = max(bx0, g.x1 + 1.0)
            bx1 = max(bx0 + 1.0, min(bx1, bx0 + len(nb.text.strip()) * 0.7 * (by1 - by0)))
            extra.append(TextBlock(text=nb.text, confidence=nb.confidence,
                                   bbox=((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1))))
    if not extra:
        return blocks, 0
    merged = merge_blocks(list(blocks), extra, min_conf=0.5)
    return merged, len(merged) - len(blocks)


def improve_page(engine, image: np.ndarray, base: PageOCRResult,
                 goal: Callable[[List[List[TextBlock]]], float], target: float = TARGET_COVERAGE,
                 ladder=DEFAULT_LADDER, notes: Optional[list] = None, label: str = "",
                 deadline: Optional[float] = None) -> List[PageOCRResult]:
    """
    Run extra OCR passes on `image` until goal(frames) >= target or the ladder is exhausted.

    frames = list of block-lists: frames[0] is the page itself, any further entries are rotated readings
    of the same page (each in its own upright frame). `goal` scores a candidate set of frames 0..1 (the
    pipeline passes document read-coverage). Returns one PageOCRResult per kept frame (first = the page).
    A pass is only kept if it raises the score. `deadline` (a time.monotonic() timestamp) bounds the total
    time: no new pass starts after it, and the tile pass stops between tiles, so a slow CPU cannot hang a request.
    """
    frames = [list(base.blocks)]
    frame_notes = [""]
    start = cur = goal(frames)
    steps = []
    timed_out = False
    if ladder is DEFAULT_LADDER and sideways_share(base.blocks) >= SIDEWAYS_THRESHOLD:
        ladder = ("rot_cw", "rot_ccw", "tiles", "wide")
    for name in ladder:
        if cur >= target:
            break
        if _out_of_time(deadline):
            timed_out = True
            break
        title, kind, fn = PASSES[name]
        extra = fn(engine, image, base.page_number, deadline)
        if kind == "same_frame":
            # old reading patched with the new blocks, or the new reading alone (patching only the old
            # reading fails exactly when it is garbage, since garbage boxes sit where the good text is)
            options = [[merge_blocks(frames[0], extra)] + frames[1:], [extra] + frames[1:]]
        else:
            options = [frames + [extra]]
        score, _, best = max(((goal(o), -i, o) for i, o in enumerate(options)), key=lambda t: (t[0], t[1]))
        steps.append(f"{title} ({cur:.0%} -> {max(cur, score):.0%})")
        if score > cur:
            if kind == "new_frame":
                frame_notes.append(title)
            frames, cur = best, score
    if steps and notes is not None:
        verdict = "reached the target" if cur >= target else "still incomplete"
        if timed_out or (cur < target and _out_of_time(deadline)):
            verdict += " (stopped at the time limit; raise PACKGUARD_OCR_BUDGET to allow more passes)"
        notes.append(f"{label or 'A page'} read poorly ({start:.0%} of expected fields), so extra OCR passes were run: "
                     + ", ".join(steps) + f" - {verdict}.")
    elif timed_out and notes is not None:
        notes.append(f"{label or 'A page'} read poorly ({start:.0%} of expected fields) but the OCR time limit was "
                     "already used up, so no extra passes were run.")
    keep = list(range(len(frames)))
    if (len(frames) > 1
            and sideways_share(frames[0]) >= SIDEWAYS_THRESHOLD
            and any(sideways_share(f) < 0.3 for f in frames[1:])
            and goal(frames[1:]) >= cur):
        keep = keep[1:]
        if notes is not None:
            notes.append(f"{label or 'A page'} is sideways in the file; it was read after rotating it.")
    return [PageOCRResult(page_number=base.page_number, source=base.source, blocks=frames[i], label=base.label,
                          frame=n, frame_note=(frame_notes[i] if i < len(frame_notes) else ""))
            for n, i in enumerate(keep)]
