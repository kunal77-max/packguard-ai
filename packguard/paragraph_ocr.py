"""Local second reading for small printed declarations beside a nutrition panel."""
import csv
import io
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .ocr_engine import TextBlock
from .preprocess import estimate_skew, to_grayscale
from .structurer import Blk, classify_page, extract_allergens, extract_ingredients


def _tesseract():
    if os.environ.get("PACKGUARD_TESSERACT") == "0":
        return None
    installed = shutil.which(os.environ.get("PACKGUARD_TESSERACT") or "tesseract")
    if not installed and os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR" / "tesseract.exe"
        if candidate.is_file():
            return str(candidate)
    return installed


def _read_lines(command, crop):
    ok, data = cv2.imencode(".png", crop)
    if not ok:
        return []
    proc = subprocess.run([command, "stdin", "stdout", "-l", "eng", "--psm", "6", "tsv"],
                          input=data.tobytes(), capture_output=True, timeout=10)
    if proc.returncode:
        return []
    lines = {}
    for word in csv.DictReader(io.StringIO(proc.stdout.decode("utf8", errors="replace")), delimiter="\t", quoting=csv.QUOTE_NONE):
        if word["level"] != "5" or not word["text"].strip():
            continue
        key = tuple(word[k] for k in ("block_num", "par_num", "line_num"))
        lines.setdefault(key, []).append(word)
    result = []
    for words in lines.values():
        x = min(int(w["left"]) for w in words)
        y = min(int(w["top"]) for w in words)
        X = max(int(w["left"])+int(w["width"]) for w in words)
        Y = max(int(w["top"])+int(w["height"]) for w in words)
        confidence = sum(float(w["conf"]) for w in words) / (100 * len(words))
        result.append(TextBlock(" ".join(w["text"] for w in words), confidence, ((x,y),(X,y),(X,Y),(x,Y))))
    return result


def recover_declarations(image, blocks):
    geometry = [Blk(b) for b in blocks if b.text.strip()]
    if classify_page(geometry) != "back":
        return []
    ingredients, allergens = extract_ingredients(geometry), extract_allergens(geometry)
    if ingredients.reliable and allergens.reliable:
        return []
    command = _tesseract()
    if not command:
        return []
    heading = next((b for b in geometry if b.n.startswith(("nutritioninformation","nutritionalinformation",
                                                            "nutritionfacts"))), None)
    if heading is None:
        return []
    # Many back panels stack the two declarations immediately above the nutrition
    # heading. Use its printed width, in the page's own coordinate system.
    width = heading.x1 - heading.x0
    x, y = max(0, int(heading.x0-.09*width)), max(0, int(heading.y0-.58*width))
    X, Y = min(image.shape[1], int(heading.x1+.07*width)), int(heading.y0)
    if X-x < 80 or Y-y < 45:
        return []
    crop = image[y:Y,x:X]
    angle = estimate_skew(to_grayscale(crop))
    matrix = cv2.getRotationMatrix2D(((X-x)/2,(Y-y)/2),angle,1)
    upright = cv2.warpAffine(crop,matrix,(X-x,Y-y),borderMode=cv2.BORDER_REPLICATE)
    scale = min(3.0, 1800/max(upright.shape[:2]))
    try:
        lines = _read_lines(command,cv2.resize(upright,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC))
    except (OSError, subprocess.TimeoutExpired):
        return []
    # Assemble in deskewed coordinates first; axis-aligned boxes from slanted
    # lines can overlap after mapping back to the artwork.
    local = [Blk(b) for b in lines]
    inverse = cv2.invertAffineTransform(matrix)
    extra = []
    for read, extractor, key in ((ingredients,extract_ingredients,"ingredient"),(allergens,extract_allergens,"allergen")):
        if read.reliable:
            continue
        field = extractor(local)
        if not field.found:
            continue
        first = next((b for b in local if b.n.startswith(key)),None)
        if first is None:
            continue
        text = "Ingredients: " + ", ".join(field.value) if key == "ingredient" else field.wording
        points = np.array(first.raw.bbox,dtype=float)/scale
        mapped = cv2.transform(points[None,:,:],inverse)[0]+[x,y]
        extra.append(TextBlock(text,field.confidence,tuple(map(tuple,mapped))))
    return extra
