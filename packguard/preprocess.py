"""
preprocess.py
-------------
Lean OpenCV preprocessing for the OCR-fallback path (images, or PDF pages
rendered to images when no text layer exists).

Scope note: this pipeline targets *soft-copy / pre-print* packaging input
(digital proofs, rendered PDF pages, design-tool exports) — not photos of
physical packaging. That means we deliberately skip photo-specific steps
(perspective correction for curved surfaces, glare/reflection masking,
heavy denoising for camera sensor noise) since they don't apply here and
would only risk degrading clean input. If a later requirement adds
"photograph of printed packaging" as an input type, those steps get added
back as an additional branch, not by changing this one.

Each step is a standalone function so you can A/B test "raw vs individual
step vs full pipeline" against real sample pages and keep only what
measurably helps.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Individual steps
# ---------------------------------------------------------------------------

def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR -> grayscale. First step for most of what follows."""
    if len(image.shape) == 2:
        return image  # already grayscale
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_contrast(gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Useful if the soft-copy export has low-contrast text (e.g. light gray
    on white, common in some design-tool PDF exports) or uneven background
    shading behind text blocks. Safe default settings below; tune
    clip_limit upward only if testing shows contrast is genuinely an issue
    — too aggressive and it introduces noise in flat background areas.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def denoise(gray: np.ndarray, strength: int = 7) -> np.ndarray:
    """
    Light denoising. Mainly relevant if the PDF page was rasterized from a
    JPEG-compressed source (compression artifacts) rather than a clean
    vector export. Keep `strength` low — over-denoising erodes thin
    character strokes and will hurt recognition accuracy, not help it.
    """
    return cv2.fastNlMeansDenoising(gray, h=strength)


def estimate_skew(gray: np.ndarray, max_angle: float = 5.0, step: float = 0.25) -> float:
    """
    Skew angle in degrees (search range +/-max_angle), by projection profile: rotate a downscaled
    binarized copy through candidate angles; the angle whose row-sum profile has the highest variance
    (sharpest text-line peaks) wins.

    Why not cv2.minAreaRect on all dark pixels (the first version): on a full-page image it fits the
    page/artwork boundary rather than text lines, and OpenCV >= 4.5 returns angles in (0, 90], which
    turned a straight page into a 90-degree rotation. The search is capped at +/-max_angle so a bad
    estimate can never rotate a page by a large amount.
    """
    h, w = gray.shape[:2]
    scale = 800.0 / max(h, w)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    sh, sw = bw.shape
    center = (sw // 2, sh // 2)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step, step):
        m = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST)
        score = np.var(rot.sum(axis=1, dtype=np.float64))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def rotate_small(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate by a small angle about the centre, keeping size (works for gray or colour)."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def deskew(image: np.ndarray, max_angle: float = 5.0, step: float = 0.25, min_angle: float = 0.5) -> np.ndarray:
    """
    Correct small rotational skew (e.g. a scanned proof). Accepts gray or colour; the angle is
    estimated on grayscale, and the rotation is applied to the image as given, so colour survives.
    Returns the image unchanged if the estimated skew is below min_angle (avoids needless blur).
    """
    angle = estimate_skew(to_grayscale(image), max_angle, step)
    return image if abs(angle) < min_angle else rotate_small(image, angle)


def binarize(gray: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """
    Binarize to black/white. For clean digital exports, Otsu's global
    threshold is usually enough and is less likely to introduce artifacts
    than adaptive thresholding. Adaptive is kept available for pages with
    uneven background shading (e.g. a colored band behind nutrition text).

    NOTE: PaddleOCR's own models are generally trained on non-binarized
    (grayscale/color) input and often perform *better* without a hard
    binarization step. Treat this function as optional/experimental —
    benchmark with and without it before wiring it into the default
    pipeline.
    """
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif method == "adaptive":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
        )
    else:
        raise ValueError(f"Unknown binarize method: {method}")


def upscale_if_small(image: np.ndarray, min_dimension: int = 1600) -> np.ndarray:
    """
    Upscale small text regions. Nutrition tables are dense and small even
    in a clean digital export — if the source image's shorter side is
    below `min_dimension` px, scale it up before OCR. INTER_CUBIC gives
    smoother results than INTER_LINEAR for text upscaling.
    """
    h, w = image.shape[:2]
    shorter_side = min(h, w)
    if shorter_side >= min_dimension:
        return image

    scale = min_dimension / shorter_side
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def preprocess_for_ocr(
    image: np.ndarray,
    use_clahe: bool = False,
    use_denoise: bool = False,
    use_deskew: bool = True,
    use_binarize: bool = False,
    grayscale: bool = False,
    min_dimension: int = 0,
) -> np.ndarray:
    """
    Default pipeline for packaging input: COLOUR IS KEPT, only a cheap deskew is applied.

    Why colour is kept (measured on the Noice Date Bites photos, two different OCR engines):
    converting to grayscale + CLAHE lost the "No Palm Oil" claim, the "Storage Instructions" line and
    part of the product name; leaving the colour image untouched recovered them. Packaging artwork
    uses coloured panels (light text on blue, orange on red) whose luminance can be nearly equal, so a
    grayscale conversion can erase exactly the contrast that makes the text readable.

    Everything else is opt-in and should be switched on per sample after checking OCR output:
      use_clahe    contrast boost on the L channel only (colour kept)
      use_denoise  only for JPEG-compressed sources; erodes thin strokes if overused
      use_binarize black/white; hurts PaddleOCR on most inputs (implies grayscale)
      grayscale    return a single channel
      min_dimension  upscale so the shorter side is at least this many px (0 = off; it did not help here)
    """
    result = upscale_if_small(image, min_dimension=min_dimension) if min_dimension else image
    if result.ndim == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    elif result.shape[2] == 4:
        result = cv2.cvtColor(result, cv2.COLOR_BGRA2BGR)

    if use_deskew:
        result = deskew(result)
    if use_clahe:
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        result = cv2.cvtColor(cv2.merge([enhance_contrast(l), a, b]), cv2.COLOR_LAB2BGR)
    if use_denoise:
        result = cv2.fastNlMeansDenoisingColored(result, None, 7, 7, 7, 21)
    if use_binarize:
        return binarize(to_grayscale(result), method="adaptive")
    return to_grayscale(result) if grayscale else result
