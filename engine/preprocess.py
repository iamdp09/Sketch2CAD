"""Pipeline step 1: grayscale, denoise, threshold, remove small specks."""

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.morphology import remove_small_holes

from .errors import EngineError

BLANK_MSG = "The image appears to be blank: no dark lines were found."
PHOTO_MSG = ("This looks like a photo or a shaded image, not a clean line sketch. "
             "Use dark lines on a light background.")


MAX_PIXELS = 50_000_000


def image_size(path):
    """(width, height) from the file header, without decoding the pixels."""
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        raise EngineError("Could not read the image. Upload a PNG or JPG file.")


def _exif_orientation(path):
    try:
        with Image.open(path) as im:
            return int(im.getexif().get(0x0112, 1))
    except Exception:
        return 1


def _load_oriented(path):
    """Decode with the EXIF orientation applied, as browsers show the image."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(white, rgba)
        return np.asarray(im.convert("L"), dtype=np.uint8).copy()


def load_gray(path) -> np.ndarray:
    w, h = image_size(path)
    if w * h > MAX_PIXELS:
        raise EngineError(f"The image is too large ({w} x {h} pixels). "
                          f"The limit is {MAX_PIXELS // 1_000_000} megapixels.")
    if _exif_orientation(path) != 1:
        try:
            return _load_oriented(path)
        except Exception:
            raise EngineError("Could not read the image. Upload a PNG or JPG file.")
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        raise EngineError("Could not read the image. Upload a PNG or JPG file.")
    if img.dtype != np.uint8:
        img = (img / 257).astype(np.uint8) if img.dtype == np.uint16 else img.astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        # composite transparency onto white
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Return a boolean mask of stroke pixels."""
    h, w = gray.shape
    if int(gray.max()) - int(gray.min()) < 20 or int((gray < 128).sum()) < 20:
        raise EngineError(BLANK_MSG)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    midtone = float(((blur > 70) & (blur < 185)).mean())
    _, binimg = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    fg = binimg > 0
    if midtone > 0.25 or fg.mean() > 0.35:
        raise EngineError(PHOTO_MSG)

    # remove specks
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    min_area = max(16, int(2e-5 * h * w))
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = keep[labels]
    if mask.sum() == 0:
        raise EngineError(BLANK_MSG)
    return mask


def stroke_width(mask: np.ndarray, skel: np.ndarray) -> float:
    """Typical stroke width in pixels: twice the median distance-to-background on the skeleton."""
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    vals = dt[skel]
    return float(2.0 * np.median(vals)) if vals.size else 1.0


def fill_small_holes(mask: np.ndarray, width_px: float) -> np.ndarray:
    """Fill pinholes inside thick strokes so the skeleton does not get tiny loops."""
    return remove_small_holes(mask, max_size=max(4, int(width_px * width_px)))
