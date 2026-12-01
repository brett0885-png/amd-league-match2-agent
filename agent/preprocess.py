"""Image preprocessing variants for degraded plate/sign images.

The graded set applies noise, blur, glare, low light and off-axis angles.
No single cleanup wins on all of them, so we produce a small set of variants
and let the pipeline keep the read with the best OCR confidence.
All functions take and return BGR uint8 numpy arrays (OpenCV convention).
"""

import cv2
import numpy as np


def _unsharp(img: np.ndarray, amount: float = 1.2, radius: int = 3) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def _clahe_luminance(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def variant_raw(img: np.ndarray) -> np.ndarray:
    return img


def variant_enhance(img: np.ndarray) -> np.ndarray:
    """Upscale small images, equalize luminance, sharpen. The generalist."""
    h, w = img.shape[:2]
    if max(h, w) < 800:
        img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return _unsharp(_clahe_luminance(img))


def variant_denoise(img: np.ndarray) -> np.ndarray:
    """For sensor noise / low light: denoise first, then enhance."""
    denoised = cv2.fastNlMeansDenoisingColored(img, None, 8, 8, 7, 21)
    return _unsharp(_clahe_luminance(denoised))


def variant_glare(img: np.ndarray) -> np.ndarray:
    """Suppress blown-out glare: compress highlights, then enhance."""
    # Soft-clip highlights so saturated blobs stop swallowing strokes.
    clipped = np.clip((img.astype(np.float32) / 255.0) ** 1.4 * 255.0, 0, 255).astype(np.uint8)
    return _unsharp(_clahe_luminance(clipped))


# Order matters only for tie-breaking; the pipeline scores every variant.
VARIANTS = [
    ("raw", variant_raw),
    ("enhance", variant_enhance),
    ("denoise", variant_denoise),
    ("glare", variant_glare),
]
