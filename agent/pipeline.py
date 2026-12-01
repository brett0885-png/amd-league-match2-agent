"""Pipeline: image -> preprocess variants -> engine -> brief-rule assembly.

Every variant is read and the read with the best score wins. Score rewards
mean OCR confidence and text coverage, so an empty-but-confident read cannot
beat a fuller one. Returns (text, confidence, detail-dict).
"""

import cv2
import numpy as np

from . import postprocess, preprocess


def load_image(path: str) -> np.ndarray:
    """Read PNG/JPEG/TIFF via numpy buffer so any path/format works."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not decode image: {path}")
    return img


def _score(lines) -> float:
    if not lines:
        return 0.0
    mean_conf = sum(c for _, _, c in lines) / len(lines)
    chars = sum(len(t.strip()) for _, t, _ in lines)
    return mean_conf * (1.0 + min(chars, 24) / 24.0)


def run_on_image(engine, path: str):
    img = load_image(path)
    best = None
    for name, fn in preprocess.VARIANTS:
        try:
            lines = engine.read(fn(img))
        except Exception:
            continue
        s = _score(lines)
        if best is None or s > best[0]:
            best = (s, name, lines)
    if best is None:
        return "", 0.0, {"variant": None, "lines": []}
    _, variant_name, lines = best
    text, kept = postprocess.assemble(lines)
    conf = sum(c for _, _, c in kept) / len(kept) if kept else 0.0
    return text, float(conf), {
        "variant": variant_name,
        "lines": [[y, t, c] for y, t, c in lines],
        "kept": [[y, t, c] for y, t, c in kept],
    }
