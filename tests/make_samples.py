#!/usr/bin/env python3
"""Generate a synthetic 10-image sample set mirroring the brief's samples.

These are clean-font renders — far easier than the graded set. They validate
the plumbing (formats, contract paths, transcription rules, degradations
handling), NOT graded-set performance. Ground truth lives in expected.json
in the brief's own expected form.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "samples"
OUT.mkdir(exist_ok=True)

LATIN_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
CJK_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
]


def font(paths, size):
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    raise FileNotFoundError(paths)


def latin(size):
    return font(LATIN_CANDIDATES, size)


def cjk(size):
    return font(CJK_CANDIDATES, size)


def us_plate(number: str, banner: str) -> Image.Image:
    img = Image.new("RGB", (640, 320), (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 6, 634, 314], radius=24, outline=(30, 30, 120), width=8)
    d.text((320, 42), banner, font=latin(44), fill=(180, 30, 30), anchor="ma")
    d.text((320, 130), number, font=latin(120), fill=(20, 20, 110), anchor="ma")
    return img


def cn_plate(text: str) -> Image.Image:
    img = Image.new("RGB", (640, 320), (16, 60, 160))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 6, 634, 314], radius=24, outline=(255, 255, 255), width=8)
    d.text((320, 92), text, font=cjk(128), fill=(255, 255, 255), anchor="ma")
    return img


def stop_sign(noise: float = 0.0) -> Image.Image:
    img = Image.new("RGB", (480, 480), (90, 90, 90))
    d = ImageDraw.Draw(img)
    cx, cy, r = 240, 240, 200
    octagon = [
        (cx + r * math.cos(math.pi / 8 + k * math.pi / 4),
         cy + r * math.sin(math.pi / 8 + k * math.pi / 4))
        for k in range(8)
    ]
    d.polygon(octagon, fill=(190, 20, 30), outline=(255, 255, 255), width=10)
    d.text((240, 195), "STOP", font=latin(96), fill=(255, 255, 255), anchor="ma")
    if noise:
        arr = np.asarray(img).astype(np.float32)
        arr += np.random.default_rng(7).normal(0, noise, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img


def speed_limit() -> Image.Image:
    img = Image.new("RGB", (400, 520), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 392, 512], outline=(10, 10, 10), width=10)
    d.text((200, 40), "SPEED", font=latin(72), fill=(10, 10, 10), anchor="ma")
    d.text((200, 140), "LIMIT", font=latin(72), fill=(10, 10, 10), anchor="ma")
    d.text((200, 260), "65", font=latin(170), fill=(10, 10, 10), anchor="ma")
    return img


def work_zone() -> Image.Image:
    img = Image.new("RGB", (560, 420), (240, 130, 20))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 552, 412], outline=(10, 10, 10), width=8)
    for i, word in enumerate(["ROAD", "WORK", "AHEAD"]):
        d.text((280, 45 + i * 118), word, font=latin(88), fill=(10, 10, 10), anchor="ma")
    return img


def advisory() -> Image.Image:
    img = Image.new("RGB", (360, 360), (245, 200, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 352, 352], outline=(10, 10, 10), width=8)
    d.text((180, 95), "35", font=latin(170), fill=(10, 10, 10), anchor="ma")
    return img


def to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def save(img: Image.Image, name: str):
    img.save(OUT / name)


def main():
    rng = np.random.default_rng(42)
    expected = {}

    # 1 — US plate CA, clean PNG
    save(us_plate("7ABC123", "CALIFORNIA"), "sample_01.png")
    expected["sample_01.png"] = "7ABC123"

    # 2 — Chinese plate Beijing, clean PNG
    save(cn_plate("京A·12345"), "sample_02.png")
    expected["sample_02.png"] = "京 A·12345"

    # 3 — US plate NY, angled JPEG (perspective warp)
    plate = to_bgr(us_plate("JHT 2951", "NEW YORK"))
    h, w = plate.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[70, 30], [w - 10, 80], [w - 60, h - 20], [10, h - 70]])
    warped = cv2.warpPerspective(plate, cv2.getPerspectiveTransform(src, dst), (w, h),
                                 borderValue=(120, 120, 120))
    cv2.imwrite(str(OUT / "sample_03.jpg"), warped, [cv2.IMWRITE_JPEG_QUALITY, 88])
    expected["sample_03.jpg"] = "JHT 2951"

    # 4 — US plate, motion blur PNG
    blurred = to_bgr(us_plate("5XYZ891", "TEXAS"))
    kernel = np.zeros((1, 25), np.float32)
    kernel[0, :] = 1.0 / 25
    blurred = cv2.filter2D(blurred, -1, kernel)
    cv2.imwrite(str(OUT / "sample_04.png"), blurred)
    expected["sample_04.png"] = "5XYZ891"

    # 5 — Chinese plate Shanghai, low light + glare JPEG
    sh = to_bgr(cn_plate("沪B·88888")).astype(np.float32) * 0.45
    yy, xx = np.mgrid[0:320, 0:640]
    glare = np.exp(-(((xx - 470) ** 2) / (2 * 90 ** 2) + ((yy - 90) ** 2) / (2 * 60 ** 2)))
    sh += (glare * 200)[:, :, None]
    cv2.imwrite(str(OUT / "sample_05.jpg"), np.clip(sh, 0, 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    expected["sample_05.jpg"] = "沪 B·88888"

    # 6 — Stop sign, clean PNG
    save(stop_sign(), "sample_06.png")
    expected["sample_06.png"] = "STOP"

    # 7 — Stop sign, sensor noise TIFF
    save(stop_sign(noise=26.0), "sample_07.tiff")
    expected["sample_07.tiff"] = "STOP"

    # 8 — Speed limit sign JPEG
    save(speed_limit(), "sample_08.jpg")
    expected["sample_08.jpg"] = "SPEED LIMIT 65"

    # 9 — Work zone sign, multi-line PNG
    save(work_zone(), "sample_09.png")
    expected["sample_09.png"] = "ROAD WORK AHEAD"

    # 10 — Advisory speed plaque TIFF
    save(advisory(), "sample_10.tiff")
    expected["sample_10.tiff"] = "35"

    (HERE / "expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=2))
    print(f"wrote {len(expected)} samples to {OUT}")


if __name__ == "__main__":
    main()
