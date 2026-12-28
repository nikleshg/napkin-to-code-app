"""Draw the harder specs: unsteady strokes, unfamiliar handwriting, crossed-out words, then a
photo of the page with tilt, uneven light, blur and noise. Run once; the JPEGs are committed.

python -m eval.hard_draw          # needs data/fonts/bench (sh detector/fonts.sh)

The fonts are ones the detector never trained on. The drawing code is separate from
detector/synth.py, though the same person wrote both, so it is not a fully independent test.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hard_specs import PORTRAIT, SPECS

SKETCHES = Path(__file__).parent / "hard"
FONTS = sorted(Path("data/fonts/bench").glob("*.ttf"))


class Hand:
    def __init__(self, image, rng):
        self.image, self.draw, self.rng = image, ImageDraw.Draw(image), rng
        self.ink = rng.choice([(30, 30, 38), (45, 60, 140), (75, 75, 80)])
        self.font = str(rng.choice(FONTS))

    def line(self, a, b, shake=5.0, width=4):
        rng = self.rng
        bend = rng.uniform(-9, 9)
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy) or 1
        points = []
        for i in range(9):
            t = i / 8
            off = bend * math.sin(math.pi * t) + rng.uniform(-shake, shake) * 0.5
            points.append((a[0] + dx * t - dy / length * off, a[1] + dy * t + dx / length * off))
        self.draw.line(points, fill=self.ink, width=width, joint="curve")

    def box(self, x, y, w, h):
        """Four separate strokes that over- or undershoot the corners."""
        rng = self.rng
        j = lambda: rng.uniform(-9, 9)  # noqa: E731
        self.line((x + j(), y + j() / 2), (x + w + j(), y + j() / 2))
        self.line((x + w + j() / 2, y + j()), (x + w + j() / 2, y + h + j()))
        self.line((x + w + j(), y + h + j() / 2), (x + j(), y + h + j() / 2))
        self.line((x + j() / 2, y + h + j()), (x + j() / 2, y + j()))

    def write(self, text, x, y, w, h, size, centre=False):
        """One word or phrase, slightly off level."""
        size = int(size * self.rng.uniform(0.9, 1.1))
        face = ImageFont.truetype(self.font, size)
        while self.draw.textlength(text, font=face) > w - 8 and size > 20:
            size -= 2
            face = ImageFont.truetype(self.font, size)
        length = self.draw.textlength(text, font=face)
        tile = Image.new("L", (int(length) + 20, size * 2), 0)
        ImageDraw.Draw(tile).text((10, size), text, font=face, fill=255, anchor="lm")
        tile = tile.rotate(self.rng.uniform(-3, 3), expand=True, resample=Image.BICUBIC)
        left = x + (w - length) / 2 - 10 if centre else x - 6 + self.rng.uniform(-6, 6)
        top = y + h / 2 - tile.height / 2 + self.rng.uniform(-4, 4)
        self.image.paste(self.ink, (int(left), int(top)), tile)

    def scribble(self, x, y, w, h):
        """A crossed-out false start, which should not appear on the page."""
        points = [(x + w * i / 14, y + h * (0.2 if i % 2 else 0.8)) for i in range(15)]
        self.draw.line(points, fill=self.ink, width=4)


def ink_page(name: str) -> Image.Image:
    rng = random.Random(name)
    size = (700, 1200) if name in PORTRAIT else (1200, 900)
    image = Image.new("RGB", size, (247, 245, 238))
    hand = Hand(image, rng)
    for kind, label, (x, y, w, h) in SPECS[name]:
        if kind == "title":
            hand.write(label, x, y, w, h, 60)
        elif kind == "text":
            hand.write(label, x, y, w, h, 40)
        elif kind == "card":
            hand.box(x, y, w, h)
        elif kind == "button":
            hand.box(x, y, w, h)
            hand.write(label, x, y, w, h, 40, centre=True)
        elif kind == "input":
            hand.box(x, y, w, h)
            if label:
                hand.write(label, x + 24, y, w - 30, min(h, 76), 34)
        elif kind == "check":
            side = 34
            hand.box(x, y + (h - side) / 2, side, side)
            hand.write(label, x + side + 22, y, w - side - 22, h, 38)
        else:
            hand.box(x, y, w, h)
            hand.line((x, y), (x + w, y + h))
            hand.line((x + w, y), (x, y + h))
    taken = [box for _, _, box in SPECS[name]]
    for _ in range(200):  # one scribble, somewhere empty
        x, y = rng.uniform(30, size[0] - 160), rng.uniform(30, size[1] - 60)
        clear = all(
            x > bx + bw or x + 120 < bx or y > by + bh or y + 36 < by for bx, by, bw, bh in taken
        )
        if clear:
            hand.scribble(x, y, 120, 36)
            break
    return image


def photograph(image: Image.Image, seed: str) -> Image.Image:
    rng = random.Random(seed + "-photo")
    gen = np.random.default_rng(rng.getrandbits(32))
    w, h = image.size
    pad_x, pad_y = int(w * 0.09), int(h * 0.09)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32(
        [
            [x + pad_x + rng.uniform(-0.045, 0.045) * w, y + pad_y + rng.uniform(-0.045, 0.045) * h]
            for x, y in src
        ]
    )
    desk = rng.choice([(96, 72, 50), (52, 56, 60), (150, 150, 146), (188, 170, 140)])
    page = cv2.warpPerspective(
        np.asarray(image),
        cv2.getPerspectiveTransform(src, dst),
        (w + 2 * pad_x, h + 2 * pad_y),
        borderValue=desk,
    ).astype(np.float32)
    H, W = page.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    angle = rng.uniform(0, 6.3)
    ramp = (xx / W - 0.5) * math.cos(angle) + (yy / H - 0.5) * math.sin(angle)
    light = 0.9 + rng.uniform(0.2, 0.42) * ramp
    shadow = np.ones((H, W), np.float32)
    corners = np.int32(
        [[W * rng.uniform(0.4, 1.2), -10], [W + 10, -10], [W + 10, H * rng.uniform(0.4, 1.0)]]
    )
    cv2.fillPoly(shadow, [corners], rng.uniform(0.62, 0.8))
    light *= cv2.GaussianBlur(shadow, (0, 0), rng.uniform(4, 18))
    page = cv2.GaussianBlur(page * light[..., None], (0, 0), rng.uniform(0.6, 1.3))
    page += gen.normal(0, rng.uniform(3, 7), (H, W, 1))
    return Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))


def main() -> None:
    if not FONTS:
        raise SystemExit("No fonts in data/fonts/bench. Run: sh detector/fonts.sh")
    SKETCHES.mkdir(exist_ok=True)
    for name in SPECS:
        photograph(ink_page(name), name).save(SKETCHES / f"{name}.jpg", quality=82)


if __name__ == "__main__":
    main()
