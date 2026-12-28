"""Draw the specs as shaky hand-drawn wireframes. Run once; the PNGs are committed.

python -m eval.draw /path/to/handwriting.ttf
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .specs import SPECS

SKETCHES = Path(__file__).parent / "sketches"
INK = (35, 35, 45)


def line(draw, rng, a, b):
    steps = 8
    points = [
        (
            a[0] + (b[0] - a[0]) * i / steps + rng.uniform(-3, 3),
            a[1] + (b[1] - a[1]) * i / steps + rng.uniform(-3, 3),
        )
        for i in range(steps + 1)
    ]
    draw.line(points, fill=INK, width=4, joint="curve")


def box(draw, rng, x, y, w, h):
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        line(draw, rng, a, b)


def write(draw, font_path, text, x, y, w, h, size, centre):
    font = ImageFont.truetype(font_path, size)
    while draw.textlength(text, font=font) > w - 10 and size > 18:
        size -= 2
        font = ImageFont.truetype(font_path, size)
    left = x + (w - draw.textlength(text, font=font)) / 2 if centre else x
    draw.text((left, y + h / 2), text, font=font, fill=INK, anchor="lm")


def render(name, elements, font_path) -> Image.Image:
    rng = random.Random(name)
    image = Image.new("RGB", (1200, 900), (248, 247, 242))
    draw = ImageDraw.Draw(image)
    for kind, label, (x, y, w, h) in elements:
        if kind == "title":
            write(draw, font_path, label, x, y, w, h, 58, centre=False)
        elif kind == "text":
            write(draw, font_path, label, x, y, w, h, 36, centre=False)
        elif kind == "button":
            box(draw, rng, x, y, w, h)
            write(draw, font_path, label, x, y, w, h, 38, centre=True)
        elif kind == "input":
            box(draw, rng, x, y, w, h)
            write(draw, font_path, label, x + 24, y, w - 24, min(h, 80), 34, centre=False)
        else:
            box(draw, rng, x, y, w, h)
            line(draw, rng, (x, y), (x + w, y + h))
            line(draw, rng, (x + w, y), (x, y + h))
    return image


def main() -> None:
    SKETCHES.mkdir(exist_ok=True)
    for name, elements in SPECS.items():
        render(name, elements, sys.argv[1]).save(SKETCHES / f"{name}.png", optimize=True)


if __name__ == "__main__":
    main()
