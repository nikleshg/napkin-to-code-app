"""Draw random wireframes that look hand-drawn and photographed, with a box for every element.

The detector learns only from these. `render(seed)` returns an RGB image and a list of
(class name, x1, y1, x2, y2). Small controls the detector has no class for (checkboxes,
switches, sliders, the phone outline) are drawn but not labelled, so it learns to skip them.
"""

from __future__ import annotations

import io
import math
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import CLASSES

FONTS = sorted(Path("data/fonts/train").glob("*.ttf"))
WORDS = (
    "Login Sign up Home Menu Submit Next Back Cancel Save Send Search Profile Settings Start Play "
    "Quiz Score Title Name Email Password Phone number Address Welcome to the app Choose a level "
    "Contact us About Help Share Delete Edit Add new item Total Price Buy now Cart Photo Gallery "
    "Enviar Voltar Entrar Cadastro Senha Nome Jogar Sair Ajuda Fotografia Selecione função equipe "
    "Reset Solution Shapes Angles Go Math Dictionary Music Camera Map Weather Today News Read more"
).split()


@lru_cache(maxsize=512)
def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


class Pen:
    """Shaky strokes in one ink, so a page looks like one person drew it."""

    def __init__(self, layer: Image.Image, rng: random.Random):
        self.draw = ImageDraw.Draw(layer)
        self.layer = layer
        self.rng = rng
        kind = rng.random()
        if kind < 0.45:  # black pen
            v = rng.randint(10, 60)
            self.ink = (v, v, v + rng.randint(0, 15))
        elif kind < 0.75:  # pencil
            v = rng.randint(80, 140)
            self.ink = (v, v, v)
        elif kind < 0.9:  # blue ballpoint
            self.ink = (rng.randint(30, 70), rng.randint(50, 100), rng.randint(150, 210))
        else:  # red or green marker
            self.ink = rng.choice([(170, 40, 40), (30, 110, 60)])
        if rng.random() < 0.15:  # a light hand
            self.ink = tuple(min(200, v + rng.randint(60, 120)) for v in self.ink)
        self.width = rng.choice([1, 2, 2, 2, 3, 3, 4, 5])
        self.jitter = rng.uniform(0.4, 2.2)
        self.overshoot = rng.choice([0, 0, rng.uniform(0, 7)])
        self.hand = str(rng.choice(FONTS))

    def line(self, a, b, width=None, jitter=None):
        rng = self.rng
        jitter = self.jitter if jitter is None else jitter
        length = math.dist(a, b)
        steps = max(2, int(length / 40))
        dx, dy = (b[0] - a[0]) / max(length, 1), (b[1] - a[1]) / max(length, 1)
        over = self.overshoot * rng.uniform(-0.6, 1)
        a = (a[0] - dx * over, a[1] - dy * over)
        b = (b[0] + dx * over, b[1] + dy * over)
        bow = rng.gauss(0, min(4, length * 0.008))
        points = []
        for i in range(steps + 1):
            t = i / steps
            off = bow * math.sin(math.pi * t) + rng.uniform(-jitter, jitter)
            x = a[0] + (b[0] - a[0]) * t - dy * off
            points.append((x, a[1] + (b[1] - a[1]) * t + dx * off))
        self.draw.line(points, fill=self.ink, width=width or self.width, joint="curve")

    def rect(self, x1, y1, x2, y2, rounded=False):
        rng = self.rng
        if rounded and min(x2 - x1, y2 - y1) >= 8:
            r = min(x2 - x1, y2 - y1) * rng.uniform(0.2, 0.45)
            self.draw.rounded_rectangle((x1, y1, x2, y2), r, outline=self.ink, width=self.width)
            return
        skew = rng.uniform(0, min(6, (y2 - y1) * 0.08))
        c = [
            (x + rng.uniform(-skew, skew), y + rng.uniform(-skew, skew))
            for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        ]
        for i in range(4):
            self.line(c[i], c[(i + 1) % 4])

    def squiggle(self, x1, x2, y, height):
        """A wavy line standing in for writing."""
        rng = self.rng
        period = max(6, height * rng.uniform(0.7, 2.2))
        flat = rng.random() < 0.15
        amp = 0.6 if flat else height * rng.uniform(0.15, 0.5)
        phase = rng.uniform(0, 6.3)
        points = []
        x = x1
        while x <= x2:
            wobble = math.sin(phase + (x - x1) / period * 6.283)
            points.append((x, y + amp * wobble + rng.uniform(-1, 1)))
            x += max(2, period / 8)
        if len(points) > 1:
            self.draw.line(points, fill=self.ink, width=self.width, joint="curve")

    def words(self, box, size, align="left", text=None):
        """Handwriting inside `box`; returns the tight box around the ink, or None."""
        rng = self.rng
        x1, y1, x2, y2 = box
        if text is None:
            start = rng.randrange(len(WORDS))
            text = " ".join(WORDS[start : start + rng.choice([1, 1, 2, 2, 3, 4])])
            if rng.random() < 0.1:
                text = str(rng.randint(0, 999))
            if rng.random() < 0.2:
                text = text.upper()
        size = max(9, int(size))
        face = font(self.hand, size)
        while self.draw.textlength(text, font=face) > x2 - x1 and size > 9:
            size = max(9, int(size * 0.85))
            face = font(self.hand, size)
        width = self.draw.textlength(text, font=face)
        if width > (x2 - x1) * 1.05:
            return None
        left = {"left": x1, "centre": (x1 + x2 - width) / 2, "right": x2 - width}[align]
        stroke = 1 if self.width >= 4 and size > 24 else 0
        at = (left, (y1 + y2) / 2)
        self.draw.text(at, text, font=face, fill=self.ink, anchor="lm", stroke_width=stroke)
        return self.draw.textbbox(at, text, font=face, anchor="lm", stroke_width=stroke)


class Page:
    def __init__(self, pen: Pen, rng: random.Random, unit: float):
        self.pen, self.rng, self.unit = pen, rng, unit
        self.boxes: list[tuple] = []

    def label(self, name, box):
        if box:
            self.boxes.append((name, *box))

    def text(self, x1, y1, x2, y2):
        rng, pen, u = self.rng, self.pen, self.unit
        style = rng.random()
        h = y2 - y1
        align = rng.choice(["left", "left", "centre"])
        if style < 0.45:  # handwritten words, sometimes two lines counted as one block
            size = min(h * 0.9, u * rng.uniform(3.5, 9))
            lines = rng.choice([2, 2, 3]) if h > size * 2.4 and rng.random() < 0.45 else 1
            lines = min(lines, max(1, int(h / (size * 1.15))))
            got = []
            for i in range(lines):
                row = (x1, y1 + i * size * 1.15, x2, y1 + (i + 1) * size * 1.15)
                got.append(pen.words(row, size, align))
            got = [g for g in got if g]
            if got:
                self.label(
                    "text",
                    (
                        min(g[0] for g in got),
                        min(g[1] for g in got),
                        max(g[2] for g in got),
                        max(g[3] for g in got),
                    ),
                )
            return
        line_h = max(8, u * rng.uniform(2.5, 6))
        lead = rng.uniform(1.2, 2.4)  # loosely spaced lines are still one block of writing
        lines = max(1, int(h / (line_h * lead)))
        if style < 0.7:  # one short squiggle
            lines = 1
        lines = rng.randint(1, min(lines, 9))
        width = (x2 - x1) * rng.uniform(0.3, 1.0)
        left = x1 if align == "left" else (x1 + x2 - width) / 2
        ruled = rng.random() < 0.3  # plain strokes instead of waves
        right = left
        for i in range(lines):
            y = y1 + line_h * 0.5 + i * line_h * lead
            end = left + width * (rng.uniform(0.55, 1.0) if i else 1.0)
            if ruled:
                pen.line((left, y), (end, y + rng.uniform(-3, 3)))
            else:
                x = left
                while x < end - line_h:  # broken into "words"
                    stop = min(end, x + rng.uniform(1.5, 6) * line_h)
                    pen.squiggle(x, stop, y, line_h * 0.6)
                    x = stop + line_h * rng.uniform(0.3, 1.0)
            right = max(right, end)
        self.label("text", (left, y1, right, y1 + line_h * (lead * (lines - 1) + 1)))

    def button(self, x1, y1, x2, y2):
        rng, pen = self.rng, self.pen
        shape = rng.random()
        if shape < 0.06:
            pen.draw.ellipse((x1, y1, x2, y2), outline=pen.ink, width=pen.width)
        else:
            pen.rect(x1, y1, x2, y2, rounded=shape < 0.3)
        h, w = y2 - y1, x2 - x1
        inner = (x1 + w * 0.06, y1, x2 - w * 0.06, y2)
        content = rng.random()
        if content < 0.75:
            pen.words(inner, min(h * rng.uniform(0.35, 0.75), self.unit * 7), "centre")
        elif content < 0.9:
            cx, half = (x1 + x2) / 2, w * rng.uniform(0.15, 0.38)
            pen.squiggle(cx - half, cx + half, (y1 + y2) / 2, min(h * 0.4, self.unit * 4))
        else:  # an arrow or a plus
            cx, cy, r = (x1 + x2) / 2, (y1 + y2) / 2, min(w, h) * 0.25
            pen.line((cx - r, cy), (cx + r, cy))
            if rng.random() < 0.5:
                pen.line((cx, cy - r), (cx, cy + r))
            else:
                pen.line((cx - r, cy), (cx - r * 0.3, cy - r * 0.6))
                pen.line((cx - r, cy), (cx - r * 0.3, cy + r * 0.6))
        self.label("button", (x1, y1, x2, y2))

    def input(self, x1, y1, x2, y2):
        rng, pen = self.rng, self.pen
        h, w = y2 - y1, x2 - x1
        underline = rng.random() < 0.08
        if underline:
            pen.line((x1, y2), (x2, y2))
        else:
            pen.rect(x1, y1, x2, y2, rounded=rng.random() < 0.1)
        content = rng.random()
        left = x1 + max(6, w * 0.04)
        if content < 0.3:  # hint text, left aligned
            pen.words((left, y1, x2 - 6, y2), min(h * 0.55, self.unit * 5), "left")
        elif content < 0.65:  # squiggle starting at the left
            end = left + w * rng.uniform(0.15, 0.7)
            pen.squiggle(left, end, y1 + h * rng.uniform(0.45, 0.65), min(h * 0.35, self.unit * 3))
        elif content < 0.72:  # magnifier
            r = h * 0.18
            cx, cy = x2 - h * 0.6, (y1 + y2) / 2
            pen.draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=pen.ink, width=pen.width)
            pen.line((cx + r * 0.7, cy + r * 0.7), (cx + r * 1.8, cy + r * 1.8))
        self.label("input", (x1, y1, x2, y2))

    def image(self, x1, y1, x2, y2):
        rng, pen = self.rng, self.pen
        style = rng.random()
        w, h = x2 - x1, y2 - y1
        if style < 0.7:
            pen.rect(x1, y1, x2, y2)
            pen.line((x1, y1), (x2, y2))
            pen.line((x2, y1), (x1, y2))
        elif style < 0.85:  # mountains and a sun
            pen.rect(x1, y1, x2, y2)
            base = y2 - h * 0.1
            peak = (x1 + w * 0.35, y1 + h * 0.35)
            pen.line((x1 + w * 0.08, base), peak)
            pen.line(peak, (x1 + w * 0.62, base))
            pen.line((x1 + w * 0.45, base - h * 0.2), (x1 + w * 0.7, y1 + h * 0.5))
            pen.line((x1 + w * 0.7, y1 + h * 0.5), (x1 + w * 0.93, base))
            r = min(w, h) * 0.1
            sx, sy = x1 + w * 0.75, y1 + h * 0.22
            pen.draw.ellipse((sx - r, sy - r, sx + r, sy + r), outline=pen.ink, width=pen.width)
        elif style < 0.93:  # crossed circle
            pen.draw.ellipse((x1, y1, x2, y2), outline=pen.ink, width=pen.width)
            for dx in (-1, 1):
                a = ((x1 + x2) / 2 - dx * w * 0.35, y1 + h * 0.15)
                b = ((x1 + x2) / 2 + dx * w * 0.35, y2 - h * 0.15)
                pen.line(a, b)
        else:
            pen.rect(x1, y1, x2, y2)
            pen.words((x1, y1, x2, y2), h * 0.3, "centre", rng.choice(["IMG", "Image", "photo"]))
        self.label("image", (x1, y1, x2, y2))

    def distractor(self, x1, y1, x2, y2):
        rng, pen = self.rng, self.pen
        s = min(y2 - y1, self.unit * rng.uniform(4, 7))
        cy = (y1 + y2) / 2
        kind = rng.choice(["check", "radio", "switch", "slider", "rule"])
        if kind in ("check", "radio"):
            if kind == "check":
                pen.rect(x1, cy - s / 2, x1 + s, cy + s / 2)
                if rng.random() < 0.5:
                    pen.line((x1 + s * 0.2, cy), (x1 + s * 0.45, cy + s * 0.3))
                    pen.line((x1 + s * 0.45, cy + s * 0.3), (x1 + s, cy - s * 0.6))
            else:
                pen.draw.ellipse(
                    (x1, cy - s / 2, x1 + s, cy + s / 2), outline=pen.ink, width=pen.width
                )
            if x2 - x1 > s * 4 and rng.random() < 0.7:
                box = pen.words((x1 + s * 1.6, cy - s, x2, cy + s), s, "left")
                self.label("text", box)
        elif kind == "switch":
            pen.draw.rounded_rectangle(
                (x1, cy - s / 2, x1 + s * 2, cy + s / 2), s / 2, outline=pen.ink, width=pen.width
            )
            pen.draw.ellipse(
                (x1 + s * 1.1, cy - s * 0.4, x1 + s * 1.9, cy + s * 0.4),
                outline=pen.ink,
                width=pen.width,
            )
        elif kind == "slider":
            pen.line((x1, cy), (x2, cy))
            k = x1 + (x2 - x1) * rng.random()
            pen.draw.ellipse((k - s / 3, cy - s / 3, k + s / 3, cy + s / 3), fill=pen.ink)
        else:
            pen.line((x1, cy), (x2, cy))

    def cell(self, x1, y1, x2, y2, depth=0):
        """Put one thing, or a card of things, somewhere inside the cell."""
        rng, u = self.rng, self.unit
        w, h = x2 - x1, y2 - y1
        if w < u * 6 or h < u * 3:
            return
        if depth == 0 and w > u * 30 and h > u * 22 and rng.random() < 0.18:
            self.pen.rect(x1, y1, x2, y2, rounded=rng.random() < 0.15)
            self.label("box", (x1, y1, x2, y2))
            pad = u * rng.uniform(2, 4)
            self.stack(x1 + pad, y1 + pad, x2 - pad, y2 - pad, depth + 1)
            return
        kind = rng.choices(["text", "button", "input", "image", "distractor"], [34, 27, 17, 14, 8])[
            0
        ]
        if kind == "text":
            self.text(x1, y1, x2, y1 + h * rng.uniform(0.6, 1.0))
            return
        if kind == "distractor":
            self.distractor(x1, y1, x2, y2)
            return
        if kind == "button":
            bw = min(w, max(u * 9, w * rng.uniform(0.35, 1.0)))
            bh = min(h, u * rng.uniform(5.5, 14))
            if rng.random() < 0.08:  # square tile
                bw = bh = min(w, h)
        elif kind == "input":
            bw = w * rng.uniform(0.6, 1.0)
            bh = min(h, u * rng.uniform(5.5, 11))
            if h > u * 24 and rng.random() < 0.08:  # message field
                bh = h * 0.8
        else:
            bw = w * rng.uniform(0.35, 1.0)
            bh = min(h, bw * rng.uniform(0.5, 1.4))
            bw = min(bw, max(bh * 2.2, u * 8))
        if bh < u * 3 or bw < u * 4:
            return
        left = x1 + (w - bw) * rng.choice([0, 0.5, 0.5, rng.random()])
        top = y1 + (h - bh) * rng.random()
        getattr(self, kind)(left, top, left + bw, top + bh)

    def stack(self, x1, y1, x2, y2, depth=0):
        """Fill an area with rows of one to three cells."""
        rng, u = self.rng, self.unit
        y = y1
        big = depth == 0 and rng.random() < 0.18  # one picture across much of the page
        while y2 - y > u * 5:
            if big and y2 - y > u * 30 and rng.random() < 0.6:
                h = min(y2 - y, (x2 - x1) * rng.uniform(0.45, 1.1))
                inset = (x2 - x1) * rng.uniform(0, 0.08)
                self.image(x1 + inset, y, x2 - inset, y + h)
                y += h + u * rng.uniform(1.5, 5)
                big = False
                continue
            h = min(y2 - y, u * rng.choice([7, 9, 11, 13, 17, 24, 36]) * rng.uniform(0.8, 1.2))
            columns = rng.choices([1, 2, 3], [70, 20, 10])[0]
            if (x2 - x1) / columns < u * 14:
                columns = 1
            gap = u * rng.uniform(1.5, 5)
            width = (x2 - x1 - gap * (columns - 1)) / columns
            for i in range(columns):
                left = x1 + i * (width + gap)
                self.cell(left, y, left + width, y + h, depth)
            y += h + u * rng.uniform(1, 5)
            if rng.random() < 0.06:
                y += u * rng.uniform(6, 25)  # blank stretch


def paper_and_photo(ink: Image.Image, boxes, rng: random.Random, clean: bool):
    """Lay the ink on paper, then photograph it: desk, tilt, shadow, blur, noise, JPEG."""
    w, h = ink.size
    gen = np.random.default_rng(rng.getrandbits(32))
    base = rng.randint(225, 255)
    tint = np.array([base, base - rng.randint(0, 5), base - rng.randint(0, 14)], np.float32)
    mask = (np.asarray(ink.convert("L"), np.float32) < 250)[..., None]
    page = np.where(mask, np.asarray(ink, np.float32), tint)
    if rng.random() < 0.12:  # ruled or grid paper
        step = rng.randint(18, 40)
        line = tint - rng.uniform(20, 45)
        free = ~mask[..., 0]
        page[::step][free[::step]] = line
        if rng.random() < 0.5:
            page[:, ::step][free[:, ::step]] = line
    page = page.clip(0, 255).astype(np.uint8)

    if not clean:
        margin = [rng.uniform(0, 0.14) for _ in range(4)]
        ow, oh = int(w * (1 + margin[0] + margin[2])), int(h * (1 + margin[1] + margin[3]))
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        tilt = 0.035
        dst = np.float32(
            [
                [
                    x + margin[0] * w + rng.uniform(-tilt, tilt) * w,
                    y + margin[1] * h + rng.uniform(-tilt, tilt) * h,
                ]
                for x, y in src
            ]
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        desk = rng.choice([rng.randint(20, 90), rng.randint(120, 215), base - rng.randint(5, 40)])
        colour = [max(0, desk - rng.randint(0, 30)) for _ in range(3)]
        page = cv2.warpPerspective(page, matrix, (ow, oh), borderValue=colour)
        warped = []
        for name, x1, y1, x2, y2 in boxes:
            pts = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
            pts = cv2.perspectiveTransform(pts, matrix)[0]
            warped.append((name, *pts.min(0).tolist(), *pts.max(0).tolist()))
        boxes, w, h = warped, ow, oh

        # Uneven light, sometimes with a hard-edged shadow from a hand or phone.
        angle = rng.uniform(0, 6.3)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = (xx / w - 0.5) * math.cos(angle) + (yy / h - 0.5) * math.sin(angle)
        light = rng.uniform(0.72, 1.05) + rng.uniform(0, 0.4) * ramp
        if rng.random() < 0.3:
            shadow = np.ones((h, w), np.float32)
            corners = [(rng.uniform(-0.3, 1.3), rng.uniform(-0.3, 1.3)) for _ in "1234"]
            pts = np.int32([[a * w, b * h] for a, b in corners])
            cv2.fillPoly(shadow, [pts], rng.uniform(0.6, 0.85))
            light *= cv2.GaussianBlur(shadow, (0, 0), rng.uniform(1, 15))
        page = np.clip(page * light[..., None], 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            page = cv2.GaussianBlur(page, (0, 0), rng.uniform(0.3, 1.3))
        noise = gen.normal(0, rng.uniform(0, 6), page.shape[:2]).astype(np.float32)
        page = np.clip(page + noise[..., None], 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        page = np.repeat(cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
    out = io.BytesIO()
    Image.fromarray(page).save(out, "JPEG", quality=rng.randint(45, 95))
    return Image.open(out).convert("RGB"), boxes


def render(seed: int):
    rng = random.Random(seed)
    if not FONTS:
        raise FileNotFoundError("No fonts in data/fonts/train. Run: sh detector/fonts.sh")
    shape = rng.random()
    if shape < 0.55:  # phone screen
        w = rng.randint(340, 560)
        h = int(w * rng.uniform(1.55, 2.05))
    elif shape < 0.8:  # desktop sketch
        w = rng.randint(760, 1100)
        h = int(w * rng.uniform(0.6, 0.85))
    else:
        w, h = rng.randint(500, 900), rng.randint(500, 900)
    ink = Image.new("RGB", (w, h), "white")
    pen = Pen(ink, rng)
    unit = min(w, h) / 100 * rng.uniform(0.85, 1.2)
    page = Page(pen, rng, unit)

    pad = unit * rng.uniform(2, 9)
    x1, y1, x2, y2 = pad, pad, w - pad, h - pad
    if rng.random() < 0.65:  # the outline of a phone or browser window is not an element
        pen.rect(x1, y1, x2, y2, rounded=rng.random() < 0.15)
        inset = unit * rng.uniform(2, 6)
        x1, y1, x2, y2 = x1 + inset, y1 + inset, x2 - inset, y2 - inset
        if rng.random() < 0.3:  # title bar
            bar = y1 + unit * rng.uniform(7, 13)
            pen.line((x1 - inset, bar), (x2 + inset, bar))
            page.text(x1 + unit * 3, y1, x2 - unit * 3, bar - unit)
            y1 = bar + unit * 2
    page.stack(x1, y1, x2, y2)

    image, boxes = paper_and_photo(ink, page.boxes, rng, clean=rng.random() < 0.2)
    W, H = image.size
    clipped = []
    for name, a, b, c, d in boxes:
        a, b, c, d = max(0, a), max(0, b), min(W, c), min(H, d)
        if c - a >= 4 and d - b >= 4:
            clipped.append((name, a, b, c, d))
    assert all(box[0] in CLASSES for box in clipped)
    return image, clipped
