"""Letterboxing, training targets and the two datasets."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import CLASSES, SIZE, STRIDE
from .synth import render

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FILL = tuple(round(v * 255) for v in MEAN)


def letterbox(image: Image.Image, scale: float = 1.0, at=(0.0, 0.0)):
    """Fit inside a SIZE square without distortion; returns (canvas, factor, left, top)."""
    factor = SIZE / max(image.size) * scale
    w, h = max(1, round(image.width * factor)), max(1, round(image.height * factor))
    canvas = Image.new("RGB", (SIZE, SIZE), FILL)
    left, top = int((SIZE - w) * at[0]), int((SIZE - h) * at[1])
    canvas.paste(image.resize((w, h), Image.BILINEAR), (left, top))
    return canvas, factor, left, top


def to_tensor(image: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.array(image, np.float32) / 255).permute(2, 0, 1)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def targets(boxes: list[tuple]):
    """Gaussian centre heatmap plus size and offset at each centre cell."""
    cells = SIZE // STRIDE
    heat = np.zeros((len(CLASSES), cells, cells), np.float32)
    size = np.zeros((2, cells, cells), np.float32)
    offset = np.zeros((2, cells, cells), np.float32)
    mask = np.zeros((cells, cells), np.float32)
    for name, x1, y1, x2, y2 in boxes:
        w, h = (x2 - x1) / STRIDE, (y2 - y1) / STRIDE
        cx, cy = (x1 + x2) / 2 / STRIDE, (y1 + y2) / 2 / STRIDE
        ix, iy = min(cells - 1, int(cx)), min(cells - 1, int(cy))
        sx, sy = max(0.7, w / 10), max(0.7, h / 10)
        rx, ry = math.ceil(3 * sx), math.ceil(3 * sy)
        x0, x9 = max(0, ix - rx), min(cells, ix + rx + 1)
        y0, y9 = max(0, iy - ry), min(cells, iy + ry + 1)
        yy, xx = np.mgrid[y0:y9, x0:x9]
        bump = np.exp(-((xx - ix) ** 2 / (2 * sx**2) + (yy - iy) ** 2 / (2 * sy**2)))
        c = CLASSES.index(name)
        heat[c, y0:y9, x0:x9] = np.maximum(heat[c, y0:y9, x0:x9], bump)
        size[:, iy, ix] = math.log(max(w, 0.5)), math.log(max(h, 0.5))
        offset[:, iy, ix] = cx - ix, cy - iy
        mask[iy, ix] = 1
    return tuple(torch.from_numpy(a) for a in (heat, size, offset, mask))


def one_thread(_worker: int) -> None:
    """Loader workers already run side by side; their own thread pools only fight each other."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


class Synthetic(Dataset):
    """Freshly drawn pages; `start` keeps epochs and the validation set from repeating."""

    def __init__(self, length: int, start: int, augment: bool):
        self.length, self.start, self.augment = length, start, augment

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        seed = self.start + i
        try:
            image, boxes = render(seed)
        except ValueError as error:  # one impossible shape must not end a long run
            print(f"seed {seed} could not be drawn: {error}", flush=True)
            image, boxes = render(seed + 50_000_000)
        rng = random.Random(-seed - 1)
        scale = rng.uniform(0.6, 1.0) if self.augment else 1.0
        at = (rng.random(), rng.random()) if self.augment else (0.0, 0.0)
        canvas, f, left, top = letterbox(image, scale, at)
        moved = [
            (n, a * f + left, b * f + top, c * f + left, d * f + top) for n, a, b, c, d in boxes
        ]
        # Small to hand between processes: pixels as bytes, boxes as a list. Heatmaps are
        # built in the training process; shipping them made the loader ten times slower.
        return torch.from_numpy(np.array(canvas)).permute(2, 0, 1), moved


def collate(samples):
    """A batch as NumPy arrays: passing torch tensors between processes is ~18x slower on macOS."""
    images = np.stack([image.numpy() for image, _ in samples])
    goals = [targets(boxes) for _, boxes in samples]
    return (images, *(np.stack([g[i].numpy() for g in goals]) for i in range(4)))


def load_real(root: Path, split: str) -> list[dict]:
    """Prepared Sketch2aia pages: {"file", "boxes", "ignore"} with pixel coordinates."""
    pages = json.loads((root / "annotations.json").read_text())[split]
    return [page | {"path": root / page["file"]} for page in pages]
