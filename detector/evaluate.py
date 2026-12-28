"""Measure a checkpoint (or the exported browser model) on real and synthetic sketches.

python -m detector.evaluate runs/detector/model.pth --split dev
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image

from . import CLASSES
from .data import letterbox, load_real, to_tensor
from .metrics import summarize
from .model import Detector, decode
from .synth import render

REAL = Path("data/sketch2aia")
REAL_CLASSES = ["button", "input", "image", "text"]  # Sketch2aia has no container class
SYNTH_START = 9_000_000  # seeds no training epoch uses


def run(forward: Callable, image: Image.Image) -> list[tuple]:
    """Detections for one image, in that image's pixels."""
    canvas, factor, left, top = letterbox(image)
    outputs = forward(to_tensor(canvas)[None])
    return [
        (
            CLASSES[c],
            score,
            (a - left) / factor,
            (b - top) / factor,
            (x - left) / factor,
            (y - top) / factor,
        )
        for c, score, a, b, x, y in decode(*outputs)[0]
    ]


def real_pages(forward: Callable, split: str) -> list[dict]:
    pages = load_real(REAL, split)
    return [p | {"found": run(forward, Image.open(p["path"]).convert("RGB"))} for p in pages]


def synthetic_pages(forward: Callable, count: int) -> list[dict]:
    pages = []
    for i in range(count):
        image, boxes = render(SYNTH_START + i)
        pages.append({"boxes": boxes, "found": run(forward, image)})
    return pages


def best_threshold(pages: list[dict], classes: list[str]) -> float:
    options = [t / 100 for t in range(15, 70, 5)]
    return max(options, key=lambda t: summarize(pages, classes, t)["f1"])


def torch_forward(model: torch.nn.Module, device: str) -> Callable:
    @torch.no_grad()
    def forward(x):
        return tuple(o.cpu() for o in model(x.to(device)))

    return forward


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--threshold", type=float, default=0.3)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Detector(pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    forward = torch_forward(model.to(device).eval(), device)
    report = summarize(real_pages(forward, args.split), REAL_CLASSES, args.threshold)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
