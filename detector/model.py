"""CenterNet-style detector: MobileNetV3 features, a small top-down neck and three heads.

Each output cell (every 4 pixels) says whether an element of each class is centred there, how
big it is and where exactly the centre falls. There is no anchor box and no NMS network op,
which keeps the browser side short.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from . import CLASSES, STRIDE

TAPS = {3: 24, 6: 40, 12: 112, 16: 960}  # feature index -> channels, strides 4, 8, 16, 32
WIDTH = 64


def block(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_in, 3, padding=1, groups=channels_in, bias=False),
        nn.Conv2d(channels_in, channels_out, 1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    )


def head(outputs: int, bias: float = 0.0) -> nn.Conv2d:
    layer = nn.Conv2d(WIDTH, outputs, 1)
    nn.init.constant_(layer.bias, bias)
    return layer


class Detector(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        self.features = mobilenet_v3_large(weights=weights).features
        self.lateral = nn.ModuleList([nn.Conv2d(c, WIDTH, 1) for c in TAPS.values()])
        self.smooth = nn.ModuleList([block(WIDTH, WIDTH) for _ in range(len(TAPS) - 1)])
        # One shared trunk: at stride 4 every extra layer is expensive to train and to run.
        self.trunk = nn.Sequential(block(WIDTH, WIDTH), block(WIDTH, WIDTH))
        self.heat = head(len(CLASSES), bias=-4.6)  # start out predicting "nothing here"
        self.size = head(2, bias=2.5)  # log(width / stride), log(height / stride)
        self.offset = head(2, bias=0.5)

    def forward(self, x):
        taps = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in TAPS:
                taps.append(x)
        x = self.lateral[-1](taps[-1])
        for i in range(len(taps) - 2, -1, -1):
            up = F.interpolate(x, size=taps[i].shape[-2:], mode="nearest")
            x = self.smooth[i](up + self.lateral[i](taps[i]))
        x = self.trunk(x)
        return self.heat(x), self.size(x), self.offset(x)


def peaks(heat_logits: torch.Tensor) -> torch.Tensor:
    """Scores, with everything that is not a local maximum zeroed."""
    heat = heat_logits.sigmoid()
    return heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat)


def decode(heat, size, offset, threshold: float = 0.05, top: int = 200) -> list[list[tuple]]:
    """Per image, (class index, score, x1, y1, x2, y2) in input pixels, best first."""
    scores = peaks(heat)
    batch, _, height, width = scores.shape
    values, index = scores.flatten(1).topk(top)
    results = []
    for b in range(batch):
        found = []
        for value, i in zip(values[b].tolist(), index[b].tolist(), strict=True):
            if value < threshold:
                break
            c, rest = divmod(i, height * width)
            y, x = divmod(rest, width)
            cx = (x + offset[b, 0, y, x].item()) * STRIDE
            cy = (y + offset[b, 1, y, x].item()) * STRIDE
            w = size[b, 0, y, x].exp().item() * STRIDE
            h = size[b, 1, y, x].exp().item() * STRIDE
            found.append((c, value, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        results.append(suppress(found))
    return results


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def suppress(found: list[tuple], overlap: float = 0.6) -> list[tuple]:
    """Drop a weaker detection that covers the same area, whatever class it claims."""
    kept: list[tuple] = []
    for d in sorted(found, key=lambda d: -d[1]):
        if all(iou(d[2:], k[2:]) < overlap for k in kept):
            kept.append(d)
    return kept
