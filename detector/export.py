"""Export a checkpoint for the browser and measure that exact file on the test pages.

python -m detector.export runs/detector/model.pth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from . import CLASSES, SIZE, STRIDE
from .evaluate import REAL_CLASSES, best_threshold, real_pages, synthetic_pages
from .metrics import summarize
from .model import Detector, peaks

TARGET = Path("web/detector")
REPORT = Path("detector/report.json")


class ForBrowser(nn.Module):
    """Heatmap peaks are found inside the graph, so JavaScript only reads off the winners."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        heat, size, offset = self.model(x)
        return peaks(heat), size, offset


def compress_weights(source: Path, target: Path) -> None:
    """Store convolution weights as per-channel int8; arithmetic stays in float."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    decoders = []
    for init in [i for i in graph.initializer if len(i.dims) >= 2]:
        array = numpy_helper.to_array(init)
        axes = tuple(range(1, array.ndim))
        scale = np.maximum(np.abs(array).max(axis=axes), 1e-12) / 127
        quantized = np.round(array / scale.reshape((-1,) + (1,) * len(axes))).astype(np.int8)
        name = init.name
        graph.initializer.remove(init)
        graph.initializer.extend(
            [
                numpy_helper.from_array(quantized, f"{name}_q"),
                numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale"),
                numpy_helper.from_array(np.zeros(len(scale), np.int8), f"{name}_zero"),
            ]
        )
        decoders.append(
            helper.make_node(
                "DequantizeLinear",
                [f"{name}_q", f"{name}_scale", f"{name}_zero"],
                [name],
                axis=0,
            )
        )
    nodes = decoders + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def onnx_forward(path: Path):
    """The same outputs `Detector` gives, as logits, so both go through one decoder."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def forward(x):
        scores, size, offset = session.run(None, {"image": x.numpy()})
        logits = torch.logit(torch.from_numpy(scores).clamp(1e-6, 1 - 1e-6))
        return logits, torch.from_numpy(size), torch.from_numpy(offset)

    return forward


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    args = ap.parse_args()
    model = Detector(pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    TARGET.mkdir(parents=True, exist_ok=True)
    full = args.checkpoint.with_suffix(".onnx")
    small = TARGET / "sketch.onnx"
    torch.onnx.export(
        ForBrowser(model).eval(),
        torch.zeros(1, 3, SIZE, SIZE),
        str(full),
        input_names=["image"],
        output_names=["scores", "size", "offset"],
        opset_version=17,
        dynamo=False,
    )
    compress_weights(full, small)

    forward = onnx_forward(small)
    threshold = best_threshold(real_pages(forward, "dev"), REAL_CLASSES)  # test is not used
    report = {
        "model_mb": round(small.stat().st_size / 1e6, 1),
        "threshold": threshold,
        "real_test": summarize(real_pages(forward, "test"), REAL_CLASSES, threshold),
        "synthetic": summarize(synthetic_pages(forward, 500), CLASSES, threshold),
        "history": json.loads((args.checkpoint.parent / "history.json").read_text()),
    }
    REPORT.write_text(json.dumps(report, indent=1))
    (TARGET / "meta.json").write_text(
        json.dumps({"classes": CLASSES, "size": SIZE, "stride": STRIDE, "threshold": threshold})
    )
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
