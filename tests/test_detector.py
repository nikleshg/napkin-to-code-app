"""Detector maths that needs no fonts or weights."""

import pytest

torch = pytest.importorskip("torch")

from detector import CLASSES, SIZE, STRIDE  # noqa: E402
from detector.data import targets  # noqa: E402
from detector.metrics import average_precision, summarize  # noqa: E402
from detector.model import decode  # noqa: E402


def test_targets_decode_back_to_the_same_boxes():
    boxes = [("button", 100, 80, 260, 130), ("text", 300.5, 401, 420, 421)]
    heat, size, offset, _ = targets(boxes)
    logits = torch.logit(heat.clamp(1e-6, 1 - 1e-6))
    found = decode(logits[None], size[None], offset[None], threshold=0.9)[0]
    assert heat.shape[-1] == SIZE // STRIDE
    got = {CLASSES[c]: box for c, _, *box in found}
    for name, *box in boxes:
        assert got[name] == pytest.approx(box, abs=0.01)


def test_average_precision_of_a_perfect_and_a_half_right_ranking():
    assert average_precision([(0.9, True), (0.8, True)], 2) == pytest.approx(1.0)
    assert average_precision([(0.9, True), (0.8, False)], 2) == pytest.approx(0.5)
    assert average_precision([], 2) == 0.0


def test_detections_on_unscored_controls_are_not_punished():
    page = {"boxes": [["image", 0, 0, 10, 10]], "ignore": [[20, 20, 30, 30]]}
    page["found"] = [("image", 0.9, 0, 0, 10, 10), ("image", 0.8, 20, 20, 30, 30)]
    assert summarize([page], ["image"], 0.5)["precision"] == 1.0
