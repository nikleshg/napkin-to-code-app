"""The benchmark's scoring logic, checked without a browser."""

from eval.score import checks, layout_pairs
from eval.specs import SPECS

ELEMENTS = [("title", "Hi", (100, 50, 200, 60)), ("button", "Go", (100, 300, 200, 80))]


def probe(title_y, button_y, clickable=True):
    return {
        "found": [
            {"x": 200, "y": title_y, "clickable": False},
            {"x": 200, "y": button_y, "clickable": clickable},
        ],
        "fields": 0,
        "images": 0,
    }


def test_faithful_page_passes_everything():
    assert all(all(v) for v in checks(ELEMENTS, probe(80, 340)).values())


def test_swapped_order_and_dead_button_fail():
    result = checks(ELEMENTS, probe(340, 80, clickable=False))
    assert result["layout"] == [False]
    assert result["controls"] == [False]


def test_every_benchmark_sketch_has_unique_labels_and_layout_checks():
    for name, elements in SPECS.items():
        labels = [label.lower() for _, label, _ in elements if label]
        assert len(labels) == len(set(labels)), name
        assert list(layout_pairs(elements)), name
