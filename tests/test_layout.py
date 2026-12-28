"""The page built from detections, run with node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

LAYOUT = (Path(__file__).resolve().parents[1] / "web" / "detector" / "layout.js").as_uri()
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


def node(script: str, boxes: list[dict]):
    source = f'import * as layout from "{LAYOUT}";const b = JSON.parse(process.argv[1]);{script}'
    out = subprocess.run(
        ["node", "--input-type=module", "-e", source, json.dumps(boxes)],
        capture_output=True,
        check=True,
        text=True,
    )
    return out.stdout


def box(name, x1, y1, x2, y2):
    return {"name": name, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def test_side_by_side_becomes_a_row_and_stacked_a_column():
    boxes = [
        box("button", 0, 0, 100, 40),
        box("button", 200, 5, 300, 45),
        box("input", 0, 90, 300, 130),
    ]
    tree = json.loads(node("console.log(JSON.stringify(layout.arrange(b)))", boxes))
    assert tree["direction"] == "column"
    first, second = tree["items"]
    assert first["direction"] == "row" and len(first["items"]) == 2
    assert second["name"] == "input"


def test_elements_inside_a_card_are_nested_in_it():
    boxes = [
        box("box", 0, 0, 400, 300),
        box("button", 20, 20, 120, 60),
        box("text", 500, 0, 600, 20),
    ]
    top = json.loads(node("console.log(JSON.stringify(layout.nest(b)))", boxes))
    assert [n["name"] for n in top] == ["box", "text"]
    assert [n["name"] for n in top[0]["children"]] == ["button"]


def test_each_class_becomes_a_real_element():
    boxes = [
        box("image", 0, 0, 300, 200),
        box("input", 0, 220, 300, 260),
        box("button", 0, 280, 100, 320),
    ]
    html = node("console.log(layout.toHtml(b, 400, 800))", boxes)
    for tag in ("<img ", "<input ", "<button "):
        assert tag in html
    assert "<script" not in html
