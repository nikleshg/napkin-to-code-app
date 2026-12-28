"""Render generated pages in headless Chromium and check them against the sketch specs.

python -m eval.score            # reads eval/outputs/<variant>/<sketch>.html; no API calls
python -m eval.score hard       # the harder, photographed set in eval/outputs-hard

Two sorts of check. "text", "controls" and "layout" find elements by their words. "structure"
ignores words, so a tool that cannot read handwriting can still be compared: "kinds" asks for the
right number of each kind of element, and the position score also asks for each to sit in about
the same place. Positions are strict: a faithful page that re-spaces things loses some.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from .hard_specs import SPECS as HARD_SPECS
from .specs import SPECS

HERE = Path(__file__).parent
SUITES = {
    "easy": (SPECS, "outputs", "results.json"),
    "hard": (HARD_SPECS, "outputs-hard", "results-hard.json"),
}
KINDS = {
    "title": "text",
    "text": "text",
    "button": "button",
    "input": "input",
    "image": "image",
    "check": "check",
}  # "card" is a container and is not matched
NEAR = 0.2  # furthest a match may be, as a share of the content's width and height
VIEWPORT = {"width": 1200, "height": 900}

PROBE = (HERE / "probe.js").read_text()


def layout_pairs(elements):
    """Pairs whose order is unambiguous in the sketch: clearly stacked, or side by side."""
    labelled = [(i, b) for i, (kind, label, b) in enumerate(elements) if label and kind != "card"]
    for (i, a), (j, b) in combinations(labelled, 2):
        dx = (b[0] + b[2] / 2) - (a[0] + a[2] / 2)
        dy = (b[1] + b[3] / 2) - (a[1] + a[3] / 2)
        x_overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        if abs(dy) >= 90 and x_overlap > 0:
            yield i, j, "y", dy
        elif abs(dy) <= 20 and abs(dx) >= 150:
            yield i, j, "x", dx


def checks(elements, probe) -> dict[str, list[bool]]:
    labelled = [(i, kind) for i, (kind, label, _) in enumerate(elements) if label]
    order = {i: n for n, (i, _) in enumerate(labelled)}
    found = {i: probe["found"][order[i]] for i, _ in labelled}
    n_inputs = sum(kind == "input" for kind, _, _ in elements)
    n_images = sum(kind == "image" for kind, _, _ in elements)
    n_checks = sum(kind == "check" for kind, _, _ in elements)
    controls = [bool(found[i] and found[i]["clickable"]) for i, k in labelled if k == "button"]
    controls += [k < probe["fields"] for k in range(n_inputs)]
    controls += [k < probe["images"] for k in range(n_images)]
    controls += [k < probe.get("checks", 0) for k in range(n_checks)]
    layout = []
    for i, j, axis, delta in layout_pairs(elements):
        a, b = found[i], found[j]
        layout.append(bool(a and b and (b[axis] - a[axis]) * delta > 0))
    return {
        "text": [found[i] is not None for i, _ in labelled],
        "controls": controls,
        "layout": layout,
    }


def _unit(points: list[tuple]) -> list[tuple]:
    """Rescale positions so that the content spans 0 to 1 both ways."""
    if not points:
        return []
    xs, ys = [p[1] for p in points], [p[2] for p in points]
    w, h = max(max(xs) - min(xs), 1), max(max(ys) - min(ys), 1)
    return [(kind, (x - min(xs)) / w, (y - min(ys)) / h) for kind, x, y in points]


def structure(elements, probe) -> dict:
    """How many sketch elements have a same-kind element in about the same place, and back."""
    wanted = _unit(
        [(KINDS[k], x + w / 2, y + h / 2) for k, _, (x, y, w, h) in elements if k in KINDS]
    )
    got = _unit([(e["kind"], e["x"], e["y"]) for e in probe["all"]])
    pairs = sorted(
        (((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5, i, j)
        for i, a in enumerate(wanted)
        for j, b in enumerate(got)
        if a[0] == b[0]
    )
    used_i, used_j = set(), set()
    for distance, i, j in pairs:
        if distance <= NEAR and i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    # The same question without positions: are there as many of each kind as the sketch has?
    kinds = Counter(k for k, _, _ in wanted) & Counter(k for k, _, _ in got)
    return {
        "matched": len(used_i),
        "kinds": sum(kinds.values()),
        "expected": len(wanted),
        "on_page": len(got),
    }


def f1(matched: int, expected: int, on_page: int) -> float:
    return 2 * matched / max(expected + on_page, 1)


def rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 1.0


def score_page(page, html: str, elements) -> dict:
    page.set_content(html, wait_until="networkidle")
    page.wait_for_timeout(400)  # let the Tailwind CDN finish styling
    wanted = [[k, label] for k, label, _ in elements if label and k != "card"]
    probe = page.evaluate(PROBE, wanted)
    result = checks(elements, probe)
    every = [v for values in result.values() for v in values]
    return {
        "score": rate(every),
        "passed": sum(every),
        "total": len(every),
        "structure": structure(elements, probe),
    } | {name: {"passed": sum(v), "total": len(v)} for name, v in result.items()}


def main() -> None:
    from playwright.sync_api import sync_playwright

    specs, outputs, target = SUITES[sys.argv[1] if len(sys.argv) > 1 else "easy"]
    report = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT)
        for folder in sorted((HERE / outputs).iterdir()):
            if not folder.is_dir():
                continue
            pages = {
                f.stem: score_page(page, f.read_text(), specs[f.stem])
                for f in sorted(folder.glob("*.html"))
                if f.stem in specs
            }
            if not pages:
                continue
            totals = {}
            for part in ("text", "controls", "layout"):
                passed = sum(r[part]["passed"] for r in pages.values())
                total = sum(r[part]["total"] for r in pages.values())
                totals[part] = {"passed": passed, "total": total}
            passed = sum(r["passed"] for r in pages.values())
            total = sum(r["total"] for r in pages.values())
            matched, kinds, expected, on_page = (
                sum(r["structure"][k] for r in pages.values())
                for k in ("matched", "kinds", "expected", "on_page")
            )
            report[folder.name] = {
                "structure": {
                    "matched": matched,
                    "expected": expected,
                    "on_page": on_page,
                    "f1": f1(matched, expected, on_page),
                    "kinds": kinds,
                    "kinds_f1": f1(kinds, expected, on_page),
                },
                "sketches": len(pages),
                "checks_passed": passed,
                "checks_total": total,
                "accuracy": passed / total,
                "perfect_pages": sum(r["passed"] == r["total"] for r in pages.values()),
                **totals,
                "pages": pages,
            }
        browser.close()
    (HERE / target).write_text(json.dumps(report, indent=2))
    for name, r in report.items():
        parts = ", ".join(
            f"{k} {r[k]['passed']}/{r[k]['total']}" for k in ("text", "controls", "layout")
        )
        print(
            f"{name}: {r['checks_passed']}/{r['checks_total']} ({r['accuracy']:.1%}), "
            f"{r['perfect_pages']}/{r['sketches']} perfect; {parts}; "
            f"kinds F1 {r['structure']['kinds_f1']:.3f}; "
            f"structure F1 {r['structure']['f1']:.3f} "
            f"({r['structure']['matched']} of {r['structure']['expected']}, "
            f"{r['structure']['on_page']} on page)"
        )


if __name__ == "__main__":
    main()
