"""Render generated pages in headless Chromium and check them against the sketch specs.

python -m eval.score            # reads eval/outputs/<variant>/<sketch>.html; no API calls
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

from .specs import SPECS

HERE = Path(__file__).parent
VIEWPORT = {"width": 1200, "height": 900}

PROBE = (HERE / "probe.js").read_text()


def layout_pairs(elements):
    """Pairs whose order is unambiguous in the sketch: clearly stacked, or side by side."""
    labelled = [(i, b) for i, (_, label, b) in enumerate(elements) if label]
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
    controls = [bool(found[i] and found[i]["clickable"]) for i, k in labelled if k == "button"]
    controls += [k < probe["fields"] for k in range(n_inputs)]
    controls += [k < probe["images"] for k in range(n_images)]
    layout = []
    for i, j, axis, delta in layout_pairs(elements):
        a, b = found[i], found[j]
        layout.append(bool(a and b and (b[axis] - a[axis]) * delta > 0))
    return {
        "text": [found[i] is not None for i, _ in labelled],
        "controls": controls,
        "layout": layout,
    }


def rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 1.0


def score_page(page, html: str, elements) -> dict:
    page.set_content(html, wait_until="networkidle")
    page.wait_for_timeout(400)  # let the Tailwind CDN finish styling
    probe = page.evaluate(PROBE, [[k, label] for k, label, _ in elements if label])
    result = checks(elements, probe)
    every = [v for values in result.values() for v in values]
    return {"score": rate(every), "passed": sum(every), "total": len(every)} | {
        name: {"passed": sum(v), "total": len(v)} for name, v in result.items()
    }


def main() -> None:
    from playwright.sync_api import sync_playwright

    report = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT)
        for folder in sorted((HERE / "outputs").iterdir()):
            if not folder.is_dir():
                continue
            pages = {
                f.stem: score_page(page, f.read_text(), SPECS[f.stem])
                for f in sorted(folder.glob("*.html"))
                if f.stem in SPECS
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
            report[folder.name] = {
                "sketches": len(pages),
                "checks_passed": passed,
                "checks_total": total,
                "accuracy": passed / total,
                "perfect_pages": sum(r["passed"] == r["total"] for r in pages.values()),
                **totals,
                "pages": pages,
            }
        browser.close()
    (HERE / "results.json").write_text(json.dumps(report, indent=2))
    for name, r in report.items():
        parts = ", ".join(
            f"{k} {r[k]['passed']}/{r[k]['total']}" for k in ("text", "controls", "layout")
        )
        print(
            f"{name}: {r['checks_passed']}/{r['checks_total']} ({r['accuracy']:.1%}), "
            f"{r['perfect_pages']}/{r['sketches']} perfect; {parts}"
        )


if __name__ == "__main__":
    main()
