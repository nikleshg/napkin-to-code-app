"""Average precision at IoU 0.5, and precision and recall at one threshold."""

from __future__ import annotations

from .model import iou


def match(pages: list[dict], name: str, overlap: float = 0.5):
    """All detections of one class, best first, as (score, is_correct); and the truth count.

    A detection sitting on a control the detector has no class for is left out, not punished.
    """
    scored, total = [], 0
    for page in pages:
        truth = [box[1:] for box in page["boxes"] if box[0] == name]
        total += len(truth)
        used: set[int] = set()
        for found in sorted(page["found"], key=lambda f: -f[1]):
            if found[0] != name:
                continue
            best = max(
                (i for i in range(len(truth)) if i not in used),
                key=lambda i: iou(found[2:], truth[i]),
                default=None,
            )
            if best is not None and iou(found[2:], truth[best]) >= overlap:
                used.add(best)
                scored.append((found[1], True))
            elif not any(iou(found[2:], box) >= overlap for box in page.get("ignore", [])):
                scored.append((found[1], False))
    return sorted(scored, key=lambda s: -s[0]), total


def average_precision(scored: list[tuple[float, bool]], total: int) -> float:
    if not total:
        return 0.0
    hits, curve = 0, []  # (recall, precision) after each detection
    for n, (_, correct) in enumerate(scored, 1):
        hits += correct
        curve.append((hits / total, hits / n))
    # All-point interpolation: each recall step counts the best precision at or beyond it.
    area, best, previous = 0.0, 0.0, 1.0
    for recall, precision in reversed(curve):
        area += best * (previous - recall)
        best, previous = max(best, precision), recall
    return area + best * previous


def summarize(pages: list[dict], classes: list[str], threshold: float) -> dict:
    per_class, correct, found, total = {}, 0, 0, 0
    for name in classes:
        scored, n = match(pages, name)
        kept = [ok for score, ok in scored if score >= threshold]
        per_class[name] = {
            "n": n,
            "ap50": average_precision(scored, n),
            "precision": sum(kept) / len(kept) if kept else 0.0,
            "recall": sum(kept) / n if n else 0.0,
        }
        correct, found, total = correct + sum(kept), found + len(kept), total + n
    precision, recall = correct / max(found, 1), correct / max(total, 1)
    return {
        "pages": len(pages),
        "elements": total,
        "threshold": threshold,
        "map50": sum(c["ap50"] for c in per_class.values()) / len(classes),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "per_class": per_class,
    }
