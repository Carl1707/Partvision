"""Per-frame class-aware matching. Only scored when both inputs exist."""

from collections import Counter

import numpy as np


def iou(a, b):
    x, y, w, h = a
    u, v, m, n = b
    area = max(0, min(x + w, u + m) - max(x, u)) * max(0, min(y + h, v + n) - max(y, v))
    return area / max(1, w * h + m * n - area)


def score(truth, pred, ignored=()):
    pairs = sorted(
        [
            (iou(a.xywh, b.xywh), i, j)
            for i, a in enumerate(truth)
            for j, b in enumerate(pred)
            if a.kind == b.kind
        ],
        reverse=True,
    )
    us = set()
    vs = set()
    for val, i, j in pairs:
        if val < 0.5:
            break
        if i not in us and j not in vs:
            us.add(i)
            vs.add(j)
    # Match valid instances first, then exempt at most one detection per ignored part.
    exempt = set()
    for obj in ignored:
        best = max(
            (
                (iou(obj.xywh, b.xywh), j)
                for j, b in enumerate(pred)
                if b.kind == obj.kind and j not in vs and j not in exempt
            ),
            default=(0, None),
        )
        if best[0] >= 0.5:
            exempt.add(best[1])
    pred = [b for j, b in enumerate(pred) if j not in exempt]
    t, p = Counter(a.kind for a in truth), Counter(a.kind for a in pred)
    return (
        len(us),
        len(pred) - len(us),
        len(truth) - len(us),
        sum(abs(t[k] - p[k]) for k in range(3)) / 3,
    )


def summary(rows):
    if not rows:
        return ["—"] * 4
    tp, fp, fn, err = np.sum(rows, axis=0)

    def fmt(a, b):
        return f"{a / b:.1%}" if b else "—"

    return (
        fmt(tp, tp + fp),
        fmt(tp, tp + fn),
        fmt(2 * tp, 2 * tp + fp + fn),
        f"{err / len(rows):.2f}",
    )
