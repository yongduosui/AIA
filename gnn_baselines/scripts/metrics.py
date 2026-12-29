"""Per-run metrics for labels and prediction arrays."""

from decimal import Decimal as D, ROUND_HALF_UP
import numpy as np
from project import require


def round2(v):
    return D(str(v)).quantize(D("0.01"), rounding=ROUND_HALF_UP)


def score(task, labels, z):
    require(task in ("MB", "MS", "BC", "BS"), "Unknown task")
    require(
        labels.ndim == 1 and z.ndim in (1, 2) and len(z) == len(labels) and np.isfinite(z).all(),
        task + " shape",
    )
    if task in ("MB", "MS"):
        require(
            z.shape == (3000, 3) and np.isin(labels, [0, 1, 2]).all(), task + " classification"
        )
        return D(int((z.argmax(axis=1) == labels).sum())) * 100 / len(labels)
    require(z.size == len(labels), task + " expects one score per molecule")
    p = z.reshape(-1)[labels == 1][:, None]
    n = z.reshape(-1)[labels == 0]
    require(len(p) + len(n) == len(labels) and min(len(p), len(n)) > 0, task + " binary labels")
    return D(int((p > n).sum()) * 2 + int((p == n).sum())) * 50 / (len(p) * len(n))


def validation_record(h):
    if "validation" in h:
        v = h["validation"]
        return v["score"] if isinstance(v, dict) else v
    if "valid_cau" in h:
        return h["valid_cau"]
    return h["hits"] / 30
