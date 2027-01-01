"""Offline metrics shared by the benchmark runs."""

import numpy as np
from sklearn.metrics import average_precision_score


def metrics(y, z):
    """Return best pointwise F1, best adjusted F1 and average precision."""
    label = np.array(y)
    y = label == 1
    z = np.array(z)

    # MSHTrans holger_metrics compares with 0/1 explicitly. Other labels do not enter TP/FP/FN.
    # Its point adjustment builds contiguous events using label>0.1 before counting.
    active = label > 0.1
    if z.ndim != 1 or z.shape != y.shape or not len(z) or not np.isfinite(z).all():
        raise ValueError(
            "Expected equal-length, nonempty label and finite score vectors."
        )
    cuts = np.percentile(z, 100 * (1 - np.linspace(1e-4, 1, 100)))
    neg = np.sort(z[label == 0])
    pos = np.sort(z[y])
    n = len(pos)
    fp = len(neg) - np.searchsorted(neg, cuts)
    tp = n - np.searchsorted(pos, cuts)
    v = np.diff(np.r_[0, active.astype(int), 0])
    starts = np.where(v == 1)[0]
    ends = np.where(v == -1)[0]
    adj = sum(
        ((z[a:b].max() >= cuts) * y[a:b].sum() for a, b in zip(starts, ends)),
        np.zeros(len(cuts)),
    )
    # Preserve the reference evaluator’s special handling of an event at index 0.
    if y[0]:
        adj -= (z[0] < cuts) & (z[: ends[0]].max() >= cuts)

    def f(t):
        return (2 * t / np.maximum(1, n + t + fp)).max()

    return [
        float(f(tp)),
        float(f(adj)),
        float(average_precision_score(y[label <= 1], z[label <= 1])) if n else 0.0,
    ]
