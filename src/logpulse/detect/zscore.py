"""Rolling z-score of log-scaled counts against each group's own recent past."""
from __future__ import annotations

import numpy as np


def rolling_z(counts: np.ndarray, history: int, min_history: int, std_floor: float = 0.5) -> np.ndarray:
    """z of each window against the previous `history` windows (current one excluded).

    Counts are log1p-scaled because log bursts span several orders of magnitude.
    The floor stops a single line on a silent node from looking like an explosion.
    """
    x = np.log1p(counts.astype(float))
    zero = np.zeros((1, x.shape[1]))
    c1 = np.vstack([zero, np.cumsum(x, axis=0)])
    c2 = np.vstack([zero, np.cumsum(x * x, axis=0)])
    hi = np.arange(len(x))
    lo = np.maximum(0, hi - history)
    n = np.maximum(hi - lo, 1)[:, None]
    mean = (c1[hi] - c1[lo]) / n
    var = np.maximum((c2[hi] - c2[lo]) / n - mean**2, 0)
    z = (x - mean) / np.maximum(np.sqrt(var), std_floor)
    z[hi < min_history] = 0
    return z
