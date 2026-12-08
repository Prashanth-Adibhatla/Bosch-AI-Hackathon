"""Early warnings against a limit the USER sets, e.g. "my CPU crashes above 80%".

At every moment only earlier values are used. A warning is raised when, twice in a row,
- the recent trend is clearly towards the limit and would reach it within `horizon` minutes, or
- the value is within 10% of the limit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TREND_POINTS, MIN_POINTS, MAX_POINTS = 20, 8, 2000
NEAR = 0.10


def trend(t: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Theil-Sen slope per minute, and the share of point pairs that move up minus down (-1 to 1)."""
    i, j = np.triu_indices(len(t), 1)
    dt, dv = t[j] - t[i], v[j] - v[i]
    ok = dt > 0
    if not ok.any():
        return 0.0, 0.0
    return float(np.median(dv[ok] / dt[ok])), float(np.sign(dv[ok]).mean())


def check(series: pd.Series, limit: float, above: bool = True, horizon: float = 30) -> dict:
    """`series`: values indexed by time. Times in the result are timestamps or None."""
    s = series.sort_index()
    s = s.groupby(level=0).max() if above else s.groupby(level=0).min()
    if len(s) > MAX_POINTS:
        step = (s.index[-1] - s.index[0]) / MAX_POINTS
        s = (s.resample(step).max() if above else s.resample(step).min()).dropna()
    t = (s.index - s.index[0]).total_seconds().to_numpy() / 60
    sign = 1 if above else -1
    v, lim = sign * s.to_numpy(float), sign * limit                # from here on "above" is always bad
    over = v > lim
    margin = NEAR * abs(limit)
    hint, eta = np.zeros(len(v), int), np.full(len(v), np.nan)     # 1 = trend, 2 = near the limit
    for k in range(len(v)):
        a = max(0, k + 1 - TREND_POINTS)
        if over[k]:
            continue
        if k + 1 - a >= MIN_POINTS:
            slope, agree = trend(t[a:k + 1], v[a:k + 1])
            left = (lim - np.median(v[max(0, k - 2):k + 1])) / slope if slope > 0 else np.inf
            n = k + 1 - a
            chance = np.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))       # spread of `agree` when there is no trend (Kendall)
            if agree >= 3 * chance and left <= horizon:
                hint[k], eta[k] = 1, max(left, 0)
        if not hint[k] and v[k] >= lim - margin:
            hint[k] = 2
    warn = (hint > 0) & np.r_[False, hint[:-1] > 0]
    breach = int(np.argmax(over)) if over.any() else None
    first = None
    if breach is not None:
        # The warning that belongs to this breach: the unbroken run of warnings (one gap allowed) just before it.
        k = breach - 1
        while k >= 0 and (warn[k] or (k > 0 and warn[k - 1])):
            first = k if warn[k] else first
            k -= 1
    elif warn.any():
        first = int(np.argmax(warn))
    now = len(v) - 1
    forecast = float(eta[now]) if warn[now] and hint[now] == 1 else None
    state = "limit crossed" if breach is not None else "early warning" if len(v) and warn[now] else "warning passed" if first is not None else "ok"
    return {
        "state": state, "points": len(v), "highest" if above else "lowest": float(s.max() if above else s.min()),
        "latest": float(s.iloc[-1]), "first_crossed_at": s.index[breach] if breach is not None else None,
        "values_beyond_limit": int(over.sum()), "first_warning_at": s.index[first] if first is not None else None,
        "warning_reason": None if first is None else "trend towards the limit" if hint[first] == 1 else "within 10% of the limit",
        "value_at_warning": float(s.iloc[first]) if first is not None else None,
        "minutes_of_warning": round(t[breach] - t[first], 1) if breach is not None and first is not None else None,
        "minutes_until_limit": round(forecast, 1) if forecast is not None else None,
        "other_warnings": int(((np.diff(np.r_[0, warn.astype(int)]) == 1).sum()) - (first is not None)),
    }
