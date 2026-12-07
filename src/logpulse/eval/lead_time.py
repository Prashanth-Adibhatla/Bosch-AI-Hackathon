"""Scores warnings against failure episodes, with a chance baseline.

early warning: a signal whose window CLOSED before the episode's first alert, at most
               `horizon` minutes earlier, and OPENED after the previous episode ended,
               so the window itself contains no alert line
detected:      a signal in a window overlapping the episode
true incident: overlaps an episode, or one starts within `horizon` after it
chance:        the same signals shifted by random offsets, so alarm count and burstiness
               stay equal but any link to failures is destroyed. For early warnings only
               signals from alert-free windows are shifted, and only among such windows:
               alarms raised during failures cannot be early, so they must not help chance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from logpulse.detect.noise_filter import incidents


def score(flags: np.ndarray, win, episodes: pd.DataFrame, lo: int, hi: int, horizon_min: int = 60,
          gap_min: int = 30, chance_runs: int = 1000, seed: int = 0) -> dict:
    """Score window flags (1-D) on windows [lo, hi)."""
    m = win.minutes
    f = np.asarray(flags[lo:hi], bool)
    t0 = win.start_of(lo)
    ep = episodes[(episodes.start >= t0 + pd.Timedelta(minutes=horizon_min)) & (episodes.end < win.start_of(hi))]
    mins = lambda s: ((s - t0).dt.total_seconds() / 60).to_numpy()
    start, end = mins(ep.start), mins(ep.end)
    prev = np.nan_to_num(mins(ep.prev_end), nan=-np.inf)
    major = ep.major.to_numpy()

    def run(f):
        closes = (np.flatnonzero(f) + 1) * m              # signal times
        first = np.searchsorted(closes, np.maximum(start - horizon_min, prev + m), side="right")
        lead = np.full(len(start), np.nan)
        ok = first < len(closes)
        ok[ok] &= closes[first[ok]] <= start[ok]
        lead[ok] = start[ok] - closes[first[ok]]
        c = np.r_[0, np.cumsum(f)]
        a, b = (start // m).astype(int), (end // m).astype(int) + 1
        seen = c[np.minimum(b, len(f))] > c[a]
        inc = incidents(f, gap_min // m)
        hit = [bool(np.any((start <= (j + 1) * m + horizon_min) & (end >= i * m))) for i, j in inc]
        return lead, seen, inc, np.array(hit, bool)

    lead, seen, inc, hit = run(f)
    rng = np.random.default_rng(seed)
    day = 24 * 60 // m
    busy = np.zeros(len(f), bool)
    for s, e in zip(mins(episodes.start), mins(episodes.end)):  # all episodes, also those at the edges
        if e >= 0 and s < len(f) * m:
            busy[max(int(s // m), 0):int(e // m) + 1] = True
    quiet = np.flatnonzero(~busy)
    chance = []
    for _ in range(chance_runs):
        shifted = np.zeros_like(f)
        shifted[quiet] = np.roll(f[quiet], rng.integers(day, len(quiet) - day))
        l = run(shifted)[0]
        h = run(np.roll(f, rng.integers(day, len(f) - day)))[3]
        chance.append((np.mean(~np.isnan(l)), np.mean(~np.isnan(l[major])) if major.any() else 0, h.mean() if len(h) else 0))
    ch = np.array(chance) if chance else np.zeros((1, 3))
    warned = ~np.isnan(lead)
    share = lambda x: x.mean() if len(x) else 0.0
    early = warned.mean()
    days = len(f) / day
    precision = hit.mean() if len(hit) else 0.0
    recall = (seen | warned).mean()
    r = lambda v: round(float(v), 3)
    return {
        "episodes": len(ep), "major_episodes": int(major.sum()), "incidents": len(inc),
        "precision": r(precision), "precision_chance": r(ch[:, 2].mean()),
        "recall": r(recall), "recall_major": r(share((seen | warned)[major])),
        "f1": r(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "early": r(early), "early_chance": r(ch[:, 0].mean()), "early_p": r((1 + (ch[:, 0] >= early).sum()) / (1 + len(ch))),
        "early_major": r(share(warned[major])), "early_major_chance": r(ch[:, 1].mean()),
        "lead_median_min": r(np.nanmedian(lead)) if warned.any() else None,
        "lead_min": r(np.nanmin(lead)) if warned.any() else None, "lead_max": r(np.nanmax(lead)) if warned.any() else None,
        "false_alarms_per_day": r((~hit).sum() / days),
    }
