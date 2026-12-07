"""Noise vs Real: which raw flags deserve attention, and how they group into incidents."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from logpulse.features.windows import Windows

from .new_template import novelty
from .zscore import rolling_z

DETECTORS = ("error_spike", "volume_spike", "new_template", "rare_template")


@dataclass(frozen=True)
class Config:
    """Defaults were chosen by F1 on BGL days 30-90 (eval/tune.py); later days are the test set."""
    history_days: float = 7
    warmup_days: float = 30       # baselines and template vocabulary only, nothing is reported
    min_history_days: float = 1
    z_th: float = 2.0
    rare_max: int = 10
    persist: int = 2              # flagged windows needed ...
    persist_span: int = 3         # ... within this many consecutive windows
    min_spread: int = 2           # or: this many groups flagged in the same window
    mode: str = "error_or_corroborated"  # or "corroborated", or "strict" (persistence only)
    merge_gap_min: int = 30


def detect(win: Windows, cfg: Config = Config()) -> dict[str, np.ndarray]:
    """Raw flags (window x group) per detector, plus the scores behind them."""
    per_day = 24 * 60 // win.minutes
    hist, warm = round(cfg.history_days * per_day), round(cfg.warmup_days * per_day)
    min_hist = round(cfg.min_history_days * per_day)
    z_err = rolling_z(win.errors, hist, min_hist)
    z_vol = rolling_z(win.volume, hist, min_hist)
    new, rare = novelty(win, cfg.rare_max)
    out = {"error_spike": z_err >= cfg.z_th, "volume_spike": z_vol >= cfg.z_th,
           "new_template": new > 0, "rare_template": rare > 0}
    for flags in out.values():
        flags[:warm] = False
    return out | {"z_err": z_err, "z_vol": z_vol, "new": new, "rare": rare}


def real_flags(win: Windows, det: dict[str, np.ndarray], cfg: Config = Config()) -> np.ndarray:
    """A flag is real if it involves errors, warnings or new templates AND is corroborated:
    it persists, or spreads over several groups, or two kinds of detector agree.
    In "error_or_corroborated" mode an error spike against the group's own baseline is enough."""
    raw = np.logical_or.reduce([det[d] for d in DETECTORS])
    relevant = raw & ((win.errors > 0) | (win.warnings > 0) | det["new_template"])
    c = np.vstack([np.zeros((1, raw.shape[1]), int), np.cumsum(relevant, axis=0)])
    hi = np.arange(1, len(raw) + 1)
    persists = (c[hi] - c[np.maximum(0, hi - cfg.persist_span)]) >= cfg.persist
    if cfg.mode == "strict":
        return relevant & persists
    spreads = (relevant.sum(axis=1) >= cfg.min_spread)[:, None]
    agrees = (det["error_spike"] | det["volume_spike"]) & (det["new_template"] | det["rare_template"])
    keep = persists | spreads | agrees
    if cfg.mode == "error_or_corroborated":
        keep = keep | det["error_spike"]
    return relevant & keep


def incidents(flags_by_window: np.ndarray, gap_windows: int) -> list[tuple[int, int]]:
    """Merge flagged windows into (first, last) runs; a longer silence starts a new one."""
    w = np.flatnonzero(flags_by_window)
    if not len(w):
        return []
    cut = np.flatnonzero(np.diff(w) > gap_windows)
    return list(zip(w[np.r_[0, cut + 1]].tolist(), w[np.r_[cut, len(w) - 1]].tolist()))
