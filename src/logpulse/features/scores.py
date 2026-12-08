"""The file every detector hands over: data/scores/<detector>_bgl.parquet.

One row per 5-minute window and node group: window_start (UTC), node_group, score (0-1).
Windows without a row count as score 0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from logpulse.parse.pipeline import ROOT

SCORES = ROOT / "data" / "scores"
KEYS = ["window_start", "node_group"]


def to_unit(raw: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Share of reference windows that were at most this unusual."""
    return np.searchsorted(np.sort(reference), raw, side="right") / max(len(reference), 1)


def save_scores(df: pd.DataFrame, detector: str, extra: list[str] = (), out_dir: Path = SCORES) -> Path:
    if not df.score.between(0, 1).all():
        raise ValueError("scores must be between 0 and 1, without missing values")
    if df.duplicated(KEYS).any():
        raise ValueError("more than one score for the same window and node group")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{detector}_bgl.parquet"
    df[[*KEYS, "score", *extra]].sort_values(KEYS).to_parquet(path, index=False)
    return path


def load_scores(path: Path, win) -> np.ndarray:
    """Score file -> window x group array on the grid of `win`."""
    df = pd.read_parquet(path)
    offset = (df.window_start - win.start) / pd.Timedelta(minutes=win.minutes)
    w = offset.round().astype(int).to_numpy()
    g = pd.Index(win.groups).get_indexer(df.node_group.astype(str))
    if (offset != w).any() or (w < 0).any() or (w >= win.n).any() or (g < 0).any():
        raise ValueError(f"{path} does not match the parsed data: was it made from the same bgl_events.parquet?")
    out = np.zeros((win.n, len(win.groups)))
    out[w, g] = df.score
    return out
