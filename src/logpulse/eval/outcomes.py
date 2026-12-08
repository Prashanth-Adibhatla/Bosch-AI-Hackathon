"""Incident history for the vector database: what each BGL alarm looked like, and what followed.

    python -m logpulse.eval.outcomes             # writes data/processed/bgl_incident_history.json
    LOGPULSE_DATA=bgl_sample python -m logpulse.eval.outcomes   # the same for the 2k sample

`incident` holds only the alarm's first window, i.e. what was known when it was raised.
`outcome` comes from the labels and stands in for an operator's incident records. It may be used
only from `known_at` on (one hour later), so no alarm can look up its own or a later result.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from logpulse.detect.evidence import EVENT_COLUMNS, window_packs
from logpulse.detect.noise_filter import Config, detect, incidents, real_flags
from logpulse.eval.episodes import failure_episodes
from logpulse.features import windows
from logpulse.parse.pipeline import PROCESSED

HORIZON = pd.Timedelta(minutes=60)
DATA = os.environ.get("LOGPULSE_DATA", "bgl")    # bgl, or bgl_sample for the 2k demo
HISTORY = PROCESSED / f"{DATA}_incident_history.json"


def outcome(window_start: pd.Timestamp, signal: pd.Timestamp, episodes: pd.DataFrame) -> dict:
    """failing: a failure was already under way. failure_soon: one began within the hour. none: neither."""
    if ((episodes.start < signal) & (episodes.end >= window_start)).any():
        return {"outcome": "failing", "minutes_to_failure": None}
    nxt = episodes.start[(episodes.start >= signal) & (episodes.start <= signal + HORIZON)]
    if len(nxt):
        return {"outcome": "failure_soon", "minutes_to_failure": round((nxt.min() - signal).total_seconds() / 60, 1)}
    return {"outcome": "none", "minutes_to_failure": None}


def first_windows(real: np.ndarray, gap_windows: int) -> np.ndarray:
    out = np.zeros_like(real)
    for i, _ in incidents(real.any(1), gap_windows):
        out[i] = real[i]
    return out


def main():
    ev = pd.read_parquet(PROCESSED / f"{DATA}_events.parquet", columns=list(dict.fromkeys(windows.COLUMNS + EVENT_COLUMNS)))
    labels = pd.read_parquet(PROCESSED / f"{DATA}_labels_EVAL_ONLY.parquet")
    episodes = failure_episodes(ev[["event_id", "ts", "node_group"]].merge(labels[labels.is_alert], on="event_id")[["ts", "node_group"]])
    win, cfg = windows.build(ev), Config()
    det = detect(win, cfg)
    first = first_windows(real_flags(win, det, cfg), cfg.merge_gap_min // win.minutes)
    rows = []
    for p in window_packs(win, det, first, ev, cfg):
        signal = pd.Timestamp(p["first_signal_at"])
        rows.append({"incident": p, "known_at": (signal + HORIZON).isoformat()} | outcome(pd.Timestamp(p["window_start"]), signal, episodes))
    HISTORY.write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} incidents written to {HISTORY}")
    print(pd.Series([r["outcome"] for r in rows]).value_counts().to_string())


if __name__ == "__main__":
    main()
