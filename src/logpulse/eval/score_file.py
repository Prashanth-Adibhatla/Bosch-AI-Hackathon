"""Check any detector's score file against the known BGL failures.

    python -m logpulse.eval.score_file data/scores/lstm_bgl.parquet
    python -m logpulse.eval.score_file data/scores/lstm_bgl.parquet --final

The alarm threshold is chosen by F1 on days 30-90. Days 90+ are the final test and are only
scored with --final: do not change the model after looking at them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from logpulse.detect.noise_filter import Config, detect, real_flags
from logpulse.eval.lead_time import score
from logpulse.eval.tune import TUNE_DAYS, load_bgl
from logpulse.features.scores import load_scores

SHOW = ["episodes", "incidents", "precision", "recall", "f1", "false_alarms_per_day",
        "early", "early_chance", "early_p", "early_major", "early_major_chance", "lead_median_min"]
QUANTILES = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995]


def best_threshold(s: np.ndarray, base: np.ndarray, win, ep, lo: int, hi: int) -> float:
    tune = s[lo:hi][s[lo:hi] > 0]
    if not len(tune):
        raise ValueError("the score file has no scores above 0 in days 30-90")
    ths = np.unique(np.quantile(tune, QUANTILES))
    return max(ths, key=lambda t: score(((s >= t) | base).any(1), win, ep, lo, hi, chance_runs=0)["f1"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--final", action="store_true", help="also score the held-out days 90+")
    args = ap.parse_args()
    win, ep = load_bgl()
    s = load_scores(args.path, win)
    cfg = Config()
    real = real_flags(win, detect(win, cfg), cfg)
    per_day = 24 * 60 // win.minutes
    lo, hi = (d * per_day for d in TUNE_DAYS)

    none = np.zeros_like(real)
    flags = {"LogPulse filter": real}
    for name, base in ((args.path.stem, none), (f"filter + {args.path.stem}", real)):
        t = best_threshold(s, base, win, ep, lo, hi)
        print(f"{name}: alarm when score >= {t:.4f}")
        flags[name] = (s >= t) | base
    periods = {"Days 30-90 (tuning)": (lo, hi)} | ({"Days 90+ (final test)": (hi, win.n)} if args.final else {})
    for title, (a, b) in periods.items():
        print(f"\n{title}")
        print(pd.DataFrame({k: score(f.any(1), win, ep, a, b) for k, f in flags.items()}).loc[SHOW].to_string())


if __name__ == "__main__":
    main()
