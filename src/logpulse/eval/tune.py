"""Grid search on the BGL tuning period (days 30-90). Never looks at later days.

    python -m logpulse.eval.tune
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import pandas as pd

from logpulse.detect.noise_filter import Config, detect, real_flags
from logpulse.eval.episodes import failure_episodes
from logpulse.eval.lead_time import score
from logpulse.features import windows
from logpulse.parse.pipeline import PROCESSED

TUNE_DAYS = (30, 90)


def load_bgl():
    ev = pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=windows.COLUMNS)
    labels = pd.read_parquet(PROCESSED / "bgl_labels_EVAL_ONLY.parquet")
    alerts = ev.merge(labels[labels.is_alert], on="event_id")[["ts", "node_group"]]
    return windows.build(ev), failure_episodes(alerts)


def main():
    win, ep = load_bgl()
    lo, hi = (d * 24 * 60 // win.minutes for d in TUNE_DAYS)
    rows = []
    for z, rare in product((2, 2.5, 3, 4, 6), (3, 10)):
        det = detect(win, Config(z_th=z, rare_max=rare))
        for mode, spread in product(("strict", "corroborated", "error_or_corroborated"), (2, 4, 8)):
            cfg = replace(Config(), z_th=z, rare_max=rare, mode=mode, min_spread=spread)
            s = score(real_flags(win, det, cfg).any(1), win, ep, lo, hi, chance_runs=0)
            rows.append({"mode": mode, "z": z, "rare": rare, "spread": spread}
                        | {k: s[k] for k in ("precision", "recall", "f1", "early", "false_alarms_per_day")})
    print(pd.DataFrame(rows).sort_values("f1", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
