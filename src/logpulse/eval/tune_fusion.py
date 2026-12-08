"""Choose the hybrid weights and limits on BGL days 30-90.

    python -m logpulse.eval.tune_fusion          # writes models/fusion_bgl.json

Every detector keeps a weight of at least 0.2, so the score stays a mix of all four.
suspicious: the limit with the best F1. critical: fixed by hand at 0.9 (strong or agreeing signals).
Days 90+ are never read here. Final test, once:
    python -m logpulse.eval.tune_fusion --final
"""
from __future__ import annotations

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from logpulse.detect.fusion import DETECTORS, SETTINGS, fuse, per_window, signals
from logpulse.eval.lead_time import score
from logpulse.eval.score_file import SHOW
from logpulse.eval.tune import TUNE_DAYS, load_bgl

LIMITS = np.round(np.arange(0.1, 1.0, 0.05), 2)
CRITICAL = 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="score the saved settings on days 90+; changes nothing")
    final = ap.parse_args().final
    win, ep = load_bgl()
    lo, hi = (d * 24 * 60 // win.minutes for d in TUNE_DAYS)
    w, _, S = signals(win)
    filt = per_window((S[:, 0] > 0).astype(float), w, win.n) > 0
    if not final:
        keep = w < hi
        wt, St = w[keep], S[keep]
        rows = []
        for weights in product((0.6, 0.8, 1.0), *[(0.2, 0.4, 0.6, 0.8)] * 3):
            top = per_window(fuse(St, weights), wt, win.n)
            for t in LIMITS:
                s = score(top >= t, win, ep, lo, hi, chance_runs=0)
                rows.append((*weights, t, s["f1"], s["precision"], s["recall"], s["false_alarms_per_day"]))
        d = pd.DataFrame(rows, columns=[*DETECTORS, "limit", "f1", "precision", "recall", "false_alarms_per_day"])
        d["model_weight"] = d[list(DETECTORS[1:])].sum(axis=1)
        best = d.sort_values(["f1", "model_weight"], ascending=[False, True]).iloc[0]      # ties: the simpler mix
        print(d.sort_values("f1", ascending=False).head(8).to_string(index=False))
        cfg = {"weights": {k: float(best[k]) for k in DETECTORS}, "suspicious": float(best.limit),
               "critical": CRITICAL, "chosen_on": "BGL days 30-90"}
        SETTINGS.parent.mkdir(exist_ok=True)
        SETTINGS.write_text(json.dumps(cfg, indent=1))
    cfg = json.loads(SETTINGS.read_text())
    print(json.dumps(cfg))
    a, b = (hi, win.n) if final else (lo, hi)
    top = per_window(fuse(S, [cfg["weights"][k] for k in DETECTORS]), w, win.n)
    flags = {"noise filter": filt, "hybrid": top >= cfg["suspicious"], "hybrid, Critical only": top >= cfg["critical"]}
    print("\nDays 90+ (final test)" if final else "\nDays 30-90 (tuning)")
    print(pd.DataFrame({k: score(f, win, ep, a, b) for k, f in flags.items()}).loc[SHOW].to_string())


if __name__ == "__main__":
    main()
