"""Does the vector-database risk say more than the overall failure rate? Each alarm sees only its past.

    python -m logpulse.eval.retrieval            # days 30-90
    python -m logpulse.eval.retrieval --final    # days 90+, the held-out test
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from logpulse.advise import store
from logpulse.advise.risk import assess

MIN_PAST = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    final = ap.parse_args().final
    history, col = store.load_history(), store.collection()
    first = min(store.epoch(r["incident"]["window_start"]) for r in history.values())
    rows = []
    for r in history.values():                     # the first alarm comes right after the 30-day warm-up
        now = store.epoch(r["incident"]["first_signal_at"])
        known = store.past(col, now)
        if ((now - first) / 86400 >= 60) != final or sum(known.values()) < MIN_PAST:
            continue
        a = assess(store.similar(col, store.describe(r["incident"]), now), known)
        rows.append({"outcome": r["outcome"], "level": a["level"], "failing": a["p_already_failing"], "soon": a["p_failure_within_hour"],
                     "u_failing": a["usual_already_failing"], "u_soon": a["usual_failure_within_hour"]})
    d = pd.DataFrame(rows)
    print(f"{'Days 90+ (final test)' if final else 'Days 30-90'}: {len(d)} incidents")
    quiet = d[d.outcome != "failing"]
    tests = {"already failing": (d, "failing", "failing"), "failure within the hour (not yet failing)": (quiet, "soon", "failure_soon")}
    for name, (x, p, target) in tests.items():
        y = (x.outcome == target).to_numpy()
        auc = roc_auc_score(y, x[p]) if 0 < y.sum() < len(y) else np.nan
        print(f"{name}: {y.sum()} of {len(y)} | AUC {auc:.3f} (0.5 = chance) | "
              f"Brier {brier_score_loss(y, x[p]):.3f} vs {brier_score_loss(y, x['u_' + p]):.3f} using the overall rate (lower is better)")
    print(pd.crosstab(d.level, d.outcome).to_string())


if __name__ == "__main__":
    main()
