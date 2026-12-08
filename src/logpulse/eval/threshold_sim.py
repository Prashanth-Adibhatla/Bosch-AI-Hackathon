"""How the user-limit early warning behaves on SIMULATED values (limit 80, one value a minute, 4 hours).

    python -m logpulse.eval.threshold_sim
"""
import numpy as np
import pandas as pd

from logpulse.detect.threshold import check


def main(runs: int = 100):
    rng, at = np.random.default_rng(1), pd.date_range("2026-01-01", periods=240, freq="1min", tz="UTC")
    rows = []
    for noise in (2, 4, 6):
        flat = [check(pd.Series(55 + rng.normal(0, noise, 240), at), 80) for _ in range(runs)]
        rows.append({"noise": noise, "rise per minute": 0, "warned": np.mean([r["first_warning_at"] is not None for r in flat])})
        for rise in (0.5, 1, 2):
            v = 50 + np.maximum(0, np.arange(240) - 100) * rise
            lead = [check(pd.Series(v + rng.normal(0, noise, 240), at), 80)["minutes_of_warning"] for _ in range(runs)]
            rows.append({"noise": noise, "rise per minute": rise, "warned": np.mean([x is not None for x in lead]),
                         "median minutes of warning": np.median([x for x in lead if x is not None])})
    print("rise 0 = flat at 55, so every warning there is false")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
