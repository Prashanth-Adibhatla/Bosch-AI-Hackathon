"""Score the warnings of a replay run against the labels, next to chance. Reads labels.

    python -m logpulse.early_warning.evaluate RUN_ID

A warning is right if a failure starts on its midplane within the hour after it was raised.
Chance is the same rate for any active midplane in any window of the same period: a warning
system is only useful where it beats that.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import features, store
from .config import HORIZON, WINDOW
from .train import failure_episodes, load_events, targets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    run_id = ap.parse_args().run_id
    with store.connect() as conn:
        warnings = pd.DataFrame(store.run_warnings(conn, run_id))
        windows = store.run_windows(conn, run_id)
    if warnings.empty:
        raise SystemExit("This run raised no warnings.")
    start, end = windows.window_start.min(), windows.window_start.max() + WINDOW

    ev = load_events()
    _, episodes = failure_episodes(ev)
    period = ev[(ev.ts >= start) & (ev.ts < end)]
    rows = features.build(period, [])
    chance = targets(rows.keys, *failure_episodes(ev))
    chance = chance[chance.eligible]

    starts = episodes[(episodes.start >= start) & (episodes.start < end + HORIZON)]
    by_comp = {c: d.start.sort_values().to_numpy() for c, d in starts.groupby("component")}

    def followed(w) -> bool:
        s = by_comp.get(w.component)
        t = np.datetime64(w.opened_at.tz_convert("UTC").tz_localize(None), "ns")
        if s is None:
            return False
        s = pd.DatetimeIndex(s).tz_localize(None).to_numpy() if getattr(pd.DatetimeIndex(s), "tz", None) else s
        return bool(((s > t) & (s <= t + HORIZON.to_timedelta64())).any())

    warnings["followed"] = [followed(w) for w in warnings.itertuples()]
    warned = {c: d.opened_at for c, d in warnings.groupby("component")}
    in_period = starts[starts.start < end]
    caught = [any(((w <= e.start) & (w >= e.start - HORIZON)).any() for w in [warned.get(e.component, pd.Series(dtype="datetime64[ns, UTC]"))])
              for e in in_period.itertuples()]
    report = {
        "run": run_id, "period": f"{start:%d %b %Y %H:%M} to {end:%d %b %Y %H:%M}",
        "chance_rate": round(float(chance.y.mean()), 4),
        "by_level": {lvl: {"warnings": int(len(d)), "followed_by_failure": round(float(d.followed.mean()), 4),
                           "lift_over_chance": round(float(d.followed.mean() / max(chance.y.mean(), 1e-9)), 2)}
                     for lvl, d in warnings.groupby("level")},
        "midplane_failures_in_period": int(len(in_period)),
        "warned_in_the_hour_before": round(float(np.mean(caught)), 4) if caught else None,
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
