"""Replay unseen BGL days as a live stream through the early-warning agents.

    python -m logpulse.early_warning.replay                         # 12 h from day 90, 5 min of log per second
    python -m logpulse.early_warning.replay --hours 48 --speed 0    # as fast as possible
    python -m logpulse.early_warning.replay --from-day 120 --run-id demo

The day before the start is fed in first (system context needs 24 hours of history). Then every
5-minute window is handed to the agents when it closes in simulated time. Live production
integration is out of scope, so the parsed log file stands in for the stream.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from . import features, store
from .agents import Monitor
from .config import EVENTS, HISTORY, REPLAY_FROM, WINDOW
from .model import load


def read(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS, columns=features.COLUMNS, filters=[("ts", ">=", start - HISTORY), ("ts", "<", end)])
    return ev[~ev.is_continuation].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-day", type=float, default=REPLAY_FROM, help=f"day of BGL to start at (default {REPLAY_FROM}, never trained on)")
    ap.add_argument("--hours", type=float, default=12)
    ap.add_argument("--speed", type=float, default=300, help="log seconds per real second; 0 = no waiting")
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args()
    if a.from_day < REPLAY_FROM:
        raise SystemExit(f"Days before {REPLAY_FROM} were used for training; replaying them would flatter the model.")

    first = pd.read_parquet(EVENTS, columns=["ts"]).ts.min().floor("D")
    start = (first + pd.Timedelta(days=a.from_day)).floor(WINDOW)
    end = start + pd.Timedelta(hours=a.hours)
    run_id = a.run_id or f"bgl-day{a.from_day:g}-{time.strftime('%H%M%S')}"
    ev = read(start, end)
    history, live = ev[ev.ts < start], ev[ev.ts >= start]
    windows = dict(tuple(live.groupby(live.ts.dt.floor(WINDOW))))

    with store.connect() as conn:
        store.migrate(conn)
        store.start_run(conn, run_id, f"BGL {start:%d %b %Y %H:%M} + {a.hours:g} h", a.speed)
        monitor = Monitor(conn, run_id, load())
        monitor.warm(history)
        print(f"Run {run_id}: {len(live)} lines from {start:%d %b %Y %H:%M} to {end:%H:%M} on {end:%d %b}")
        try:
            for w in pd.date_range(start, end - WINDOW, freq=WINDOW):
                began = time.time()
                out = monitor.tick(w, windows.get(w, live.iloc[:0]))
                raised = [x for x in out.get("warnings", [])]
                if raised:
                    print(f"{w + WINDOW:%d %b %H:%M}  " + ", ".join(f"{x['risk']['level']} {x['component']}" for x in raised))
                if a.speed:
                    time.sleep(max(WINDOW.total_seconds() / a.speed - (time.time() - began), 0))
            store.finish_run(conn, run_id)
        except KeyboardInterrupt:
            store.finish_run(conn, run_id, "stopped")
    print(f"Done: {run_id}")


if __name__ == "__main__":
    main()
