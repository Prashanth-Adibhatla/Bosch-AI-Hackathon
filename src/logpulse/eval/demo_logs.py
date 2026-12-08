"""Cut the demo logs for the dashboard from BGL.log, with the label column blanked.

    python -m logpulse.eval.demo_logs            # writes data/samples/demo/

What really happened next goes into answers.json, which the page shows only on request.
"""
from __future__ import annotations

import json

import pandas as pd

from logpulse.eval.tune import load_bgl
from logpulse.parse.pipeline import PROCESSED, RAW, SAMPLES

OUT = SAMPLES / "demo"
# Hand-picked to show three different situations; they say nothing about how often each occurs.
CASES = {"1_warning_before_failure": ("2005-11-14 11:15", "2005-11-14 12:30"),
         "2_failure_under_way": ("2005-09-08 19:50", "2005-09-08 21:00"),
         "3_normal_operation": None}


def quiet_hour(win, ep) -> tuple[str, str]:
    """A busy hour in the last months, hours away from any failure and without an alarm."""
    hybrid = pd.read_parquet(PROCESSED.parent / "scores/hybrid_bgl.parquet", columns=["window_start", "score"])
    top = hybrid.groupby("window_start").score.max()
    best = None
    for start in pd.date_range("2005-09-05", "2005-12-20", freq="1h", tz="UTC"):
        end = start + pd.Timedelta(hours=1)
        near = ((ep.start < end + pd.Timedelta(hours=3)) & (ep.end > start - pd.Timedelta(hours=3))).any()
        i = int(win.index_of(start + pd.Timedelta(minutes=4, seconds=59)))
        lines = int(win.volume[i:i + 12].sum())
        if not near and top[start - pd.Timedelta(minutes=30):end].max() < 0.3 and lines < 3000 and (best is None or lines > best[0]):
            best = (lines, start, end)
    return str(best[1].tz_localize(None)), str(best[2].tz_localize(None))


def main():
    win, ep = load_bgl()
    ev = pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=["ts", "line_no"])
    OUT.mkdir(parents=True, exist_ok=True)
    wanted, answers = {}, {}
    for name, span in CASES.items():
        a, b = (pd.Timestamp(x, tz="UTC").floor("5min") for x in (span or quiet_hour(win, ep)))
        for n in ev.line_no[(ev.ts >= a) & (ev.ts < b)]:
            wanted[n] = name
        x = ep[(ep.end >= a) & (ep.start <= b + pd.Timedelta(hours=3))]
        answers[name] = {"from": a.isoformat(), "to": b.isoformat(), "failure_start": x.start.min().isoformat() if len(x) else None}
    text = {k: [] for k in CASES}
    with open(RAW / "bgl/BGL.log", encoding="utf-8", errors="replace", newline="\n") as fh:
        for n, line in enumerate(fh, 1):
            if n in wanted:
                text[wanted[n]].append("- " + line.split(" ", 1)[1])
    for k, lines in text.items():
        (OUT / f"{k}.log").write_text("".join(lines), encoding="utf-8")
        print(k, len(lines), "lines", answers[k])
    (OUT / "answers.json").write_text(json.dumps(answers, indent=1))


if __name__ == "__main__":
    main()
