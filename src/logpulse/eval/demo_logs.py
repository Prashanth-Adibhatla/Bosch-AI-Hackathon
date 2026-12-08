"""Cut the demo logs for the dashboard from the real datasets. BGL's label column is blanked.

    python -m logpulse.eval.demo_logs                 # writes data/samples/demo/
    python -m logpulse.eval.demo_logs --openstack     # only logs 8 and 9

What really happened next goes into answers.json, which the page shows only on request.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from logpulse.eval.tune import load_bgl
from logpulse.parse import openstack
from logpulse.parse.pipeline import PROCESSED, RAW, SAMPLES

OUT = SAMPLES / "demo"
# Hand-picked to show three different situations; they say nothing about how often each occurs.
CASES = {"1_warning_before_failure": ("2005-11-14 11:15", "2005-11-14 12:30"),
         "2_failure_under_way": ("2005-09-08 19:50", "2005-09-08 21:00"),
         "3_normal_operation": None}
OPENSTACK = {"8_openstack_slow_vms": ("openstack_abnormal.log", "2017-05-14 20:30", "2017-05-14 22:00"),
             "9_openstack_api_outage": ("openstack_normal2.log", "2017-05-17 05:45", "2017-05-17 06:45")}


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


def cut_openstack() -> dict:
    failed, answers = openstack.read_abnormal_instances(RAW / "openstack/anomaly_labels.txt"), {}
    for name, (source, a, b) in OPENSTACK.items():
        lines, vms = [], {}
        with open(RAW / "openstack" / source, encoding="utf-8", errors="replace", newline="\n") as fh:
            for line in fh:
                m = openstack.LINE_RE.match(line.rstrip("\r\n"))            # the first column also holds a date, so cut by the time field
                if m and a <= m["ts"] < b:
                    lines.append(line)
                    if "Creating image" in line and (vm := openstack.UUID_RE.search(m["message"])[0]) in failed:
                        vms.setdefault(vm, m["ts"][:19])
        (OUT / f"{name}.log").write_text("".join(lines), encoding="utf-8")
        answers[name] = {"from": a, "to": b, "failed_vms": vms or None}       # None: this period has no labels
        print(name, len(lines), "lines", answers[name])
    return answers


def cut_bgl() -> dict:
    win, ep = load_bgl()
    ev = pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=["ts", "line_no"])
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
    return answers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openstack", action="store_true")
    only = ap.parse_args().openstack
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "answers.json"
    answers = json.loads(path.read_text()) if only else cut_bgl()
    path.write_text(json.dumps(answers | cut_openstack(), indent=1))


if __name__ == "__main__":
    main()
