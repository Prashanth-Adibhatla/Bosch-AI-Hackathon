"""Checks parsed data against the raw logs and prints the facts quoted on slides.

Uses labels, so it is evaluation only.

    python -m logpulse.eval.data_profile
"""
from __future__ import annotations

import random

import pandas as pd

from logpulse.parse.pipeline import PROCESSED, RAW


def load(name: str, columns=None) -> pd.DataFrame:
    ev = pd.read_parquet(PROCESSED / f"{name}_events.parquet", columns=columns)
    labels = pd.read_parquet(PROCESSED / f"{name}_labels_EVAL_ONLY.parquet")
    return ev.merge(labels, on="event_id", validate="one_to_one")


def crosscheck_bgl(ev: pd.DataFrame, n: int = 20_000) -> tuple[int, int]:
    """Re-read random raw lines with a plain whitespace split and compare every field."""
    pick = set(random.Random(0).sample(range(1, len(ev) + 1), n))
    rows = ev[ev.line_no.isin(pick)].set_index("line_no").to_dict("index")
    checked = bad = 0
    with open(RAW / "bgl/BGL.log", encoding="utf-8", errors="replace", newline="\n") as fh:
        for i, line in enumerate(fh, 1):
            if i not in pick:
                continue
            f, r = line.split(), rows[i]
            if f[3] != f[5]:  # malformed header, covered by unit tests
                continue
            checked += 1
            label = r["alert_type"] if r["is_alert"] else "-"
            same = (label, int(r["ts"].timestamp()), r["service"], r["level"], r["message"]) == (
                f[0], int(f[1]), f[7], f[8], " ".join(f[9:])) and r["node"] in (f[3], "UNKNOWN")
            bad += not same
    return checked, bad


def main():
    ev = load("bgl", ["event_id", "line_no", "ts", "node", "node_group", "service", "level", "is_error",
                      "template_id", "template", "message"])
    print("BGL cross-check (checked, mismatches):", crosscheck_bgl(ev))
    print("BGL alert lines:", int(ev.is_alert.sum()), "(published: 348460)")
    print("Share of error-level lines that are real alerts:", round(ev[ev.is_error].is_alert.mean(), 3))
    print(ev.groupby("level", observed=True).is_alert.agg(lines="size", alerts="sum").to_string())
    t = ev.groupby("template_id", observed=True).agg(
        template=("template", "first"), lines=("is_alert", "size"), alert_share=("is_alert", "mean"),
        error_share=("is_error", "mean"))
    noisy = t[(t.alert_share == 0) & (t.error_share > 0.9)].nlargest(6, "lines")
    print("Noisy but normal error templates:")
    for r in noisy.itertuples():
        print(f"  {r.lines:>7} {r.Index} {str(r.template)[:100]}")
    gaps = ev[ev.is_alert].ts.diff() > pd.Timedelta(minutes=30)
    print("System-wide failure episodes (30 min gap):", int(gaps.sum()) + 1)

    os_ = load("openstack", ["event_id", "operation", "operation_s"])
    spawn = os_[os_.operation == "spawn"]
    print("\nOpenStack VM spawn seconds, by label:")
    print(spawn.groupby("is_alert").operation_s.describe()[["count", "min", "50%", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
