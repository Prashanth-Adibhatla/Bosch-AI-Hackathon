"""Held-out results: each detector alone, the naive alarm, and the final filter.

BGL days 90+ were not used to choose any setting.

    python -m logpulse.eval.compare_table
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from logpulse.detect.duration import slow_operations
from logpulse.detect.noise_filter import DETECTORS, Config, detect, real_flags
from logpulse.eval.lead_time import score
from logpulse.eval.tune import TUNE_DAYS, load_bgl
from logpulse.parse.pipeline import PROCESSED


def bgl() -> tuple[pd.DataFrame, dict]:
    win, ep = load_bgl()
    lo, hi = TUNE_DAYS[1] * 24 * 60 // win.minutes, win.n
    cfg = Config()
    det = detect(win, cfg)
    raw = np.logical_or.reduce([det[d] for d in DETECTORS])
    real = real_flags(win, det, cfg)
    flags = {"naive: any error line": win.errors > 0} | {d: det[d] for d in DETECTORS}
    flags |= {"all detectors, unfiltered": raw, "LogPulse (filtered)": real}
    table = pd.DataFrame({k: score(v.any(1), win, ep, lo, hi) for k, v in flags.items()}).T
    n = int(table.loc["LogPulse (filtered)", "incidents"])
    errors, anomalies = int(win.errors[lo:hi].sum()), int(raw[lo:hi].sum())
    return table, {"test_from": str(win.start_of(lo)), "test_to": str(win.end_of(hi - 1)), "error_lines": errors,
                   "raw_anomalies": anomalies, "incidents": n, "compression_raw_to_incidents": round(anomalies / n, 1)}


def openstack() -> dict:
    ev = pd.read_parquet(PROCESSED / "openstack_events.parquet", columns=["event_id", "ts", "instance_id", "operation", "operation_s"])
    labels = pd.read_parquet(PROCESSED / "openstack_labels_EVAL_ONLY.parquet")
    bad = set(ev.merge(labels[labels.is_alert], on="event_id").instance_id.dropna())
    slow = slow_operations(ev, "operation", "operation_s")
    flagged = set(slow[slow.slow].instance_id)
    return {"vms": int(ev.instance_id.nunique()), "abnormal_vms": len(bad), "flagged": len(flagged),
            "found": len(bad & flagged), "false_alarms": len(flagged - bad)}


def main():
    table, info = bgl()
    table.to_csv(PROCESSED / "bgl_detector_comparison.csv")
    os_ = openstack()
    (PROCESSED / "detection_summary.json").write_text(json.dumps({"bgl": info, "openstack": os_}, indent=2))
    print(json.dumps(info, indent=2))
    print(table.T.to_string())
    print("OpenStack slow-operation detector:", os_)


if __name__ == "__main__":
    main()
