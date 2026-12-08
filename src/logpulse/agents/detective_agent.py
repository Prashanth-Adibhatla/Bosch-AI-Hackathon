"""Agent 2: Detective, the "Log Analysis Agent" of Milestone 2.

Structured events in, incidents with evidence out. It never reads labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from logpulse.detect.duration import slow_operations
from logpulse.detect.evidence import EVENT_COLUMNS, slow_packs, window_packs
from logpulse.detect.iforest import add_to_packs
from logpulse.detect.noise_filter import DETECTORS, Config, detect, real_flags
from logpulse.features import windows

# OpenStack covers hours, not months, so its baselines must be short.
CONFIGS = {"bgl": Config(), "openstack": Config(history_days=0.25, warmup_days=1 / 24, min_history_days=1 / 24)}


def detective_node(state: dict) -> dict:
    """Reads `events_df_path` and `dataset`; optional `window_size` in minutes (default 5)."""
    dataset, path = state["dataset"], Path(state["events_df_path"])
    cfg = CONFIGS[dataset]
    cols = list(dict.fromkeys(windows.COLUMNS + EVENT_COLUMNS))
    if dataset == "openstack":
        cols += ["instance_id", "operation", "operation_s"]
    ev = pd.read_parquet(path, columns=cols)
    win = windows.build(ev, state.get("window_size", 5))
    det = detect(win, cfg)
    real = real_flags(win, det, cfg)
    packs = window_packs(win, det, real, ev, cfg)
    raw = int(np.logical_or.reduce([det[d] for d in DETECTORS]).sum())
    if dataset == "bgl" and win.n > 90 * 24 * 60 // win.minutes:     # the forest needs the 30 + 60 day history
        add_to_packs(packs, win)
        text = ev.drop_duplicates("template_id").set_index("template_id").template.astype(str).to_dict()
        for f in (f for p in packs for f in p["shap_top_features"]):
            f["message"] = text.get(f["feature"], f["feature"].replace("_", " "))
    if dataset == "openstack":
        slow = slow_packs(slow_operations(ev, "operation", "operation_s"), "operation_s", "operation")
        raw += sum(len(p["slow"]) for p in slow)
        packs += slow
    packs.sort(key=lambda p: p["window_start"])
    out = path.with_name(path.name.replace("_events.parquet", "_evidence_packs.json"))
    out.write_text(json.dumps(packs, indent=1))
    keys = ("anomaly_id", "kind", "window_start", "window_end", "first_component", "n_components", "detectors_fired")
    return {
        "anomalies": [{k: p[k] for k in keys} for p in packs],
        "evidence_packs": packs, "evidence_path": str(out),
        "detection_report": {"window_minutes": win.minutes, "windows": win.n, "components": len(win.groups),
                             "raw_anomalies": raw, "incidents": len(packs)},
    }
