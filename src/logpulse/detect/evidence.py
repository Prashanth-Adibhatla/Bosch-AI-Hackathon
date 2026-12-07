"""Evidence packs: every incident comes with numbers, templates and real log lines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from logpulse.features.windows import Windows

from .new_template import prior_windows
from .noise_filter import DETECTORS, Config, incidents

EVENT_COLUMNS = ["event_id", "ts", "source_file", "line_no", "node", "node_group", "level", "is_error", "template_id", "template", "message"]


def line(e) -> dict:
    return {"file": str(e.source_file), "line_no": int(e.line_no), "ts": e.ts.isoformat(), "node": str(e.node),
            "level": str(e.level), "text": e.message}


def window_packs(win: Windows, det: dict, real: np.ndarray, events: pd.DataFrame, cfg: Config) -> list[dict]:
    """`events` must be in time order and contain EVENT_COLUMNS."""
    tc, hist = win.template_counts, round(cfg.history_days * 24 * 60 / win.minutes)
    tw, prior = tc.w.to_numpy(), prior_windows(win)
    packs = []
    for k, (i, j) in enumerate(incidents(real.any(1), cfg.merge_gap_min // win.minutes), 1):
        span = real[i:j + 1]
        gs = np.flatnonzero(span.any(0))
        first_w = {g: i + int(np.argmax(span[:, g])) for g in gs}
        order = sorted(gs, key=lambda g: (first_w[g], -det["z_err"][first_w[g], g]))

        a, b = np.searchsorted(tw, i), np.searchsorted(tw, j, side="right")
        now, seen_before = tc.iloc[a:b], prior[a:b]
        mine = now.g.isin(gs).to_numpy()
        rare = [win.templates[t] for t in dict.fromkeys(now.t[mine & (seen_before > 0) & (seen_before <= cfg.rare_max)])]
        now = now[mine].groupby("t").n.sum()
        lo = max(0, i - hist)
        past = tc.iloc[np.searchsorted(tw, lo):np.searchsorted(tw, i)]
        past = past[past.g.isin(gs)].groupby("t").n.sum()
        expected = past.reindex(now.index, fill_value=0) / max(i - lo, 1) * (j - i + 1)
        surprise = (now * np.log((now + 1) / (expected + 1))).sort_values(ascending=False)

        a, b = events.ts.searchsorted(win.start_of(i)), events.ts.searchsorted(win.end_of(j))
        ev = events.iloc[a:b]
        ev = ev[ev.node_group.isin([win.groups[g] for g in gs])]
        firsts = ev.drop_duplicates("template_id").set_index(ev.drop_duplicates("template_id").template_id.astype(str))
        ranked = [win.templates[t] for t in surprise.index]
        top = ranked[:5]
        is_err = set(ev[ev.is_error].template_id.astype(str))
        errors = [t for t in ranked if t in is_err]
        before = set(tc.t.to_numpy()[:np.searchsorted(tw, i)])
        new = [win.templates[t] for t in now.index if t not in before]
        packs.append({
            "anomaly_id": f"A-{k:04d}", "kind": "log_pattern",
            "window_start": win.start_of(i).isoformat(), "window_end": win.end_of(j).isoformat(),
            "first_signal_at": win.end_of(i).isoformat(),
            "first_component": win.groups[order[0]], "components": [win.groups[g] for g in order], "n_components": len(gs),
            "detectors_fired": [d for d in DETECTORS if (det[d][i:j + 1] & span).any()],
            "peak_error_z": round(float(det["z_err"][i:j + 1][span].max()), 1),
            "peak_volume_z": round(float(det["z_vol"][i:j + 1][span].max()), 1),
            "persistence_windows": int(span.any(1).sum()),
            "error_lines": int(win.errors[i:j + 1][:, gs].sum()),
            "top_templates": [{"template_id": t, "template": str(firsts.loc[t, "template"]), "count": int(now.iloc[now.index.get_loc(win.templates.index(t))]),
                               "expected": round(float(expected[win.templates.index(t)]), 2)} for t in top if t in firsts.index],
            "new_templates": new, "rare_templates": [t for t in rare if t not in new],
            # What triggered the alarm comes first: new, rare and error-level messages, then the biggest increases.
            "sample_lines": [line(firsts.loc[t]) for t in dict.fromkeys(new[:3] + rare[:2] + errors[:2] + top[:3]) if t in firsts.index],
        })
    return packs


def slow_packs(slow: pd.DataFrame, value: str, key: str) -> list[dict]:
    """One pack per VM (or per request when no VM is known) with slow operations."""
    s = slow[slow.slow]
    owner = s.instance_id.where(s.instance_id.notna(), s.event_id.astype(str))
    packs = []
    for k, (_, g) in enumerate(s.groupby(owner, sort=False), 1):
        packs.append({
            "anomaly_id": f"S-{k:04d}", "kind": "slow_operation",
            "window_start": g.ts.min().isoformat(), "window_end": g.ts.max().isoformat(), "first_signal_at": g.ts.min().isoformat(),
            "first_component": str(g.node_group.iloc[0]), "components": sorted(set(g.node_group.astype(str))),
            "n_components": int(g.node_group.nunique()), "instance_id": g.instance_id.iloc[0], "detectors_fired": ["duration"],
            "slow": [{"operation": str(getattr(r, key)), "seconds": round(getattr(r, value), 2), "usual_seconds": round(r.median, 2),
                      "times_slower": round(r.ratio, 2)} for r in g.itertuples()],
            "sample_lines": [line(r) for r in g.head(3).itertuples()],
        })
    return packs
