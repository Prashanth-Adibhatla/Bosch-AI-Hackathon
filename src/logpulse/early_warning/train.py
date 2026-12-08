"""Train the precursor model on BGL days before the replay. Reads labels (with library.py, the only ones here).

    python -m logpulse.early_warning.train

Target: a midplane that is not failing now starts a failure episode within the next hour.
A "failure" is a BGL alert line (set by the administrators); an episode is a run of alert lines
on one midplane with less than 30 minutes between them. Rows of midplanes that are already
failing are left out: warning about a failure that is already visible is not early.

Steps:
1. Out-of-fold scores: the training days are cut into 5 time blocks; each block is scored by a
   forest trained on the other four. These honest scores set the watch threshold, calibrate
   scores into failure rates, and feed the chain library (library.py).
2. The final forest is trained on all training days and saved with them.
3. A row-level check on the replay days, which training never saw, always next to chance.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from . import features
from .config import CALM, EPISODE_GAP, EVENTS, FOLDS, HORIZON, LABELS, MODEL, REPLAY_FROM, TREES, WINDOW
from .model import Predictor

ROWS = MODEL.with_name("precursor_rows.parquet")      # training rows with out-of-fold scores, for library.py
WATCH_RECALL = 0.6        # the watch threshold keeps at least this share of real precursors


def load_events() -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS, columns=["event_id", *features.COLUMNS])
    ev["day"] = (ev.ts - ev.ts.min()).dt.days
    return ev


def failure_episodes(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(alert lines, episodes) per midplane. Episodes: component, start, end, failure_type."""
    labels = pd.read_parquet(LABELS)
    alerts = events[["event_id", "ts", "node_group"]].merge(labels[labels.is_alert], on="event_id")
    alerts = alerts.rename(columns={"node_group": "component"}).sort_values(["component", "ts"])
    alerts["component"] = alerts.component.astype(str)
    new = alerts.groupby("component").ts.diff().gt(EPISODE_GAP) | alerts.component.ne(alerts.component.shift())
    episodes = alerts.assign(n=new.cumsum()).groupby("n").agg(
        component=("component", "first"), start=("ts", "min"), end=("ts", "max"),
        failure_type=("alert_type", lambda s: str(s.mode().iloc[0])))
    return alerts[["ts", "component"]], episodes.reset_index(drop=True)


def _ns(values) -> np.ndarray:
    """Timestamps as int64 nanoseconds, so time-zone handling cannot get in the way."""
    return pd.DatetimeIndex(values).as_unit("ns").asi8


def targets(keys: pd.DataFrame, alerts: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    """Per row: eligible (not failing now), y (failure within the horizon), minutes to it, its type."""
    n = len(keys)
    begin = _ns(keys.window_start)
    end = begin + WINDOW.value
    eligible, y = np.ones(n, bool), np.zeros(n, bool)
    minutes, failure_type = np.full(n, np.nan), np.full(n, None, object)
    alert_ts = {c: np.sort(_ns(d.ts)) for c, d in alerts.groupby("component")}
    by_comp = {c: d.sort_values("start") for c, d in episodes.groupby("component")}
    for comp, idx in keys.groupby("component").indices.items():
        if comp in alert_ts:                     # any alert line between CALM before the window and its end
            a = alert_ts[comp]
            eligible[idx] = np.searchsorted(a, end[idx]) == np.searchsorted(a, begin[idx] - CALM.value)
        if comp in by_comp:                      # the next episode that starts after the window closed
            ep = by_comp[comp]
            starts = _ns(ep.start)
            i = np.searchsorted(starts, end[idx])
            has = i < len(starts)
            gap = np.full(len(idx), np.inf)
            gap[has] = (starts[i[has]] - end[idx][has]) / 60e9
            hit = gap <= HORIZON.total_seconds() / 60
            y[idx] = hit
            minutes[idx[hit]] = gap[hit]
            failure_type[idx[hit]] = ep.failure_type.to_numpy()[i[hit]]
    return pd.DataFrame({"eligible": eligible, "y": y & eligible, "minutes_to_failure": minutes, "failure_type": failure_type})


def new_forest() -> RandomForestClassifier:
    return RandomForestClassifier(TREES, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=0)


def out_of_fold(X, y: np.ndarray, day: np.ndarray) -> np.ndarray:
    blocks = np.array_split(np.unique(day), FOLDS)
    score = np.zeros(len(y))
    for k, block in enumerate(blocks, 1):
        test = np.isin(day, block)
        forest = new_forest().fit(features.model_input(X[~test]), y[~test])
        score[test] = forest.predict_proba(features.model_input(X[test]))[:, 1]
        print(f"  fold {k}/{FOLDS}: days {block.min()}-{block.max()}, {test.sum()} rows")
    return score


def watch_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """The highest score threshold that still keeps WATCH_RECALL of the real precursors."""
    _, r, t = precision_recall_curve(y, score)
    return float(t[np.flatnonzero(r[:-1] >= WATCH_RECALL).max()])


def quality(y: np.ndarray, score: np.ndarray, watch: float) -> dict:
    """Ranking quality and what the watch threshold keeps, with the chance level beside each."""
    flag = score >= watch
    tp = int((y & flag).sum())
    return {"auc": round(roc_auc_score(y, score), 3), "auc_chance": 0.5,
            "average_precision": round(average_precision_score(y, score), 3), "base_rate": round(float(y.mean()), 3),
            "candidates": int(flag.sum()), "candidate_failure_rate": round(tp / max(flag.sum(), 1), 3),
            "precursors_kept": round(tp / max(y.sum(), 1), 3)}


def main():
    ev = load_events()
    alerts, episodes = failure_episodes(ev)
    train_ev, test_ev = ev[ev.day < REPLAY_FROM], ev[ev.day >= REPLAY_FROM]
    templates = sorted(train_ev.template_id.astype(str).unique())
    first = train_ev.drop_duplicates("template_id")
    texts = dict(zip(first.template_id.astype(str), first.template.astype(str)))

    rows = features.build(train_ev, templates)
    t = targets(rows.keys, alerts, episodes)
    keep = t.eligible.to_numpy()
    X, y = rows.X[np.flatnonzero(keep)], t.y.to_numpy()[keep]
    day = ((rows.keys.window_start - ev.ts.min().floor(WINDOW)).dt.days.to_numpy())[keep]
    print(f"Training rows: {keep.sum()} of {len(rows)} (others already failing); {y.sum()} precede a failure within the hour")

    print("Out-of-fold scores:")
    oof = out_of_fold(X, y, day)
    watch = watch_threshold(y, oof)
    calibration = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y)
    print(f"Watch threshold {watch:.3f}")

    print("Final forest on all training days")
    forest = new_forest().fit(features.model_input(X), y)
    test = features.build(test_ev, templates)
    tt = targets(test.keys, alerts, episodes)
    tk = tt.eligible.to_numpy()
    ts = forest.predict_proba(features.model_input(test.X[np.flatnonzero(tk)]))[:, 1]
    ty = tt.y.to_numpy()[tk]

    report = {
        "trained_on_days": f"1-{REPLAY_FROM - 1}", "rows": int(len(y)), "precursor_rows": int(y.sum()),
        "out_of_fold": quality(y, oof, watch), "replay_days": quality(ty, ts, watch),
    }
    print(json.dumps(report, indent=1))
    Predictor(forest, templates, texts, watch, calibration, float(y.mean()), report).save()
    saved = rows.keys[keep].assign(score=oof, y=y, minutes_to_failure=t.minutes_to_failure[keep].to_numpy(),
                                   failure_type=t.failure_type[keep].to_numpy())
    saved.to_parquet(ROWS)
    print(f"Saved {MODEL} and {ROWS}")


if __name__ == "__main__":
    main()
