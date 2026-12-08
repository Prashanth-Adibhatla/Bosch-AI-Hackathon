"""Train the Random Forest detector on labelled BGL days and check it on later days.

    python -m logpulse.eval.train_forest            # check on days 60-90, then train on days 1-90 and save
    python -m logpulse.eval.train_forest --final    # saved model on days 90+, the held-out test

The label is the target only: does this midplane log an alert in this window? It is never an input.
BGL's labels follow message types, so a model that learns them does well on failure types it has
met and can miss new ones. The "new messages" tool of the agent covers those.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from logpulse.detect.forest import CRITICAL, MODEL, SUSPICIOUS, features, load
from logpulse.detect.noise_filter import Config, detect, real_flags
from logpulse.eval.episodes import failure_episodes
from logpulse.eval.lead_time import score
from logpulse.eval.score_file import SHOW
from logpulse.features import windows
from logpulse.parse.pipeline import PROCESSED

CHECK, TRAIN = (60, 90), 90


def new_forest() -> RandomForestClassifier:
    return RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=0)


def fit(ev: pd.DataFrame, y: pd.Series, start: pd.Timestamp, days: int) -> dict:
    """Uses nothing after `days`, including the list of message types."""
    d = ev[(ev.ts >= start + pd.Timedelta(days=1)) & (ev.ts < start + pd.Timedelta(days=days))]
    templates = sorted(d.template_id.astype(str).unique())
    rows, X = features(d, templates)
    target = pd.MultiIndex.from_frame(rows).isin(y.index)
    return {"model": new_forest().fit(np.log1p(X), target), "templates": templates, "trained_days": days}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    final = ap.parse_args().final
    ev = pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=windows.COLUMNS)
    labels = pd.read_parquet(PROCESSED / "bgl_labels_EVAL_ONLY.parquet")
    alerts = ev.merge(labels[labels.is_alert], on="event_id")[["ts", "node_group"]]
    episodes, win = failure_episodes(alerts), windows.build(ev)
    y = alerts.assign(w=alerts.ts.dt.floor("5min"), g=alerts.node_group.astype(str)).groupby(["w", "g"]).size()
    day = 24 * 60 // win.minutes
    cfg = Config()
    real = real_flags(win, detect(win, cfg), cfg).any(1)

    def report(bundle, lo, hi):
        d = ev[(ev.ts >= win.start_of(lo * day)) & (ev.ts < win.start_of(hi))]
        rows, X = features(d, bundle["templates"])
        s = bundle["model"].predict_proba(np.log1p(X))[:, 1]
        w = win.index_of(rows.window_start).astype(int)
        flags = {"noise filter": real}
        for name, limit in (("Random Forest, Critical", CRITICAL), ("Random Forest, Suspicious or worse", SUSPICIOUS)):
            f = np.zeros(win.n, bool)
            f[w[s >= limit]] = True
            flags[name] = f
        print(pd.DataFrame({k: score(f, win, episodes, lo * day, hi) for k, f in flags.items()}).loc[SHOW].to_string())

    if final:
        d = load()
        print("Days 90+ (final test)")
        report({"model": d.model, "templates": d.templates}, TRAIN, win.n)
        return
    print("Trained on days 1-60, checked on days 60-90")
    report(fit(ev, y, win.start, CHECK[0]), CHECK[0], CHECK[1] * day)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(fit(ev, y, win.start, TRAIN), MODEL, compress=3)
    print(f"Trained on days 1-{TRAIN}, saved to {MODEL}")


if __name__ == "__main__":
    main()
