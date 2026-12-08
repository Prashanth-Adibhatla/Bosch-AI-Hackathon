"""Isolation Forest for BGL: flags windows whose mix of messages is unusual. SHAP says which messages.

    python -m logpulse.detect.iforest            # writes data/scores/iforest_bgl.parquet

One row per 5-minute window and midplane that logged anything. No labels are used: the forest is
fitted on days 0-30, and scores are put on a 0-1 scale using days 30-90.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import IsolationForest

from logpulse.features import windows
from logpulse.features.scores import save_scores, to_unit
from logpulse.parse.pipeline import PROCESSED

TRAIN_DAYS, CALIBRATE_DAYS = 30, 90
TOTALS = ["all_lines", "error_lines", "message_types", "untrained_types"]


@dataclass
class Table:
    X: np.ndarray          # log(1 + count): totals first, then one column per template seen in training
    counts: np.ndarray     # the same, as plain counts
    w: np.ndarray
    g: np.ndarray
    features: list[str]


def table(win) -> Table:
    tc = win.template_counts
    train = TRAIN_DAYS * 24 * 60 // win.minutes
    row, key = pd.factorize(tc.w * len(win.groups) + tc.g, sort=True)
    w, g = np.divmod(np.asarray(key), len(win.groups))
    known = np.unique(tc.t[tc.w < train])
    col = pd.Index(known).get_indexer(tc.t)
    ok = col >= 0
    m = sparse.coo_matrix((tc.n[ok], (row[ok], col[ok])), shape=(len(key), len(known))).toarray()
    totals = np.column_stack([win.volume[w, g], win.errors[w, g], np.bincount(row), np.bincount(row, weights=~ok)])
    counts = np.hstack([totals, m]).astype(np.float32)
    return Table(np.log1p(counts), counts, w, g, TOTALS + [win.templates[t] for t in known])


def fit(tab: Table, win, trees: int = 300, sample: int = 4096, seed: int = 0) -> IsolationForest:
    train = tab.w < TRAIN_DAYS * 24 * 60 // win.minutes
    return IsolationForest(n_estimators=trees, max_samples=min(sample, int(train.sum())), random_state=seed, n_jobs=-1).fit(tab.X[train])


def unit_scores(model: IsolationForest, tab: Table, win) -> np.ndarray:
    raw = -model.score_samples(tab.X)
    day = tab.w * win.minutes / 1440
    return to_unit(raw, raw[(day >= TRAIN_DAYS) & (day < CALIBRATE_DAYS)])


def explain(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """SHAP values, row x feature. Positive = made the window look more unusual."""
    import shap
    return -shap.TreeExplainer(model).shap_values(X)      # SHAP explains path length; short paths are the unusual ones


def add_to_packs(packs: list[dict], win, top: int = 5) -> None:
    """Give each incident the forest's score and reasons, for its most unusual window and component.

    This explains the Isolation Forest, not the filter that raised the incident."""
    tab = table(win)
    model = fit(tab, win)
    s = unit_scores(model, tab, win)
    group = {name: i for i, name in enumerate(win.groups)}
    best = []
    for p in packs:
        i, j = win.index_of(pd.Timestamp(p["window_start"])), win.index_of(pd.Timestamp(p["window_end"]))
        a, b = np.searchsorted(tab.w, [i, j])
        rows = a + np.flatnonzero(np.isin(tab.g[a:b], [group[c] for c in p["components"]]))
        best.append(rows[np.argmax(s[rows])])
    if not best:
        return
    for p, r, v in zip(packs, best, explain(model, tab.X[best])):
        p["iforest"] = {"score": round(float(s[r]), 4), "component": win.groups[tab.g[r]], "window_start": win.start_of(tab.w[r]).isoformat()}
        p["shap_top_features"] = [{"feature": tab.features[f], "count": int(tab.counts[r, f]), "value": round(float(v[f]), 3)}
                                  for f in np.argsort(-v)[:top] if v[f] > 0]


def main():
    win = windows.build(pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=windows.COLUMNS))
    tab = table(win)
    s = unit_scores(fit(tab, win), tab, win)
    keep = tab.w >= TRAIN_DAYS * 24 * 60 // win.minutes
    df = pd.DataFrame({"window_start": win.start_of(tab.w[keep]), "node_group": np.array(win.groups)[tab.g[keep]], "score": s[keep]})
    print(f"{len(df):,} window scores written to {save_scores(df, 'iforest')} ({len(tab.features)} features, {(~keep).sum():,} training rows)")


if __name__ == "__main__":
    main()
