"""The main BGL detector: a Random Forest that learned from past failures.

One row per 5-minute window and midplane: how often each message type appeared, plus totals.
Training needs failure labels, so it lives in eval/train_forest.py. This file only applies the
model and never sees a label.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from logpulse.parse.pipeline import ROOT

MODEL = ROOT / "models" / "forest_bgl.joblib"
TOTALS = ["all lines", "error lines", "message types"]
CRITICAL = 0.5        # chosen on days 60-90 (eval/train_forest.py)
SUSPICIOUS = 0.25     # set by hand: worth a look, not an alarm


def level(score: float) -> str:
    return "Critical" if score >= CRITICAL else "Suspicious" if score >= SUSPICIOUS else "Normal"


def features(events: pd.DataFrame, templates: list[str], minutes: int = 5) -> tuple[pd.DataFrame, np.ndarray]:
    """events: ts, node_group, template_id, is_error. Returns (window_start, node_group) rows and their counts."""
    w = events.ts.dt.floor(f"{minutes}min")
    row, keys = pd.factorize(pd.MultiIndex.from_arrays([w, events.node_group.astype(str)]), sort=True)
    n = len(keys)
    tid = events.template_id.astype(str)
    col = pd.Index(templates).get_indexer(tid)
    X = np.zeros((n, len(TOTALS) + len(templates)), np.float32)
    ok = col >= 0
    np.add.at(X, (row[ok], col[ok] + len(TOTALS)), 1)
    X[:, 0] = np.bincount(row, minlength=n)
    X[:, 1] = np.bincount(row, weights=events.is_error.to_numpy(), minlength=n)
    X[:, 2] = pd.DataFrame({"r": row, "t": tid.to_numpy()}).drop_duplicates().groupby("r").size().to_numpy()
    return pd.DataFrame({"window_start": keys.get_level_values(0), "node_group": keys.get_level_values(1)}), X


@dataclass
class Detector:
    model: object
    templates: list[str]
    trained_days: int
    _explainer: object = field(default=None, repr=False)

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.log1p(X))[:, 1]

    def reasons(self, x: np.ndarray, texts: dict[str, str], top: int = 6) -> list[dict]:
        """SHAP: how much each message type moved this window's failure score."""
        import shap
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.model)
        v = np.asarray(self._explainer.shap_values(np.log1p(x[None]), check_additivity=False))[0, :, 1]
        names = TOTALS + self.templates
        return [{"message": texts.get(names[i], names[i]), "count": int(x[i]), "effect": round(float(v[i]), 3)}
                for i in np.argsort(-np.abs(v))[:top] if abs(v[i]) >= 0.005]


def load() -> Detector:
    import joblib
    if not MODEL.exists():
        raise FileNotFoundError("The detector is not trained yet. Run: python -m logpulse.eval.train_forest")
    return Detector(**joblib.load(MODEL))
