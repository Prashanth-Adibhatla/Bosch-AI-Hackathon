"""The precursor model: a Random Forest that scores "this midplane fails within the hour".

Training needs labels and lives in train.py. This file only loads, scores and explains.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
from scipy import sparse

from . import chains
from .config import MODEL
from .features import TOTALS, Rows, model_input


@dataclass
class Predictor:
    forest: object
    templates: list[str]                 # vocabulary: message-type IDs the forest knows
    texts: dict[str, str]                # message-type ID -> message text
    watch: float                         # score from which a row becomes a candidate
    calibration: object                  # isotonic map: forest score -> observed failure rate (out of fold)
    base_rate: float                     # usual share of rows followed by a failure within the hour
    report: dict = field(default_factory=dict)
    _explainer: object = field(default=None, repr=False)

    @property
    def names(self) -> list[str]:
        return TOTALS + self.templates

    def score(self, X: sparse.csr_matrix) -> np.ndarray:
        return self.forest.predict_proba(model_input(X))[:, 1]

    def probability(self, score) -> np.ndarray:
        """Forest scores are not probabilities; this maps them to failure rates seen out of fold."""
        return self.calibration.predict(np.atleast_1d(score))

    def chains(self, X: sparse.csr_matrix) -> list[dict]:
        """The chain of events for each row, from the forest's decision paths."""
        if X.shape[0] == 0:
            return []
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.forest)
        credits = np.asarray(self._explainer.shap_values(model_input(X).toarray(), approximate=True))
        credits = credits[..., 1] if credits.ndim == 3 else credits      # the "failure" class
        counts = X.toarray()
        return [chains.from_credits(credits[i], counts[i], self.names, self.texts) for i in range(X.shape[0])]

    def candidates(self, rows: Rows) -> list[dict]:
        """Rows at or above `watch`, with score and chain, worst first."""
        s = self.score(rows.X) if len(rows) else np.array([])
        pick = np.flatnonzero(s >= self.watch)
        pick = pick[np.argsort(-s[pick])]
        found = self.chains(rows.X[pick])
        p = self.probability(s[pick]) if len(pick) else []
        return [{"component": rows.keys.component.iloc[i], "window_start": rows.keys.window_start.iloc[i],
                 "score": round(float(s[i]), 3), "model_probability": round(float(q), 4), "chain": c}
                for i, q, c in zip(pick, p, found)]

    def save(self) -> None:
        MODEL.parent.mkdir(exist_ok=True)
        joblib.dump({k: v for k, v in self.__dict__.items() if not k.startswith("_")}, MODEL, compress=3)


def load() -> Predictor:
    if not MODEL.exists():
        raise FileNotFoundError(f"{MODEL} is missing. Train it first: python -m logpulse.early_warning.train")
    return Predictor(**joblib.load(MODEL))
