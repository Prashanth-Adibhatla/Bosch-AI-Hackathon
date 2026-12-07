"""Semantic novelty: is a new or rare BGL message unlike everything seen before?

    python -m logpulse.detect.semantic           # writes data/scores/semantic_bgl.parquet

Only the templates are embedded (a few hundred), not the log lines. No training and no labels.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from logpulse.detect.new_template import prior_windows
from logpulse.features import windows
from logpulse.features.scores import save_scores
from logpulse.parse.pipeline import PROCESSED

WARMUP_DAYS, RARE_MAX = 30, 10


def clean(template: str) -> str:
    """Placeholders carry no meaning for a language model."""
    return re.sub(r"\s+", " ", re.sub(r"<[^<>\s]*>", " ", template)).strip() or "empty message"


def embed(texts: list[str]) -> np.ndarray:
    """MiniLM through Chroma's built-in ONNX model (about 80 MB, downloaded on first use)."""
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    fn = DefaultEmbeddingFunction()
    v = np.vstack([np.asarray(fn(texts[i:i + 64])) for i in range(0, len(texts), 64)])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def template_novelty(vectors: np.ndarray, first_window: np.ndarray) -> np.ndarray:
    """1 - similarity to the closest template first seen in an EARLIER window."""
    sim = vectors @ vectors.T
    sim[first_window[None, :] >= first_window[:, None]] = -np.inf
    best = sim.max(axis=1)
    return np.clip(1 - np.where(np.isfinite(best), best, 0), 0, 1)


def semantic_scores(win, vectors: np.ndarray) -> pd.DataFrame:
    """`vectors` follow win.templates. A template scores only while it is new or rare."""
    tc = win.template_counts
    nov = template_novelty(vectors, tc.groupby("t").w.min().reindex(range(len(win.templates))).to_numpy())
    warm = WARMUP_DAYS * 24 * 60 // win.minutes
    d = tc.assign(score=nov[tc.t], prior=prior_windows(win))
    d = d[(d.w >= warm) & (d.prior <= RARE_MAX)].sort_values("score", ascending=False).drop_duplicates(["w", "g"])
    return pd.DataFrame({"window_start": win.start_of(d.w), "node_group": np.array(win.groups)[d.g],
                         "score": d.score.to_numpy(), "template_id": np.array(win.templates)[d.t]})


def main():
    win = windows.build(pd.read_parquet(PROCESSED / "bgl_events.parquet", columns=windows.COLUMNS))
    text = pd.read_parquet(PROCESSED / "bgl_templates.parquet").set_index("template_id").template
    df = semantic_scores(win, embed([clean(text[t]) for t in win.templates]))
    path = save_scores(df, "semantic", extra=["template_id"])
    print(f"{len(df):,} window scores written to {path}")


if __name__ == "__main__":
    main()
