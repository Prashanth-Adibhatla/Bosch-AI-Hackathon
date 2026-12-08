"""Fill the pgvector chain library from the training days. Run after train.py.

    python -m logpulse.early_warning.library

Every training row the forest flagged out of fold (score at or above the watch threshold) becomes
one stored chain, with what really followed it: a failure on that midplane within the hour or not.
Storing the false alarms too is what makes the lookup honest: a live chain that resembles many
harmless past chains gets a low risk. Outcomes come from train.py's labels (precursor_rows.parquet).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import chains, features, store
from .config import HORIZON, REPLAY_FROM, WINDOW
from .embed import embed
from .model import load
from .train import ROWS, load_events


def main():
    t0 = time.time()
    predictor = load()
    rows = pd.read_parquet(ROWS)
    picked = rows[rows.score >= predictor.watch].reset_index(drop=True)
    ev = load_events()
    built = features.build(ev[ev.day < REPLAY_FROM], predictor.templates)
    at = pd.MultiIndex.from_frame(built.keys).get_indexer(pd.MultiIndex.from_frame(picked[["window_start", "component"]]))
    assert (at >= 0).all(), "training rows and features disagree; run train.py again"

    found = predictor.chains(built.X[at])
    texts = [chains.describe(c) for c in found]
    vectors = embed(texts)
    records = [{
        "component": r.component, "window_start": r.window_start, "known_at": r.window_start + WINDOW + HORIZON,
        "score": float(r.score), "failed": bool(r.y), "failure_type": r.failure_type if isinstance(r.failure_type, str) else None,
        "minutes_to_failure": None if np.isnan(r.minutes_to_failure) else float(r.minutes_to_failure),
        "chain": c, "chain_text": t} for r, c, t in zip(picked.itertuples(), found, texts)]

    with store.connect() as conn:
        store.migrate(conn)
        store.replace_chains(conn, records, vectors)
        s = store.library_summary(conn)
    print(f"{s['chains']} chains stored ({s['failed']} followed by a failure), {s['first']:%d %b %Y} to {s['last']:%d %b %Y}, "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
