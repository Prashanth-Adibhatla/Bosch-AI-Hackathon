"""First-seen and rare templates. Only the past is consulted for each window."""
from __future__ import annotations

import numpy as np

from logpulse.features.windows import Windows


def novelty(win: Windows, rare_max: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Counts per window x group of templates that are new / rare at that moment.

    new:  no earlier window in the whole system contained the template
    rare: 1..rare_max earlier windows did
    """
    tc = win.template_counts
    seen = tc[["w", "t"]].drop_duplicates().sort_values("w", kind="stable")
    seen["prior"] = seen.groupby("t").cumcount()
    prior = tc.merge(seen, on=["w", "t"], how="left").prior.to_numpy()
    new, rare = np.zeros_like(win.volume), np.zeros_like(win.volume)
    for out, mask in ((new, prior == 0), (rare, (prior > 0) & (prior <= rare_max))):
        np.add.at(out, (tc.w[mask], tc.g[mask]), 1)
    return new, rare
