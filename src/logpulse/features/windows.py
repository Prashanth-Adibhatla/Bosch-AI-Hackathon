"""Events -> fixed time windows per node group (BGL midplane or Nova service).

`Windows` holds dense window x group arrays; `template_counts` is the sparse
window x group x template table (also the input for any later ML model).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COLUMNS = ["event_id", "ts", "node_group", "level", "is_error", "is_continuation", "template_id"]
WARN_LEVELS = {"WARNING"}


@dataclass
class Windows:
    minutes: int
    start: pd.Timestamp            # start of window 0
    groups: list[str]
    templates: list[str]
    volume: np.ndarray             # window x group
    errors: np.ndarray
    warnings: np.ndarray
    template_counts: pd.DataFrame  # w, g, t (codes), n, first_ts

    @property
    def n(self) -> int:
        return len(self.volume)

    def start_of(self, w) -> pd.Timestamp:
        return self.start + pd.to_timedelta(np.asarray(w) * self.minutes, unit="min")

    def end_of(self, w) -> pd.Timestamp:
        """A window's signal is only known once the window has closed."""
        return self.start_of(np.asarray(w) + 1)

    def index_of(self, ts) -> np.ndarray:
        return np.asarray((ts - self.start) // pd.Timedelta(minutes=self.minutes))


def build(events: pd.DataFrame, minutes: int = 5) -> Windows:
    ev = events[~events.is_continuation]
    start = ev.ts.min().floor(f"{minutes}min")
    w = ((ev.ts - start) // pd.Timedelta(minutes=minutes)).to_numpy().astype(np.int64)
    g, groups = pd.factorize(ev.node_group.astype(str), sort=True)
    t, templates = pd.factorize(ev.template_id.astype(str))
    shape = (int(w.max()) + 1, len(groups))
    flat = w * shape[1] + g

    def count(mask=None):
        return np.bincount(flat if mask is None else flat[mask], minlength=shape[0] * shape[1]).reshape(shape)

    tc = (pd.DataFrame({"w": w, "g": g, "t": t, "ts": ev.ts.to_numpy()})
          .groupby(["w", "g", "t"], sort=True).ts.agg(n="size", first_ts="min").reset_index())
    return Windows(minutes, start, list(groups), list(templates), count(), count(ev.is_error.to_numpy()),
                   count(ev.level.astype(str).isin(WARN_LEVELS).to_numpy()), tc)
