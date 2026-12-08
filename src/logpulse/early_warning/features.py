"""Events -> one feature row per (5-minute window, midplane), including the windows before it.

Row (t, g) holds, for midplane g, the count of every message type and three totals in window t,
then the same for window t-1, then for t-2. Those three blocks are the "chain" the model reads.
After them come a few system-wide context columns (activity now and errors over the last day),
because most BGL failures hit many midplanes at once.
Training and the live stream both call `build`, so they always see identical features.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from .config import HISTORY, LAGS, WINDOW

TOTALS = ["all lines", "error lines", "message types"]
CONTEXT = ["system lines", "system error lines", "active midplanes",
           "system error lines, last hour", "system error lines, last 6 h", "system error lines, last 24 h"]
COLUMNS = ["ts", "node_group", "is_error", "is_continuation", "template_id", "template"]


@dataclass
class Rows:
    keys: pd.DataFrame          # window_start, component: one row per midplane that logged something
    X: sparse.csr_matrix        # raw counts: LAGS blocks of len(TOTALS) + len(templates) columns, then CONTEXT

    def __len__(self) -> int:
        return len(self.keys)

    def latest(self) -> "Rows":
        """Only the rows of the most recent window (what the live stream scores)."""
        keep = (self.keys.window_start == self.keys.window_start.max()).to_numpy()
        return Rows(self.keys[keep].reset_index(drop=True), self.X[np.flatnonzero(keep)])


def build(events: pd.DataFrame, templates: list[str], totals: pd.DataFrame | None = None) -> Rows:
    """`templates` is the model's vocabulary; message types outside it still count in the totals.

    `totals` (from `window_totals`) gives the system context. The live stream passes the last
    24 hours it has seen; in training it is computed from `events`.
    """
    ev = events[~events.is_continuation]
    if totals is None:
        totals = window_totals(ev)
    start = ev.ts.dt.floor(WINDOW)
    row, keys = pd.factorize(pd.MultiIndex.from_arrays([start, ev.node_group.astype(str)]), sort=True)
    base = _counts(ev, row, len(keys), templates)
    key_df = pd.DataFrame({"window_start": keys.get_level_values(0), "component": keys.get_level_values(1)})
    blocks = [base] + [_shifted(base, key_df, keys, lag) for lag in range(1, LAGS)]
    blocks.append(sparse.csr_matrix(context(totals, key_df.window_start)))
    return Rows(key_df, sparse.hstack(blocks, format="csr"))


def window_totals(events: pd.DataFrame) -> pd.DataFrame:
    """System-wide lines, error lines and active midplanes per window, indexed by window start."""
    ev = events[~events.is_continuation]
    return (ev.assign(window_start=ev.ts.dt.floor(WINDOW))
            .groupby("window_start").agg(lines=("ts", "size"), errors=("is_error", "sum"), active=("node_group", "nunique"))
            .astype(np.float32))


def context(totals: pd.DataFrame, at: pd.Series) -> np.ndarray:
    """CONTEXT columns for each window start in `at`; silent windows count as zero."""
    if totals.empty or not len(at):
        return np.zeros((len(at), len(CONTEXT)), np.float32)
    grid = pd.date_range(min(totals.index.min(), at.min()), at.max(), freq=WINDOW)
    full = totals.reindex(grid, fill_value=0)
    per = lambda span: max(int(span / WINDOW), 1)
    table = pd.DataFrame({
        "lines": full.lines, "errors": full.errors, "active": full.active,
        "1h": full.errors.rolling(per(pd.Timedelta(hours=1)), min_periods=1).sum(),
        "6h": full.errors.rolling(per(pd.Timedelta(hours=6)), min_periods=1).sum(),
        "24h": full.errors.rolling(per(HISTORY), min_periods=1).sum()})
    return table.reindex(pd.DatetimeIndex(at)).to_numpy(np.float32)


def _counts(ev: pd.DataFrame, row: np.ndarray, n: int, templates: list[str]) -> sparse.csr_matrix:
    tid = ev.template_id.astype(str).to_numpy()
    col = pd.Index(templates).get_indexer(tid)
    known = col >= 0
    by_type = sparse.csr_matrix((np.ones(known.sum(), np.float32), (row[known], col[known])), shape=(n, len(templates)))
    lines = np.bincount(row, minlength=n)
    errors = np.bincount(row, weights=ev.is_error.to_numpy(), minlength=n)
    types = pd.DataFrame({"r": row, "t": tid}).drop_duplicates().groupby("r").size().reindex(range(n), fill_value=0).to_numpy()
    totals = sparse.csr_matrix(np.column_stack([lines, errors, types]).astype(np.float32))
    return sparse.hstack([totals, by_type], format="csr")


def _shifted(base: sparse.csr_matrix, key_df: pd.DataFrame, keys: pd.MultiIndex, lag: int) -> sparse.csr_matrix:
    """For every row, the counts of the same midplane `lag` windows earlier (zeros if it was silent)."""
    earlier = pd.MultiIndex.from_arrays([key_df.window_start - lag * WINDOW, key_df.component])
    j = pd.Series(np.arange(len(keys)), index=keys).reindex(earlier).to_numpy()
    has = ~np.isnan(j)
    pick = sparse.csr_matrix((np.ones(has.sum(), np.float32), (np.flatnonzero(has), j[has].astype(int))), shape=(len(keys),) * 2)
    return pick @ base


def model_input(X: sparse.csr_matrix) -> sparse.csr_matrix:
    """Counts are heavy-tailed; the forest sees log(1 + count)."""
    return X.log1p()
