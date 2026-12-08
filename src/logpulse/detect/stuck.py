"""Operations that started but did not finish in the usual time, e.g. a virtual machine that hangs while starting.

The alarm time is the moment the usual time ran out, so the warning comes while the operation is still stuck.
The limit is learned from operations of the same log that had finished before this one started.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY, MIN_HISTORY = 200, 10
RATIO, EXTRA_S = 1.25, 3.0          # set by hand on the OpenStack data: the larger of 1.25 x usual and usual + 3 s


def stuck(start: pd.Series, end: pd.Series, log_end: pd.Timestamp, ratio: float = RATIO, extra_s: float = EXTRA_S) -> tuple[list[dict], int]:
    """`start`, `end`: operation ID -> time. Returns the alarms and how many operations had enough history to be checked."""
    d = pd.DataFrame({"start": start, "end": end.reindex(start.index)}).sort_values("start")
    done = d.dropna().sort_values("end")
    took = (done.end - done.start).dt.total_seconds().to_numpy()
    finished_before = done.end.searchsorted(d.start, side="left")
    out, checked = [], 0
    for (i, s, e), k in zip(d.itertuples(), finished_before):
        past = took[max(0, k - HISTORY):k]
        if len(past) < MIN_HISTORY:
            continue
        checked += 1
        usual = float(np.median(past))
        limit = max(usual * ratio, usual + extra_s)
        alarm = s + pd.Timedelta(seconds=limit)
        if alarm <= log_end and (pd.isna(e) or e > alarm):
            out.append({"id": i, "start": s, "alarm": alarm, "usual_s": usual, "limit_s": limit, "took_s": None if pd.isna(e) else (e - s).total_seconds()})
    return out, checked
