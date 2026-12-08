"""Two checks on a service over time: its log lines almost stop, or its responses get slow.

Both work on 1-minute windows and compare a component only with its own earlier minutes. A minute is
judged once it is over, so incomplete minutes at the edges of the log are left out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MINUTE = pd.Timedelta("1min")
MAX_MINUTES = 366 * 24 * 60                                            # longer logs are far too thin for 1-minute windows
LOW, DROP_MINUTES, MIN_LINES = 0.2, 3, 10                              # all limits here were set by hand
DROP_HISTORY, SLOW_HISTORY, MIN_HISTORY = 30, 60, 10
SLOW_RATIO, SLOW_Z, MIN_REQUESTS = 2.0, 8.0, 5


def traffic_drops(ts: pd.Series, log_start: pd.Timestamp, log_end: pd.Timestamp) -> list[dict]:
    """`ts`: times of one component's lines. A drop is known when its third low minute is over."""
    first, last = log_start.ceil("1min"), log_end.floor("1min")
    count = ts.dt.floor("1min").value_counts()
    if (count >= MIN_LINES).sum() < MIN_HISTORY / 2 or (last - first) / MINUTE > MAX_MINUTES:
        return []                                                      # the usual count can never reach MIN_LINES
    c = count.reindex(pd.date_range(first, last, freq="1min", inclusive="left"), fill_value=0)
    usual = c.shift(DROP_MINUTES).rolling(DROP_HISTORY, min_periods=MIN_HISTORY).median()
    low = (usual >= MIN_LINES) & np.logical_and.reduce([c.shift(k) < LOW * usual for k in range(DROP_MINUTES)])
    out, t = [], None
    for k in np.flatnonzero(low):
        if t is not None and c.index[k] < t:
            continue                                                   # still the same drop
        u = float(usual.iloc[k])
        back = np.flatnonzero(c.iloc[k:].to_numpy() >= LOW * u)
        t = c.index[k + back[0]] if len(back) else log_end
        start = c.index[k] - (DROP_MINUTES - 1) * MINUTE
        out.append({"start": start, "end": t, "known_at": c.index[k] + MINUTE, "usual": u, "lines": int(c[start:c.index[k]].sum()), "recovered": bool(len(back))})
    return out


def response_times(values: pd.Series, log_end: pd.Timestamp) -> pd.DataFrame:
    """`values`: response times of one component, indexed by time. One row per judged minute: value, usual, slow.

    Needs 20 earlier minutes: 10 for the usual value and 10 more for how much it normally varies."""
    values = values.sort_index()
    if values.empty or (values.index[-1] - values.index[0]) / MINUTE > MAX_MINUTES:
        return pd.DataFrame({"value": [], "usual": [], "slow": []}, index=pd.DatetimeIndex([], tz="UTC"))
    minutes = values.resample("1min")
    n = minutes.size()
    typical = n.where(n > 0).expanding().median()                      # health checks often log one value a minute
    ok = (n >= np.where(typical <= 1, 1, MIN_REQUESTS)) & (n.index + MINUTE <= log_end)
    v = minutes.quantile(0.95)[ok]
    usual = v.shift().rolling(SLOW_HISTORY, min_periods=MIN_HISTORY).median()
    mad = (v - usual).abs().shift().rolling(SLOW_HISTORY, min_periods=MIN_HISTORY).median()
    z = (v - usual) / np.maximum(1.4826 * mad, 0.05 * usual)
    return pd.DataFrame({"value": v, "usual": usual, "slow": (z >= SLOW_Z) & (v >= SLOW_RATIO * usual)})


def slow_periods(table: pd.DataFrame, errors: pd.Series) -> list[dict]:
    """Groups slow minutes. Real: 2 of 3 minutes in a row are slow, or the component logged an error in a slow minute.
    Anything else is a short spike. `errors`: times of the component's error lines."""
    hot = table[table.slow]
    bad = set(errors.dt.floor("1min"))
    out = []
    for _, part in hot.groupby((hot.index.to_series().diff() > 2 * MINUTE).cumsum()):
        proof = [t for t in part.index if t in bad][:1] + list(part.index[1:2])
        peak = part.value.idxmax()
        out.append({"start": part.index[0], "end": part.index[-1] + MINUTE, "known_at": (min(proof) if proof else part.index[0]) + MINUTE, "real": bool(proof),
                    "minutes": len(part), "peak_at": peak, "peak": float(part.value[peak]), "usual": float(part.usual[peak])})
    return out
