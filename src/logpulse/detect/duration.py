"""Slow-operation detector for logs that record how long something took.

Each value is compared with the median and MAD of the previous values of the same
operation, so it needs no separate training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def slow_operations(df: pd.DataFrame, key: str, value: str, history: int = 200, min_history: int = 30,
                    z_th: float = 8.0, min_ratio: float = 1.25, min_extra_s: float = 2.0) -> pd.DataFrame:
    """Rows of df (time-ordered) with median, robust z, ratio and a `slow` flag.

    min_extra_s drops sub-second delays, which are statistically odd but not actionable.
    """
    d = df[df[value].notna()].copy()
    grouped = d.groupby(d[key].astype(str))[value]
    d["median"] = grouped.transform(lambda s: s.shift().rolling(history, min_periods=min_history).median())
    dev = (d[value] - d["median"]).abs()
    mad = dev.groupby(d[key].astype(str)).transform(lambda s: s.shift().rolling(history, min_periods=min_history).median())
    d["z"] = (d[value] - d["median"]) / np.maximum(1.4826 * mad, 0.01 * d["median"])
    d["ratio"] = d[value] / d["median"]
    d["slow"] = (d.z >= z_th) & (d.ratio >= min_ratio) & (d[value] - d["median"] >= min_extra_s)
    return d
