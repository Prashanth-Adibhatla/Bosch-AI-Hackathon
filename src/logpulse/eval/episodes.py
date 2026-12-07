"""Failure episodes from alert labels. Evaluation only."""
from __future__ import annotations

import pandas as pd


def failure_episodes(alerts: pd.DataFrame, gap_min: int = 30) -> pd.DataFrame:
    """Alert lines (ts, node_group), system-wide; more than gap_min of silence starts a new episode.

    `major` = alerts on two or more node groups.
    """
    a = alerts.sort_values("ts")
    key = (a.ts.diff() > pd.Timedelta(minutes=gap_min)).cumsum()
    ep = a.groupby(key).agg(start=("ts", "min"), end=("ts", "max"), lines=("ts", "size"),
                            groups=("node_group", "nunique")).reset_index(drop=True)
    ep["prev_end"] = ep.end.shift()
    ep["major"] = ep.groups >= 2
    return ep
