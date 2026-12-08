"""A chain of events: which messages, in which window, pushed a midplane towards failure.

The chain comes from the forest's own decision paths: for each tree, every split on the path of
this row moves the failure score up or down, and that move is credited to the split's feature
(Saabas attribution, `shap.TreeExplainer(...).shap_values(..., approximate=True)`). Summed over all
trees, a feature's credit says how much it pushed this row towards "failure within the hour".
Because each feature belongs to one window (t-2, t-1 or t), the credits form an ordered chain.
"""
from __future__ import annotations

import re

import numpy as np

from .config import CHAIN_STEPS, LAGS, WINDOW
from .features import CONTEXT, TOTALS

MINUTES = int(WINDOW.total_seconds() // 60)


def from_credits(credits: np.ndarray, counts: np.ndarray, names: list[str], texts: dict[str, str]) -> dict:
    """credits, counts: one value per feature (LAGS blocks of `names`, then CONTEXT).

    Returns the steps, oldest window first, then the system background if it pushed the score up.
    """
    size = len(names)
    steps = []
    k = LAGS * size
    background = [{"message": name, "count": int(counts[k + i]), "push": round(float(credits[k + i]), 4), "total": True}
                  for i, name in enumerate(CONTEXT) if credits[k + i] > 0]
    for lag in reversed(range(LAGS)):
        c, n = credits[lag * size:(lag + 1) * size], counts[lag * size:(lag + 1) * size]
        top = [i for i in np.argsort(-c) if c[i] > 0 and n[i] > 0][:CHAIN_STEPS]
        steps.append({
            "window": window_label(lag), "minutes_before": lag * MINUTES,
            "events": [{"message": texts.get(names[i], names[i]), "count": int(n[i]), "push": round(float(c[i]), 4),
                        "total": names[i] in TOTALS} for i in top]})
    background.sort(key=lambda e: -e["push"])
    return {"steps": steps, "background": background[:CHAIN_STEPS]}


def window_label(lag: int) -> str:
    return "last 5 min" if lag == 0 else f"{lag * MINUTES}-{(lag + 1) * MINUTES} min before"


def describe(chain: dict) -> str:
    """Text that is embedded for the similarity search: messages in order, without numbers or IDs.

    The system background is left out on purpose: the search compares what this midplane logged.
    """
    parts = []
    for step in chain["steps"]:
        messages = [clean(e["message"]) for e in step["events"] if not e["total"]]
        busy = [e["message"] for e in step["events"] if e["total"]]
        text = "; ".join(m for m in messages if m) or "quiet"
        if busy:
            text += f" (high {', '.join(busy)})"
        parts.append(f"{step['window']}: {text}")
    return ". ".join(parts)


def clean(text: str) -> str:
    text = re.sub(r"<\*>|<[^<>\s]*>|0x[0-9a-fA-F]+|\b\S*\d\S*", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:160]


def messages(chain: dict) -> list[str]:
    """Message texts of a chain, latest window first (for the action rules)."""
    return [e["message"] for step in reversed(chain["steps"]) for e in step["events"] if not e["total"]]
