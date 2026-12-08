"""Risk of a candidate: the model's estimate, corrected by what followed similar past chains.

    probability = (failures among similar chains + PRIOR * model probability) / (similar chains + PRIOR)

With no similar chain the model's estimate stands; with many, their outcomes dominate. The level
compares the probability with the usual failure rate, because a BGL failure within the hour is rare
and hard to foresee: "3 times the usual rate" is honest, "will fail" would not be.
"""
from __future__ import annotations

from .config import HIGH_LIFT, MEDIUM_LIFT, MIN_SIMILARITY, PRIOR


def level(lift: float) -> str:
    return "High" if lift >= HIGH_LIFT else "Medium" if lift >= MEDIUM_LIFT else "Low"


def assess(model_probability: float, neighbours: list[dict], base_rate: float) -> dict:
    near = [n for n in neighbours if n["similarity"] >= MIN_SIMILARITY]
    failed = sum(n["failed"] for n in near)
    probability = (failed + PRIOR * model_probability) / (len(near) + PRIOR)
    lift = probability / base_rate
    best = near[0]["similarity"] if near else None
    return {
        "level": level(lift), "probability": round(probability, 4), "lift": round(lift, 2), "usual_rate": round(base_rate, 4),
        "model_probability": round(model_probability, 4), "similar": len(near), "similar_failed": failed,
        "match": "none" if not near else "close" if best >= 0.85 else "partial",
        "closest": [{"chain_id": n["id"], "component": n["component"], "when": str(n["window_start"])[:16],
                     "similarity": round(float(n["similarity"]), 3), "failed": n["failed"],
                     "minutes_to_failure": n["minutes_to_failure"], "failure_type": n["failure_type"]} for n in near[:3]],
    }
