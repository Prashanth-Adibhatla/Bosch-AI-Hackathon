"""Risk from what happened after similar past incidents. Plain counting; the LLM has no say in it."""
from __future__ import annotations

PRIOR = 5                        # weight of the overall history, in incidents
HIGH, MEDIUM = 0.75, 0.40        # set by hand, not tuned


def assess(neighbours: list[dict], history: dict[str, int]) -> dict:
    """Share of similar incidents per outcome, pulled towards the share among all past incidents."""
    total, k = sum(history.values()), len(neighbours)
    if not total or not k:
        return {"level": "Unknown", "reason": "no past incidents were known at this time", "similar": 0}
    count = {o: sum(n["outcome"] == o for n in neighbours) for o in history}
    p = {o: (count[o] + PRIOR * history[o] / total) / (k + PRIOR) for o in history}
    bad = p["failing"] + p["failure_soon"]
    return {"level": "High" if bad >= HIGH else "Medium" if bad >= MEDIUM else "Low",
            "similar": k, "similar_already_failing": count["failing"], "similar_failure_within_hour": count["failure_soon"],
            "similar_no_failure": count["none"], "p_already_failing": round(p["failing"], 2),
            "p_failure_within_hour": round(p["failure_soon"], 2), "past_incidents": total,
            "usual_already_failing": round(history["failing"] / total, 2),
            "usual_failure_within_hour": round(history["failure_soon"] / total, 2)}
