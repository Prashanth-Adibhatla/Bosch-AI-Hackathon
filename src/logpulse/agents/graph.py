"""LangGraph wiring. Day 2 adds Correlator, Predictor, Advisor and Skeptic after the Detective.

    python -m logpulse.agents.graph bgl
"""
from __future__ import annotations

import argparse
import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .detective_agent import detective_node
from .parser_agent import parser_node


class State(TypedDict, total=False):
    dataset: str
    sample: bool
    out_dir: str
    window_size: int
    events_df_path: str
    templates_path: str
    parse_report: dict
    anomalies: list[dict]
    evidence_packs: list[dict]
    evidence_path: str
    detection_report: dict


def build():
    g = StateGraph(State)
    g.add_node("parser", parser_node)
    g.add_node("detective", detective_node)
    g.add_edge(START, "parser")
    g.add_edge("parser", "detective")
    g.add_edge("detective", END)
    return g.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["bgl", "openstack"])
    out = build().invoke({"dataset": ap.parse_args().dataset})
    print(json.dumps(out["detection_report"], indent=2))
    print("Evidence:", out["evidence_path"])
    widest = max(out["evidence_packs"], key=lambda p: (p["n_components"], p.get("peak_error_z", 0)))
    widest = widest | {"components": widest["components"][:8]}
    print("Widest incident:", json.dumps(widest, indent=2))


if __name__ == "__main__":
    main()
