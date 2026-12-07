"""Agent 1: Parser. A LangGraph-compatible node (state in, state update out).

It is deterministic on purpose: an LLM would be slower and could invent fields.
The labels path is deliberately not put into the shared state.
"""
from __future__ import annotations

from pathlib import Path

from logpulse.parse import pipeline


def parser_node(state: dict) -> dict:
    """Reads `dataset`, optional `sample` and `out_dir`. Skips parsing if outputs are up to date."""
    out_dir = Path(state.get("out_dir", pipeline.PROCESSED))
    result = pipeline.run(state["dataset"], state.get("sample", False), out_dir, reuse=True)
    return {
        "events_df_path": result["paths"]["events"],
        "templates_path": result["paths"]["templates"],
        "parse_report": result["report"],
    }
