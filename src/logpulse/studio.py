"""Entry points for LangGraph Studio: every LangGraph graph of the project, ready to run from the browser.

    .venv\\Scripts\\langgraph dev          # then open the Studio link it prints

langgraph.json (repo root) lists these functions. Inputs to type into Studio:

  full_workflow    {"window_start": "2005-09-21T01:15:00Z", "use_web": false}
                   the whole Milestone 3 system: early warning -> pick the riskiest warning -> investigation
  early_warning    {"window_start": "2005-09-21T01:15:00Z"}      any 5-minute window of BGL day 90 or later
  investigation    {"question": "Why is R24-M0 at risk?", "run_id": "eval-30d"}
  log_analysis     {"log": "data/samples/demo/1_warning_before_failure.log"}
  log_chat         {"log": "data/samples/demo/6_synthetic_server_cpu_rising.log",
                    "question": "My CPU crashes above 80%. Any early warnings?", "said": "My CPU crashes above 80%"}
  day1_batch       {"dataset": "openstack"}                      the old batch run; "bgl" takes minutes

The early-warning and investigation graphs need the database: docker compose up -d.
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from logpulse.agents import analyst, graph as day1
from logpulse.early_warning import store
from logpulse.early_warning.agents import RANK, Monitor, Tick
from logpulse.early_warning.model import load
from logpulse.investigate import agents as investigate

STUDIO_RUN = "studio"        # warnings raised from Studio go to this run, visible on the dashboard


@lru_cache(1)
def _connection():
    return store.open_connection()


@lru_cache(1)
def _monitor() -> Monitor:
    conn = _connection()
    store.migrate(conn)
    store.start_run(conn, STUDIO_RUN, "LangGraph Studio", speed=0)
    return Monitor(conn, STUDIO_RUN, load())


def early_warning():
    """Milestone 3: Log Reader -> Precursor -> Similarity -> Correlator -> Advisor -> Publisher."""
    return _monitor().graph


def investigation():
    """Milestone 3: Retriever -> (Correlator) -> (Web Researcher) -> Answerer <-> Skeptic."""
    return investigate.build(_connection())


class Workflow(Tick, investigate.Chat, total=False):
    """Both graphs' state: the early-warning keys and the investigation keys do not overlap."""


def full_workflow():
    """Milestone 3 end to end. Both graphs are subgraphs here, so Studio can expand them:

    early_warning (one 5-minute window) -> any Medium/High warning? -> pick_warning -> investigation
    """
    conn = _connection()

    def pick_warning(s: Workflow) -> dict:
        """Hand the riskiest new warning to the investigation, as the dashboard's Investigate button does."""
        w = min(s["warnings"], key=lambda w: (RANK[w["risk"]["level"]], -w["risk"]["lift"]))
        stored = store.open_warnings(conn, STUDIO_RUN).get(w["component"])
        return {"run_id": STUDIO_RUN, "warning_id": stored["id"] if stored else None,
                "question": s.get("question") or f"Why is {w['component']} at risk, has this happened before, and what should we do?"}

    g = StateGraph(Workflow)
    g.add_node("early_warning", _monitor().graph)
    g.add_node("pick_warning", pick_warning)
    g.add_node("investigation", investigate.build(conn))
    g.add_edge(START, "early_warning")
    g.add_conditional_edges("early_warning", lambda s: "pick_warning" if s.get("warnings") else END, ["pick_warning", END])
    g.add_edge("pick_warning", "investigation")
    g.add_edge("investigation", END)
    return g.compile()


def log_analysis():
    """Milestone 2: Detective <-> tools -> safety check -> Advisor <-> tools -> Skeptic."""
    return analyst.build(chat=False)


def log_chat():
    """Milestone 2: Assistant <-> tools -> Skeptic."""
    return analyst.build(chat=True)


def day1_batch():
    """Milestone 1-2, Day 1: Parser -> Detective, no LLM."""
    return day1.build()
