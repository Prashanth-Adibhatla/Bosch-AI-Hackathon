"""The live early-warning agents, wired with LangGraph. One graph run per closed 5-minute window.

    Log Reader -> Precursor -> Similarity -> Correlator -> Advisor -> Publisher
                     \\_______ no candidate ______________________________/

Log Reader   keeps the last 15 minutes of lines and 24 hours of system totals; builds feature rows
Precursor    scores every active midplane with the Random Forest; reads the chain of each candidate
Similarity   searches the pgvector chain library and turns the outcomes of similar chains into risk
Correlator   groups candidates of the same window: which midplanes, which came first, what they share
Advisor      picks actions from the rule table and writes the summary (no LLM: it runs every window)
Publisher    opens, updates and closes warnings in Postgres; records the window for the dashboard

Every decision here is made by code, so a warning is reproducible. The LLM agents (Milestone 3)
explain warnings on request; they never raise them.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from logpulse.advise.rules import suggest

from . import chains, features, risk, store
from .config import EVENTS, HISTORY, LAGS, NEIGHBOURS, QUIET, WINDOW
from .embed import embed
from .model import Predictor

RANK = {"High": 0, "Medium": 1, "Low": 2}


class Tick(TypedDict, total=False):
    """Plain data only, so LangGraph Studio can save it. The lines and feature rows live in the Monitor."""
    window_start: datetime      # start of the window that just closed (a pd.Timestamp, typed as its base class for Studio)
    lines: int                  # log lines in that window
    candidates: list[dict]      # rows at or above the watch threshold, with chains
    assessed: list[dict]        # candidates with risk
    warnings: list[dict]        # Medium and High, with evidence and actions, ready to publish


class Monitor:
    """Holds what must survive from one window to the next, and runs the graph for each window."""

    def __init__(self, conn, run_id: str, predictor: Predictor):
        self.conn, self.run_id, self.predictor = conn, run_id, predictor
        self.recent = pd.DataFrame(columns=features.COLUMNS)
        self.totals = pd.DataFrame(columns=["lines", "errors", "active"], dtype="float32")
        self.pending: dict[pd.Timestamp, pd.DataFrame] = {}     # lines handed in by tick(), per window
        self.current = self.recent                               # lines of the window being processed
        self.rows: features.Rows | None = None                   # its feature rows
        self.last: pd.Timestamp | None = None                    # start of the last processed window
        self.graph = build(self)

    def warm(self, events: pd.DataFrame) -> None:
        """Feed history (the day before the replay) without raising warnings."""
        self.totals = features.window_totals(events).tail(int(HISTORY / WINDOW))
        start = events.ts.max().floor(WINDOW) - (LAGS - 1) * WINDOW
        self.recent = events[events.ts >= start]

    def tick(self, window_start: pd.Timestamp, events: pd.DataFrame) -> Tick:
        self.pending[window_start] = events
        return self.graph.invoke({"window_start": window_start})

    def lines_of(self, window_start: pd.Timestamp) -> pd.DataFrame:
        """The window's lines: handed in by tick(), or read from the parsed log (LangGraph Studio sends
        only a time). A jump in time first loads the day before, as a replay would."""
        if window_start in self.pending:
            return self.pending.pop(window_start)
        if self.last is None or window_start - self.last != WINDOW:
            filters = [("ts", ">=", window_start - HISTORY), ("ts", "<", window_start)]
            history = pd.read_parquet(EVENTS, columns=features.COLUMNS, filters=filters)
            self.warm(history[~history.is_continuation])
        ev = pd.read_parquet(EVENTS, columns=features.COLUMNS, filters=[("ts", ">=", window_start), ("ts", "<", window_start + WINDOW)])
        return ev[~ev.is_continuation].reset_index(drop=True)


def build(m: Monitor):
    def log_reader(s: Tick) -> dict:
        start = pd.Timestamp(s["window_start"]).floor(WINDOW)
        start = start.tz_localize("UTC") if start.tz is None else start
        ev = m.lines_of(start)
        m.recent = pd.concat([m.recent[m.recent.ts >= start - (LAGS - 1) * WINDOW], ev], ignore_index=True)
        now = features.window_totals(ev) if len(ev) else pd.DataFrame({"lines": [0.0], "errors": [0.0], "active": [0.0]}, index=[start])
        m.totals = pd.concat([m.totals[m.totals.index > start - HISTORY], now])
        rows = features.build(m.recent, m.predictor.templates, m.totals) if len(ev) else None
        m.current, m.last = ev, start
        m.rows = rows.latest() if rows is not None and len(rows) else None
        return {"window_start": start, "lines": len(ev)}

    def precursor(s: Tick) -> dict:
        return {"candidates": m.predictor.candidates(m.rows) if m.rows is not None else []}

    def similarity(s: Tick) -> dict:
        found = s["candidates"]
        vectors = embed([chains.describe(c["chain"]) for c in found])
        known_by = s["window_start"] + WINDOW
        out = []
        for c, v in zip(found, vectors):
            near = store.similar(m.conn, v, known_by, NEIGHBOURS)
            out.append(c | {"risk": risk.assess(c["model_probability"], near, m.predictor.base_rate)})
        return {"assessed": out}

    def correlator(s: Tick) -> dict:
        alarming = sorted((a for a in s["assessed"] if a["risk"]["level"] != "Low"), key=lambda a: (RANK[a["risk"]["level"]], -a["risk"]["probability"]))
        if not alarming:
            return {"warnings": []}
        open_now = store.open_warnings(m.conn, m.run_id)
        shared = Counter(msg for a in alarming for msg in set(chains.messages(a["chain"])))
        common = [msg for msg, n in shared.most_common(3) if n > 1]
        first = min(open_now.values(), key=lambda w: w["opened_at"])["component"] if open_now else alarming[0]["component"]
        group = {"midplanes_at_risk": [a["component"] for a in alarming], "earlier_open_warnings": sorted(open_now),
                 "first_to_warn": first, "shared_messages": common,
                 "scope": "system-wide" if len(alarming) + len(open_now) >= 5 else "local"}
        return {"warnings": [a | {"correlation": group} for a in alarming]}

    def advisor(s: Tick) -> dict:
        out = []
        for w in s["warnings"]:
            r = w["risk"]
            actions = suggest(chains.messages(w["chain"]), bgl=True)
            last = next((st for st in reversed(w["chain"]["steps"]) if st["events"]), None)
            signs = "; ".join(e["message"] for e in last["events"][:2]) if last else "a change in system activity"
            past = (f"{r['similar_failed']} of {r['similar']} similar past chains were followed by a failure"
                    if r["similar"] else "no similar past chain (a new pattern)")
            out.append(w | {"actions": actions, "summary": (
                f"{r['level']} risk on {w['component']}: failure within the hour is {r['lift']} times the usual rate "
                f"({r['probability']:.1%} against {r['usual_rate']:.1%}). Latest signs: {signs}. {past.capitalize()}."
                + (f" {len(w['correlation']['midplanes_at_risk'])} midplanes at risk in this window." if len(w["correlation"]["midplanes_at_risk"]) > 1 else ""))})
        return {"warnings": out}

    def publisher(s: Tick) -> dict:
        now = s["window_start"] + WINDOW
        open_now = store.open_warnings(m.conn, m.run_id)
        for w in s.get("warnings", []):
            old = open_now.get(w["component"])
            keep_level = old and RANK[old["level"]] < RANK[w["risk"]["level"]]          # a warning never drops level while open
            store.save_warning(m.conn, m.run_id, {
                "id": old["id"] if old else None, "component": w["component"],
                "level": old["level"] if keep_level else w["risk"]["level"],
                "opened_at": old["opened_at"] if old else now, "updated_at": now,
                "probability": max(w["risk"]["probability"], old["probability"]) if old else w["risk"]["probability"],
                "lift": max(w["risk"]["lift"], old["lift"]) if old else w["risk"]["lift"],
                "evidence": {"score": w["score"], "chain": w["chain"], "risk": w["risk"], "correlation": w["correlation"]},
                "actions": w["actions"], "summary": w["summary"], "written_by": "rules"})
        store.close_warnings(m.conn, m.run_id, now - QUIET, now)
        ev = m.current
        levels = [w["risk"]["level"] for w in s.get("warnings", [])]
        store.record_window(m.conn, m.run_id, {
            "window_start": s["window_start"], "clock": now, "lines": len(ev), "errors": int(ev.is_error.sum()) if len(ev) else 0,
            "active": int(ev.node_group.nunique()) if len(ev) else 0, "candidates": len(s.get("candidates", [])),
            "top_risk": min(levels, key=RANK.get) if levels else None})
        return {}

    g = StateGraph(Tick)
    for name, node in [("log_reader", log_reader), ("precursor", precursor), ("similarity", similarity),
                       ("correlator", correlator), ("advisor", advisor), ("publisher", publisher)]:
        g.add_node(name, node)
    g.add_edge(START, "log_reader")
    g.add_edge("log_reader", "precursor")
    g.add_conditional_edges("precursor", lambda s: "similarity" if s["candidates"] else "publisher", ["similarity", "publisher"])
    g.add_edge("similarity", "correlator")
    g.add_edge("correlator", "advisor")
    g.add_edge("advisor", "publisher")
    g.add_edge("publisher", END)
    return g.compile()
