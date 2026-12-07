"""Advisor agent: similar past incidents -> risk -> explanation -> Skeptic check (LangGraph).

    python -m logpulse.advise.agent A-0500
    python -m logpulse.advise.agent A-0500 --question "Has this happened before?"
    python -m logpulse.advise.agent --question "Which incidents had memory errors?"
    add --no-llm for the rule-based text only, --json for the full result
"""
from __future__ import annotations

import argparse
import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import store
from .checks import incident_evidence, past_evidence, verify
from .llm import MODEL, Unavailable, write_claims
from .risk import assess


class State(TypedDict, total=False):
    incident_id: str | None
    question: str | None
    use_llm: bool
    neighbours: list[dict]
    risk: dict | None
    evidence: dict[str, str]
    claims: list[dict]
    written_by: str
    verified_claims: list[dict]
    dropped_claims: list[dict]


def retrieve(s: State) -> dict:
    history, col = store.load_history(), store.collection()
    if not s.get("incident_id"):
        near = store.similar(col, s["question"], k=5)
        return {"neighbours": near, "risk": None, "evidence": past_evidence(near, history)}
    if s["incident_id"] not in history:
        raise SystemExit(f"No incident {s['incident_id']}. Known IDs: {min(history)} to {max(history)}")
    incident = history[s["incident_id"]]["incident"]          # its own outcome is never read here
    now = store.epoch(incident["first_signal_at"])
    known = store.past(col, now)
    near = store.similar(col, store.describe(incident), now) if sum(known.values()) else []
    risk = assess(near, known)
    return {"neighbours": near, "risk": risk, "evidence": incident_evidence(incident, near, risk, history)}


def rule_claims(s: State) -> list[dict]:
    """The same kind of claims, filled in by code. Used when no LLM is available."""
    ev, out = s["evidence"], []
    add = lambda kind, text, *ids: out.append({"kind": kind, "text": text, "citations": list(ids)})
    if s.get("incident_id"):
        m, r = json.loads(ev["M1"]), s["risk"]
        add("what_happened", f"{m['first_component']} raised the alarm ({', '.join(m['detectors_fired'])}) with {m['error_lines']} "
            f"error lines on {m['n_components']} component(s).", "M1")
        if "L1" in ev:
            add("what_happened", f"Key log line: {ev['L1']}", "L1")
        if r["similar"]:
            add("risk", f"{r['level']} risk. Of {r['similar']} similar past incidents, {r['similar_already_failing']} were already failing, "
                f"{r['similar_failure_within_hour']} failed within the hour and {r['similar_no_failure']} had no failure.", "R1")
        else:
            add("risk", f"Risk unknown: {r['reason']}.", "R1")
    for i in [k for k in ev if k[0] == "P"][:1 if s.get("incident_id") else 5]:
        p = json.loads(ev[i])
        add("past", f"Similar: {p['anomaly_id']} on {p['component']}, similarity {p['similarity']}, outcome {p['outcome']}: {p['line']}", i)
    for i in [k for k in ev if k[0] == "N"]:
        n = json.loads(ev[i])
        add("next_step", f"{n['problem']}: {n['action']}", i)
    return out


def advise(s: State) -> dict:
    if not s.get("use_llm", True):
        return {"claims": rule_claims(s), "written_by": "rules"}
    try:
        return {"claims": write_claims(s["evidence"], s.get("question")), "written_by": MODEL}
    except Unavailable as e:
        return {"claims": rule_claims(s), "written_by": f"rules (LLM not used: {e})"}


def skeptic(s: State) -> dict:
    kept, dropped = verify(s["claims"], s["evidence"])
    return {"verified_claims": kept, "dropped_claims": dropped}


def build():
    g = StateGraph(State)
    for name, fn in (("retrieve", retrieve), ("advise", advise), ("skeptic", skeptic)):
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "advise")
    g.add_edge("advise", "skeptic")
    g.add_edge("skeptic", END)
    return g.compile()


def ask(incident_id: str | None = None, question: str | None = None, use_llm: bool = True) -> dict:
    """Entry point for the dashboard."""
    if not incident_id and not question:
        raise ValueError("give an incident ID, a question, or both")
    return build().invoke({"incident_id": incident_id, "question": question, "use_llm": use_llm})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("incident", nargs="?")
    ap.add_argument("--question")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not a.incident and not a.question:
        ap.error("give an incident ID, a --question, or both")
    r = ask(a.incident, a.question, not a.no_llm)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    if r["risk"]:
        print(f"Risk: {r['risk']['level']}")
    for c in r["verified_claims"]:
        print(f"- [{c['kind']}] {c['text']}  ({', '.join(c['citations'])})")
    if not r["verified_claims"]:
        print("Not enough evidence for an answer.")
    print(f"\n{len(r['verified_claims'])} of {len(r['claims'])} claims passed the evidence check. Written by: {r['written_by']}")
    for c in r["dropped_claims"]:
        print(f"  dropped: {c['text']}  ({c['reason']})")
    print("\nEvidence cited:")
    for i in dict.fromkeys(i for c in r["verified_claims"] for i in c["citations"]):
        print(f"  {i}: {r['evidence'][i]}")


if __name__ == "__main__":
    main()
