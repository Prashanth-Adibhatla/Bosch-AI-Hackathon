"""Parser for any format, user limits, tools and the agent loop. The LLM is replaced by a script."""
import json

import numpy as np
import pandas as pd
import pytest

from logpulse.advise import llm
from logpulse.agents import analyst
from logpulse.agents.tools import Toolbox, call
from logpulse.detect import forest
from logpulse.detect.threshold import check
from logpulse.eval.synthetic_logs import server
from logpulse.parse.anylog import BadInput, read


def box(minutes=117):
    return Toolbox(read(server(minutes), "shop.log"))


def run(b, **kw):
    out = list(analyst.stream(b, **kw))
    return out[:-1], out[-1]["final"]


def scripted(monkeypatch, turns):
    """Each turn is a list of (tool, args), or a function of the conversation that returns one."""
    seen = []

    def turn(system, talk, tools, allowed, prefer=None):
        seen.append((talk, allowed))
        t = turns[len(seen) - 1]
        t = t(talk) if callable(t) else t
        return {"raw": "reply", "calls": [{"name": n, "args": a, "id": None} for n, a in t], "model": "fake"}
    monkeypatch.setattr(llm, "turn", turn)
    return seen


def no_llm(*a, **k):
    raise llm.Unavailable("overloaded")


def test_parser_reads_text_json_and_csv():
    t = read("2026-12-08 10:00:01 ERROR [db] Connection pool 5 exhausted\n" + "".join(f"2026-12-08 10:0{i}:01 INFO [web-01] cpu={40 + i}%\n" for i in range(1, 5)), "a.log")
    assert t.events.component.iloc[0] == "db" and t.events.message.iloc[0] == "Connection pool 5 exhausted" and t.events.is_error.sum() == 1
    assert t.metrics.metric.unique().tolist() == ["cpu_percent"] and t.metrics.value.tolist() == [41, 42, 43, 44]
    j = read("\n".join(json.dumps({"timestamp": f"2026-12-08T10:0{i}:00Z", "level": "warn", "service": "pay", "message": "slow", "cpu_percent": 50 + i}) for i in range(4)), "a.json")
    assert j.kind == "json" and set(j.events.component) == {"pay"} and set(j.events.level) == {"WARNING"} and len(j.metrics) == 4
    c = read("timestamp,cpu\n" + "\n".join(f"2026-12-08 10:0{i}:00,{i}" for i in range(4)), "a.csv")
    assert c.kind == "csv" and c.metrics.metric.unique().tolist() == ["cpu_percent"]
    with pytest.raises(BadInput):
        read("hello\nworld", "a.txt")


def test_limit_warns_before_the_crossing_and_never_uses_later_values():
    at = pd.date_range("2026-01-01", periods=60, freq="1min", tz="UTC")
    rising = pd.Series(np.r_[np.full(20, 50.0), 50 + np.arange(40.0)], at)
    full = check(rising, 80)
    assert full["state"] == "limit crossed" and full["minutes_of_warning"] > 3
    cut = check(rising[:45], 80)
    assert cut["state"] == "early warning" and cut["first_warning_at"] == full["first_warning_at"] and cut["minutes_until_limit"] > 0
    spike = pd.Series(np.full(60, 50.0), at)
    spike.iloc[30] = 78
    assert check(spike, 80)["state"] == "ok"
    assert check(-rising, -80, above=False)["first_crossed_at"] == full["first_crossed_at"]


def test_limit_tool_decides_the_level():
    b = box()
    assert call(b, "check_limit", {"metric": "CPU", "limit": 80})["results"][0]["component"] == "web-01"
    assert b.level == "Suspicious"
    call(b, "check_limit", {"metric": "cpu", "limit": 60})
    assert b.level == "Critical" and len(b.limits) == 1                 # the new limit replaces the old one
    b.forget_limit(next(iter(b.limits)))
    assert b.level == "Normal"
    assert "Available" in call(b, "check_limit", {"metric": "voltage", "limit": 1})["error"]
    assert "error" in call(b, "check_limit", {"metric": "cpu"}) and "error" in call(b, "drop_tables", {})


def test_statistical_check_and_new_messages_on_other_formats():
    b = box(150)
    found = call(b, "detect_anomalies", {})
    real = [a for a in found["anomalies"] if a["level"] != "Normal"]
    assert real and all(a["first_component"] == "web-01" for a in real) and b.level == "Critical"
    assert [a["kind"] for a in found["anomalies"] if a["first_component"] == "web-02"] == ["slow_responses"]       # one short spike, listed as Normal
    new = call(b, "find_new_messages", {})
    assert "worker queue" in new["new_messages"][0]["message"]
    assert call(b, "find_similar_incidents", {"anomaly_id": "A1"})["error"]


def test_agents_fall_back_to_the_fixed_plan(monkeypatch):
    monkeypatch.setattr(llm, "turn", no_llm)
    steps, r = run(box(), question="my cpu will crash if it goes beyond 80%, any early warnings?")
    assert r["off"] and r["level"] == "Suspicious" and "web-01" in r["claims"][0]["text"] and not r["dropped"]
    steps, r = run(box(150))
    assert r["level"] == "Critical" and {"detect_anomalies", "find_new_messages", "suggest_actions"} <= {s.get("tool") for s in steps}


def test_agent_loop_safety_check_and_skeptic(monkeypatch):
    claim = lambda text, i, kind="what_happened": {"kind": kind, "text": text, "citations": [i]}
    seen = scripted(monkeypatch, [
        [("get_metric_trend", {"metric": "cpu", "why": "look"}), ("check_limit", {"metric": "cpu", "limit": 55, "why": "guess"})],
        [("hand_over", {"why": "done"})],                                          # skipped the detection tools
        [("submit_answer", {"claims": [claim("web-01 is one of 3 components.", "E1"), claim("CPU reached 99.9%.", "E2")]})],
        [("submit_answer", {"claims": [claim("CPU on web-01 is rising.", "E2")]})],
    ])
    b = box()
    steps, r = run(b)
    assert not b.limits                                                              # an invented limit is refused
    assert "did not give" in seen[1][0][-1]["results"][1]["response"]["error"]
    assert {"detect_anomalies", "find_new_messages"} == {s["tool"] for s in steps if s["agent"] == "Safety check"}
    assert seen[3][1] == ["submit_answer"] and "99.9" in seen[3][0][-1]["results"][0]["response"]["rejected"][0]["reason"]
    assert [c["text"] for c in r["claims"]][:2] == ["web-01 is one of 3 components.", "CPU on web-01 is rising."] and not r["dropped"]


def test_limits_are_converted_to_the_unit_of_the_metric(monkeypatch):
    ask = "Users complain if response time goes over 0.4 seconds"
    scripted(monkeypatch, [[("check_limit", {"metric": "response_time", "limit": 0.4, "why": "x"})], [("submit_answer", {"claims": [{"kind": "answer", "text": "ok", "citations": ["E2"]}]})]])
    b = box()
    _, r = run(b, question=ask)
    assert [x["limit"] for x in b.limits.values()] == [400]
    monkeypatch.setattr(llm, "turn", no_llm)
    b = box()
    run(b, question=ask)
    assert [x["limit"] for x in b.limits.values()] == [400]


def test_no_level_before_detection_ran(monkeypatch):
    scripted(monkeypatch, [[("submit_answer", {"claims": [{"kind": "answer", "text": "ok", "citations": ["E1"]}]})]])
    assert run(box(150), question="hello")[1]["level"] is None


def test_agent_cannot_loop_forever(monkeypatch):
    scripted(monkeypatch, [[("get_overview", {"why": "again"})]] * 40)
    _, r = run(box(), question="hi")
    assert r["claims"] == []


def test_forest_features_count_messages_per_window():
    ev = pd.DataFrame({"ts": pd.to_datetime(["2005-06-03 00:01", "2005-06-03 00:02", "2005-06-03 00:07"], utc=True), "node_group": "A", "template_id": ["E1", "E9", "E1"], "is_error": [True, False, False]})
    rows, X = forest.features(ev, ["E1", "E2"])
    assert len(rows) == 2 and X.tolist() == [[2, 1, 2, 1, 0], [1, 0, 1, 1, 0]]
    assert [forest.level(x) for x in (0.1, 0.3, 0.5)] == ["Normal", "Suspicious", "Critical"]
