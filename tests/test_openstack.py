"""OpenStack and service checks on made-up logs: stuck machines, traffic drops, slow responses, routine messages."""
import uuid

import numpy as np
import pandas as pd
import pytest

from logpulse.advise import llm
from logpulse.advise.checks import verify
from logpulse.agents import analyst
from logpulse.agents.tools import Toolbox, call
from logpulse.detect.service import response_times, slow_periods, traffic_drops
from logpulse.detect.stuck import stuck
from logpulse.parse.anylog import read

T0 = pd.Timestamp("2017-05-14 10:00", tz="UTC")
at = lambda s: T0 + pd.Timedelta(seconds=s)
vm = lambda k: str(uuid.uuid5(uuid.NAMESPACE_DNS, f"vm{k}"))


def line(s, message, service="nova-compute", level="INFO", ctx="[req-11111111-2222-3333-4444-555555555555 a b - - -]"):
    return s, f"{service}.log.1.2017-05-14_10:00:00 {at(s):%Y-%m-%d %H:%M:%S.%f}"[:-3] + f" 2931 {level} nova.x {ctx} {message}"


def cloud(took=(), n=15, extra=()) -> str:
    """`n` healthy starts of 13 s, one a minute, then machines that need `took` seconds (None: never finished)."""
    rows = list(extra)
    for k, t in enumerate([13] * n + list(took)):
        rows.append(line(60 * k, f"[instance: {vm(k)}] Creating image"))
        if t is not None:
            rows += [line(60 * k + t, f"[instance: {vm(k)}] VM Started (Lifecycle Event)"), line(60 * k + t + 5, f"[instance: {vm(k)}] Took {t + 5:.2f} seconds to spawn the instance on the hypervisor.")]
    rows.append(line(60 * (n + len(took)), "image 1 at (/var/x/y): checking"))
    return "\n".join(x for _, x in sorted(rows)) + "\n"


def box(text):
    return Toolbox(read(text, "x.log"))


def requests(ms, per_minute=10):
    """Response times: one list entry per minute."""
    return pd.Series({at(60 * m + k * 60 / per_minute): float(v) + k % 3 for m, v in enumerate(ms) for k in range(per_minute)})


NO_ERRORS = pd.Series([], dtype="datetime64[us, UTC]")


# ---------- stuck machines ----------
def test_stuck_and_never_finished_machines():
    b = box(cloud([30, 14, None]))
    r = call(b, "find_stuck_operations", {})
    assert [x["vm"] for x in r["operations"]] == [vm(15), vm(17)] and b.level == "Suspicious"
    slow, never = r["operations"]
    assert slow["limit_seconds"] == 16.25 and slow["start_took_seconds"] == 30 and slow["seconds_from_alarm_to_spawn_finished"] == 18.75
    assert never["start_took_seconds"] == "not finished" and never["seconds_from_alarm_to_spawn_finished"] is None
    assert "VM start is stuck" in [a["problem"] for a in call(b, "suggest_actions", {})["actions"]]


def test_too_little_history_is_not_called_healthy():
    b = box(cloud([60], n=5))
    r = call(b, "find_stuck_operations", {})
    assert r["status"] == "not enough history" and r["stuck"] is None and b.level == "Normal"


def test_a_machine_still_within_its_limit_at_the_end_is_not_stuck():
    start = pd.Series([at(60 * k) for k in range(16)], [vm(k) for k in range(16)])
    end = start[:15] + pd.Timedelta("13s")
    assert stuck(start, end, at(900 + 16))[0] == []
    assert [x["id"] for x in stuck(start, end, at(900 + 17))[0]] == [vm(15)]


def test_stuck_tool_is_only_for_openstack():
    b = box("".join(f"2026-12-08 10:0{i}:01 INFO [web] ok\n" for i in range(5)))
    assert "error" in call(b, "find_stuck_operations", {})
    assert "find_stuck_operations" not in analyst.tools_for("Assistant", {"log": analyst.register(b)}) and "find_stuck_operations" in analyst.tools_for("Detective", {"log": analyst.register(box(cloud()))})


# ---------- traffic ----------
def lines_per_minute(counts):
    return pd.Series([at(60 * m + s * 60 / n) for m, n in enumerate(counts) for s in range(n)])


def test_traffic_drop_is_known_after_three_low_minutes():
    ts = lines_per_minute([20] * 15 + [0] * 5 + [20] * 5)
    d, = traffic_drops(ts, T0, at(25 * 60))
    assert (d["start"], d["known_at"], d["end"], d["recovered"]) == (at(15 * 60), at(18 * 60), at(20 * 60), True)
    assert traffic_drops(lines_per_minute([20] * 15 + [0, 0] + [20] * 5), T0, at(22 * 60)) == []     # two minutes are not enough
    assert traffic_drops(lines_per_minute([5] * 15 + [0] * 5), T0, at(20 * 60)) == []                # too quiet to judge


def test_no_traffic_drop_at_the_end_of_a_log():
    ts = lines_per_minute([20] * 15)
    assert traffic_drops(ts, T0, ts.max()) == []
    assert traffic_drops(ts, T0, at(17 * 60 + 59)) == []             # the third low minute is not over yet


def test_traffic_drop_without_lines_works_in_every_tool():
    api = [line(60 * m + 5 * k, "GET ok", "nova-api") for m in range(15) for k in range(12)]
    b = box(cloud([13] * 8, extra=api))
    a, = [a for a in call(b, "detect_anomalies", {})["anomalies"] if a["kind"] == "traffic_drop"]
    assert b.level == "Critical" and a["first_component"] == "nova-api" and a["main_messages"] == [] and "almost stopped" in a["why"]
    assert "almost stopped" in call(b, "explain_anomaly", {"anomaly_id": a["id"]})["reason"] and "note" in call(b, "compare_components", {"anomaly_id": a["id"]})
    assert "almost stopped" in call(b, "suggest_actions", {})["actions"][0]["problem"]


# ---------- response times ----------
def test_real_slow_period_and_short_spike():
    v = requests([100] * 20 + [500] + [100] * 10 + [500, 100, 500] + [100] * 5)
    spike, real = slow_periods(response_times(v, at(40 * 60)), NO_ERRORS)
    assert not spike["real"] and spike["start"] == at(20 * 60)
    assert real["real"] and real["start"] == at(31 * 60) and real["known_at"] == at(34 * 60)
    with_error, _ = slow_periods(response_times(v, at(40 * 60)), pd.Series([at(20 * 60 + 5)]))
    assert with_error["real"] and with_error["known_at"] == at(21 * 60)


def test_one_value_a_minute_is_enough_if_the_log_is_like_that():
    assert len(slow_periods(response_times(requests([100] * 20 + [500] * 3, per_minute=1), at(23 * 60)), NO_ERRORS)) == 1
    few = requests([100] * 23)
    few = pd.concat([few[few.index < at(20 * 60)], pd.Series(500.0, [at(20 * 60 + 5), at(21 * 60 + 5)])])        # busy log, two lonely requests
    assert slow_periods(response_times(few, at(23 * 60)), NO_ERRORS) == []


def shop(minutes, extra=()):
    rows = [(m * 60 + k * 10, "INFO", f"page {k} served") for m in range(minutes) for k in range(4)] + list(extra)
    return "".join(f"{at(s):%Y-%m-%d %H:%M:%S} {level} [web-01] {text}\n" for s, level, text in sorted(rows))


def test_more_lines_without_errors_stay_normal():
    crowd = [(30 * 60 + k * 0.5, "INFO", f"page {k} served") for k in range(100)]
    b = box(shop(60, crowd))
    a, = call(b, "detect_anomalies", {})["anomalies"]
    assert a["kind"] == "busy" and a["level"] == "Normal" and "busy, but healthy" in a["why"] and b.level == "Normal"
    b = box(shop(60, [(s, "ERROR", text) for s, _, text in crowd]))
    assert call(b, "detect_anomalies", {})["anomalies"][0]["kind"] == "errors" and b.level == "Critical"


# ---------- no look ahead ----------
@pytest.mark.parametrize("cut", [16 * 60 + 20, 18 * 60, 20 * 60])
def test_later_lines_do_not_change_earlier_alarms(cut):
    end = at(25 * 60)
    ops = pd.Series([at(60 * k) for k in range(20)], [vm(k) for k in range(20)])
    done = ops + pd.to_timedelta([13] * 15 + [30, 13, 40, 13, 13], unit="s")
    alarms = lambda e: [(x["id"], x["alarm"], x["limit_s"]) for x in stuck(ops[ops <= e], done[done <= e], e)[0]]
    assert alarms(at(cut)) == [x for x in alarms(end) if x[1] <= at(cut)] and alarms(end)

    ts = lines_per_minute([20] * 13 + [0] * 4 + [20] * 8)
    drops = lambda e: [(d["start"], d["known_at"], d["usual"]) for d in traffic_drops(ts[ts <= e], T0, e)]
    assert drops(at(cut)) == [d for d in drops(end) if d[1] <= at(cut)] and drops(end)

    cut, end = cut + 11 * 60, at(40 * 60)                            # this check needs 20 minutes of history
    v = requests(list(100 + np.arange(22)) + [500, 100, 100, 100, 600, 600, 600] + [100] * 8)
    real = lambda e: [(p["start"], p["known_at"]) for p in slow_periods(response_times(v[v.index <= e], e), NO_ERRORS) if p["real"]]
    assert real(at(cut)) == [p for p in real(end) if p[1] <= at(cut)] and real(end)


# ---------- parser ----------
def test_ids_are_kept_and_searchable():
    text = cloud(extra=[line(7, '10.0.0.1 "GET /v2/x/servers/detail HTTP/1.1" status: 503 len: 10 time: 0.25', "nova-api", ctx="[req-aaaaaaaa-2222-3333-4444-555555555555 a b - - -]")])
    b = box(text)
    assert call(b, "search_logs", {"text": vm(3)})["matching_lines"] == 3
    hit = call(b, "search_logs", {"text": "req-aaaaaaaa"})
    assert hit["matching_lines"] == 1 and hit["lines"][0]["request_id"].startswith("req-aaaaaaaa")
    assert b.service_health().http_5xx["nova-api"] == 1
    other = read("2026-12-08 10:00:01 INFO [web] ok\n", "x.log").events
    assert set(other.columns) == {*b.log.events.columns} and other[["request_id", "instance_id", "http_status"]].isna().all(axis=None)
    assert box("2026-12-08 10:00:01 INFO [web] ok\n").service_health().lines.tolist() == [1]


def test_routine_openstack_messages_are_not_new():
    sync = line(800, "While synchronizing instance power states, found 1 instances in the database and 0 instances on the hypervisor.", level="WARNING")
    b = box(cloud(extra=[sync]))
    assert call(b, "find_new_messages", {})["new_message_types"] == 0 and b.level == "Normal"
    b = box(cloud(extra=[sync, line(810, "Disk quota of the hypervisor is exhausted", level="ERROR")]))
    new = call(b, "find_new_messages", {})
    assert [m["message"] for m in new["new_messages"]] == ["Disk quota of the hypervisor is exhausted"] and "routine" in new["meaning_of_new"] and b.level == "Suspicious"


def test_line_counts_add_up():
    trace = "\n".join(f"nova-api.log 2017-05-14 10:00:0{k}.000 1 ERROR nova.x Traceback {k}" for k in range(3))
    for text, want in ((cloud() + "\n\ngarbage\n" + trace + "\n", {"merged into the line above": 2, "blank": 2, "not readable": 1}),
                       ("hello\n2026-12-08 10:00:01 ERROR [db] boom\n  at line 3\n\n", {"read": 1, "merged into the line above": 1, "blank": 1, "not readable": 1}),
                       ("timestamp,cpu\n2026-12-08 10:00:00,1\n2026-12-08 10:01:00,2\nbad,3\n", {"header": 1, "read": 2, "not readable": 1}),
                       ("2026-12-08 10:00:01 ERROR [db] boom", {"total": 1, "read": 1})):
        n = read(text, "x").line_counts
        assert n["total"] == len(text.splitlines()) == sum(v for k, v in n.items() if k != "total") and want.items() <= n.items()


# ---------- agents ----------
def test_fixed_plan_reports_stuck_machines(monkeypatch):
    def off(*a, **k):
        raise llm.Unavailable("overloaded")
    monkeypatch.setattr(llm, "turn", off)
    *steps, last = analyst.stream(box(cloud([30])))
    r = last["final"]
    assert "find_stuck_operations" in {s.get("tool") for s in steps} and r["level"] == "Suspicious" and not r["dropped"]
    assert any(c["kind"] == "early_warning" and vm(15) in c["text"] for c in r["claims"])


def test_safety_check_runs_the_stuck_check(monkeypatch):
    def turn(system, talk, tools, allowed, prefer=None):
        end = "hand_over" if "hand_over" in allowed else "submit_answer"
        return {"raw": "r", "model": "fake", "calls": [{"name": end, "id": None, "args": {"why": "x"} if end == "hand_over" else {"claims": [{"kind": "answer", "text": "ok", "citations": ["E1"]}]}}]}
    monkeypatch.setattr(llm, "turn", turn)
    b = box(cloud([30]))
    steps = list(analyst.stream(b))
    assert "find_stuck_operations" in {s.get("tool") for s in steps if s.get("agent") == "Safety check"} and steps[-1]["final"]["level"] == "Suspicious"


def test_the_file_name_does_not_reach_the_llm():
    b = Toolbox(read(cloud(), "openstack_abnormal.log"))
    assert all("abnormal" not in analyst.brief({"log": analyst.register(b), "question": "?"}, a) for a in analyst.AGENTS)


def test_skeptic_knows_machine_ids():
    b = box(cloud([30]))
    i, _ = b.run("find_stuck_operations", {})
    claim = lambda text: {"kind": "early_warning", "text": text, "citations": [i]}
    kept, dropped = verify([claim(f"{vm(15)} got stuck."), claim(f"{vm(15)[:8]} got stuck."), claim(f"{vm(3)} got stuck."), claim(f"{vm(15)} took 31 seconds.")], b.evidence)
    assert len(kept) == 2 and len(dropped) == 2
