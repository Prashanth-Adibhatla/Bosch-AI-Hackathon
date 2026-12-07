import pandas as pd
import pytest

from logpulse.agents.parser_agent import parser_node
from logpulse.eval.template_accuracy import grouping_accuracy
from logpulse.parse import bgl, openstack
from logpulse.parse.templates import TemplateExtractor, mask

NODE = "R02-M1-N0-C:J12-U11"
HEAD = f"- 1117838570 2005.06.03 {NODE} 2005-06-03-15.42.50.675872 {NODE}"


def test_bgl_normal_line():
    ev, lab = bgl.parse_line(f"{HEAD} RAS KERNEL INFO instruction cache parity error corrected")
    assert (ev["node"], ev["node_group"], ev["service"], ev["level"]) == (NODE, "R02-M1", "KERNEL", "INFO")
    assert ev["ts_us"] == 1117838570675872
    assert ev["message"] == "instruction cache parity error corrected"
    assert not ev["repaired"] and lab == {"is_alert": False, "alert_type": None}


def test_bgl_alert_label_stays_out_of_event():
    ev, lab = bgl.parse_line("KERNDTLB" + HEAD[1:] + " RAS KERNEL FATAL data TLB error interrupt")
    assert lab == {"is_alert": True, "alert_type": "KERNDTLB"}
    assert "KERNDTLB" not in map(str, ev.values())


@pytest.mark.parametrize("line, node, level, message, repaired", [
    (f"{HEAD} RAS KERNEL INFO ", NODE, "INFO", "", False),
    (f"{HEAD} RAS KERNEL FATAL", NODE, "FATAL", "", False),
    ("- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL Kill job 20251 timed out. Block freed.",
     "UNKNOWN", "FATAL", "Kill job 20251 timed out. Block freed.", True),
    ("- 1133447861 2005.12.01 - 2005-12-01-06.37.41.417709 time for a single instance of a ddr. RAS KERNEL INFO 0 calls",
     "UNKNOWN", "INFO", "0 calls", True),
    ("- 1119415930 2005.06.21 NULL 2005-06-21-21.52.10.214285 NULL NULL DISCOVERY ERROR x", "UNKNOWN", "ERROR", "x", False),
])
def test_bgl_odd_lines(line, node, level, message, repaired):
    ev, _ = bgl.parse_line(line)
    assert (ev["node"], ev["level"], ev["message"], ev["repaired"]) == (node, level, message, repaired)


def test_openstack_http_line_and_label():
    vm = "3edec1e4-9678-4a3a-a21b-a145a4ee5e61"
    line = ("nova-api.log.2017-05-14_21:27:04 2017-05-14 19:39:01.650 25746 INFO nova.osapi_compute.wsgi.server "
            f'[req-c26a7d54-55ab-412e-947f-421a2cb934fc a b - - -] 10.11.10.1 "GET /v2/x/servers/{vm} HTTP/1.1" '
            "status: 404 len: 1708 time: 0.2011580")
    ev, lab = openstack.parse_line(line, frozenset({vm}))
    assert (ev["service"], ev["http_status"], ev["response_time_s"]) == ("nova-api", 404, 0.201158)
    assert (ev["instance_id"], ev["error_code"], lab["is_alert"]) == (vm, "http=404", True)
    assert ev["endpoint"] == "/v2/x/servers/{id}"


def test_openstack_traceback_is_continuation():
    ev, _ = openstack.parse_line("nova-compute.log.1 2017-05-16 03:19:45.356 2931 ERROR oslo_service.periodic_task     task(self, context)")
    assert ev["is_continuation"] and ev["level"] == "ERROR"


def test_unparseable_line_is_reported_not_guessed():
    assert bgl.parse_line("garbage") is None and openstack.parse_line("") is None


def test_opposite_events_do_not_merge():
    t = TemplateExtractor(sim_th=0.9)
    vm = "[instance: 3edec1e4-9678-4a3a-a21b-a145a4ee5e61]"
    assert t.add(f"{vm} Instance spawned successfully.") != t.add(f"{vm} Instance destroyed successfully.")


def test_params_and_mask():
    t = TemplateExtractor()
    msg = "generating core.2275 at 10.0.0.1:80"
    tid = t.add(msg)
    assert mask(msg) == "generating core.<*> at <*>"
    assert t.params(msg, tid, t.texts()) == ["2275", "10.0.0.1:80"]


@pytest.mark.parametrize("dataset, minimum", [("bgl", 0.98), ("openstack", 0.98)])
def test_template_accuracy(dataset, minimum):
    assert grouping_accuracy(dataset)["accuracy"] >= minimum


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_agent_end_to_end(dataset, tmp_path):
    out = parser_node({"dataset": dataset, "sample": True, "out_dir": str(tmp_path)})
    ev = pd.read_parquet(out["events_df_path"])
    assert len(ev) == 2000 and out["parse_report"]["lines_failed"] == 0
    assert ev.ts.is_monotonic_increasing and ev.event_id.is_unique
    assert not {"label", "is_alert", "alert_type"} & set(ev.columns)
    assert not any("label" in str(v).lower() for v in out.values())


def test_correctable_and_uncorrectable_do_not_merge():
    t = TemplateExtractor(sim_th=0.75)
    ids = {t.add(f"capture first EDRAM {w} error address..0") for w in ("correctable", "uncorrectable", "parity")}
    assert len(ids) == 3 and not any(x.startswith("@") for x in t.texts().values())
