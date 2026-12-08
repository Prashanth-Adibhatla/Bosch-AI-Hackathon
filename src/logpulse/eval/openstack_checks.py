"""Results of the OpenStack checks, with the same code the agents use.

    python -m logpulse.eval.openstack_checks

There are only 4 labelled failures, all in one run, and the limits were set by hand on this same data, so
this is not an independent test. The API outage has no label.
"""
from __future__ import annotations

import pandas as pd

from logpulse.agents.tools import Toolbox
from logpulse.detect import stuck as rule
from logpulse.parse import openstack
from logpulse.parse.anylog import read
from logpulse.parse.pipeline import RAW, SAMPLES

FILES = {"Abnormal run": "openstack_abnormal.log", "Normal run 1": "openstack_normal1.log", "Normal run 2": "openstack_normal2.log"}
OUTAGE = "2017-05-17 06:25"


def text_of(path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def check(text: str) -> Toolbox:
    box = Toolbox(read(text, "log"))
    for tool in box.must_run:
        box.run(tool, {})
    return box


def vm_table(box: Toolbox, failed: frozenset[str]) -> pd.DataFrame:
    return pd.DataFrame([{"VM": x["id"][:8], "Creating image": f"{x['start']:%H:%M:%S}", "Alarm": f"{x['alarm']:%H:%M:%S}", "Limit s": round(x["limit_s"], 1), "Start took s": x["took_s"] and round(x["took_s"], 1),
                          "Spawn finished": f"{x['spawned']:%H:%M:%S}" if x["spawned"] is not None else None,
                          "Alarm before spawn finished, s": x["spawned"] is not None and round((x["spawned"] - x["alarm"]).total_seconds()), "Labelled failure": x["id"] in failed} for x in box.stuck])


def main():
    failed = openstack.read_abnormal_instances(RAW / "openstack/anomaly_labels.txt")
    texts = {k: text_of(RAW / "openstack" / f) for k, f in FILES.items()}
    out = {}
    for name, text in texts.items():
        box = check(text)
        count = lambda kind, real=True: sum(a["kind"] == kind and (a["level"] != "Normal") == real for a in box.anomalies.values())
        hits = {x["id"] for x in box.stuck}
        out[name] = {"hours": round((box.log.end - box.log.start).total_seconds() / 3600, 1), "VM starts checked": box.find_stuck_operations()["checked"], "stuck VMs": len(hits), "of them labelled failures": len(hits & failed),
                     "labelled failures": sum(v in text for v in failed), "traffic drops": count("traffic_drop"), "slow responses, real": count("slow_responses"), "slow responses, short spike": count("slow_responses", False),
                     "error spikes": count("errors"), "busy but healthy": count("busy", False), "level": box.level}
    print("Each run on its own\n" + pd.DataFrame(out).to_string())

    lines = texts["Normal run 2"].split("\n")
    when = [m["ts"] if (m := openstack.LINE_RE.match(x)) else "" for x in lines]
    rows = []
    for a in pd.date_range(min(t for t in when if t), OUTAGE, freq="2h"):
        b = min(a + pd.Timedelta("2h"), pd.Timestamp(OUTAGE))
        box = check("\n".join(x for t, x in zip(when, lines) if str(a) <= t < str(b)))
        rows.append({"from": f"{a:%d %b %H:%M}", "to": f"{b:%H:%M}", "level": box.level, "why": "; ".join(f["why"] for f in box.findings)})
    print(f"\nNormal run 2 before the outage, in 2-hour pieces: {sum(r['level'] != 'Normal' for r in rows)} of {len(rows)} are not Normal\n" + pd.DataFrame(rows).to_string(index=False))

    for name in ("8_openstack_slow_vms", "9_openstack_api_outage"):
        box = check(text_of(SAMPLES / f"demo/{name}.log"))
        print(f"\nDemo log {name}: {box.level}")
        for a in box.anomalies.values():
            print(f"  {a['id']} {a['level']}, known at {a['known_at'] or a['end']:%H:%M}: {a['why']}")
        if box.stuck:
            print(vm_table(box, failed).to_string(index=False))

    box = check(texts["Abnormal run"])
    ev = box.log.events
    first = lambda text: ev[ev.message.str.contains(text, regex=False)].drop_duplicates("instance_id").set_index("instance_id").ts
    for ratio in (1.2, 1.25, 1.5):
        hits = {x["id"] for x in rule.stuck(first("Creating image"), first("VM Started"), box.log.end, ratio=ratio)[0]}
        print(f"\nStuck VMs with ratio {ratio}: {len(hits)} alarms, {len(hits & failed)} of {len(failed)} labelled failures", end="")
    print()


if __name__ == "__main__":
    main()
