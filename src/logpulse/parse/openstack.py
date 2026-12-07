"""OpenStack Nova line format.

logfile date time pid level logger [request context] message

Timestamps carry no timezone; they are stored as if UTC. Traceback lines have no
request context and are flagged as continuations, so one exception is not counted
as dozens of errors.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

LINE_RE = re.compile(
    r"^(?P<file>\S+) (?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) (?P<pid>\d+) "
    r"(?P<level>[A-Z]+) (?P<logger>\S+)(?: (?P<ctx>\[(?:req-[^\]]*|-)\]))?(?: (?P<message>.*))?$",
    re.S,
)
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
UUID_RE = re.compile(_UUID)
INSTANCE_RE = re.compile(rf"(?:\[instance: |/servers/|for instance )({_UUID})")
HTTP_RE = re.compile(r'"(?P<method>[A-Z]+) (?P<path>\S+) HTTP/[\d.]+" status: (?P<status>\d+) len: \d+ time: (?P<time>[\d.]+)')
ID_RE = re.compile(rf"{_UUID}|\b[0-9a-f]{{32}}\b")
TOOK_RE = re.compile(r"Took ([\d.]+) seconds to (build|spawn|destroy|deallocate)")
RESOURCE_RE = re.compile(r"used_ram=(\d+)MB .*used_vcpus=(\d+)")


def parse_line(line: str, abnormal_instances: frozenset[str] = frozenset()) -> tuple[dict, dict] | None:
    m = LINE_RE.match(line)
    if not m:
        return None
    g = m.groupdict()
    message = g["message"] or ""
    ts = datetime.strptime(g["ts"], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    req = g["ctx"][1:-1].split(" ")[0] if g["ctx"] else None
    inst = INSTANCE_RE.search(message)
    http = HTTP_RE.search(message)
    took = TOOK_RE.search(message)
    res = RESOURCE_RE.search(message)
    status = int(http["status"]) if http else None
    service = g["file"].split(".log")[0]
    event = {
        "ts_us": round(ts.timestamp() * 1000) * 1000,
        "node": service,
        "node_group": service,
        "service": service,
        "logger": g["logger"],
        "level": g["level"],
        "message": message,
        "error_code": f"http={status}" if status and status >= 400 else None,
        "repaired": False,
        "is_continuation": g["ctx"] is None,
        "request_id": req if req and req != "-" else None,
        "instance_id": inst.group(1) if inst else None,
        "http_method": http["method"] if http else None,
        "endpoint": ID_RE.sub("{id}", http["path"].split("?")[0]) if http else None,
        "http_status": status,
        "response_time_s": float(http["time"]) if http else None,
        "operation": took.group(2) if took else None,
        "operation_s": float(took.group(1)) if took else None,
        "used_ram_mb": int(res.group(1)) if res else None,
        "used_vcpus": int(res.group(2)) if res else None,
    }
    alert = any(u in abnormal_instances for u in UUID_RE.findall(line))
    return event, {"is_alert": alert, "alert_type": "INJECTED_VM_ANOMALY" if alert else None}


def read_abnormal_instances(path) -> frozenset[str]:
    with open(path, encoding="utf-8") as f:
        return frozenset(UUID_RE.findall(f.read()))
