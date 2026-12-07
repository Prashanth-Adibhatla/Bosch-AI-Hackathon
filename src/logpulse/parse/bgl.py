"""Blue Gene/L line format.

label epoch date node timestamp node_repeat type component level message

Quirks in the full file: ~34k lines have no message, 306 lines drop the repeated
node, and 18 have garbage (spaces, binary) where it should be. Local time is US
Pacific and crosses a daylight-saving change, so time comes from the epoch column
plus the microseconds of the local timestamp.
"""
from __future__ import annotations

import re

LINE_RE = re.compile(
    r"^(?P<label>\S+) (?P<epoch>\d+) \S+ (?P<node>\S+) "
    r"\d{4}-\d\d-\d\d-\d\d\.\d\d\.\d\d\.(?P<us>\d{6}) "
    r"(?:(?P<node2>.*?) )?(?:RAS|NULL) (?P<component>[A-Z_]+) "
    r"(?P<level>INFO|WARNING|ERROR|SEVERE|FATAL|FAILURE)(?: (?P<message>.*))?$",
    re.S,
)
MIDPLANE_RE = re.compile(r"^R\d\d(?:-M\d)?")
ERRNO_RE = re.compile(r"\berrno[=: ]+(\d+)")
_NO_NODE = {"-", "NULL", "UNKNOWN_LOCATION"}


def parse_line(line: str) -> tuple[dict, dict] | None:
    """Return (event, label) or None. The label never enters the event."""
    m = LINE_RE.match(line)
    if not m:
        return None
    g = m.groupdict()
    node = "UNKNOWN" if g["node"] in _NO_NODE else g["node"]
    mid = MIDPLANE_RE.match(node)
    message = g["message"] or ""
    err = ERRNO_RE.search(message)
    event = {
        "ts_us": int(g["epoch"]) * 1_000_000 + int(g["us"]),
        "node": node,
        "node_group": mid.group() if mid else "UNKNOWN",
        "service": g["component"],
        "logger": None,
        "level": g["level"],
        "message": message,
        "error_code": f"errno={err.group(1)}" if err else None,
        "repaired": g["node2"] != g["node"],
    }
    alert = g["label"] != "-"
    return event, {"is_alert": alert, "alert_type": g["label"] if alert else None}
