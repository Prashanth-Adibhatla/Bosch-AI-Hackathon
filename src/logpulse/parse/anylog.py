"""Agent 1, Parser: reads a log in almost any format.

Recognised: BGL, OpenStack Nova, JSON lines, CSV with a time column, and plain text lines that
start with a timestamp. Numbers such as "cpu=72%" or "response time 310 ms" become metrics, so a
user can set limits on them. Labels in BGL logs are ignored.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import bgl, openstack
from .known import TemplateIndex, known_messages
from .pipeline import ERROR_LEVELS, PROCESSED
from .templates import TemplateExtractor, mask, normalise

MAX_LINES = 200_000
OPENSTACK_KNOWN = Path(__file__).with_name("openstack_known.json")      # written by eval/openstack_known.py
IDS = ["request_id", "instance_id", "http_status"]                     # OpenStack only, empty for other formats
LEVELS = {"WARN": "WARNING", "ERR": "ERROR", "CRIT": "CRITICAL", "EMERG": "CRITICAL", "ALERT": "CRITICAL", "PANIC": "CRITICAL", "NOTICE": "INFO"}
TIME_RES = [
    re.compile(r"(?P<iso>\d{4}[-/]\d\d[-/]\d\d[T ]\d\d:\d\d(?::\d\d(?:[.,]\d{1,9})?)?)\s?(?P<tz>Z|[+-]\d\d:?\d\d)?(?!\d)"),
    re.compile(r"(?P<web>\d\d/[A-Z][a-z]{2}/\d{4}:\d\d:\d\d:\d\d [+-]\d{4})"),
    re.compile(r"(?P<sys>[A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d)"),
    re.compile(r"^\[?(?P<epoch>1\d{9}(?:\.\d+)?)\b"),
]
LEVEL_RE = re.compile(r"\b(TRACE|DEBUG|INFO|NOTICE|WARN(?:ING)?|ERR(?:OR)?|SEVERE|CRIT(?:ICAL)?|FATAL|FAILURE|ALERT|EMERG|PANIC)\b", re.I)
COMPONENT_RE = re.compile(r"^\W*(?:\[(?P<a>[A-Za-z][\w./-]{1,40})\]|(?P<b>[A-Za-z][\w./-]{1,40})(?:\[\d+\])?:|(?P<c>[A-Za-z][\w.]*[-_][\w.-]+)\s)\s*")
KEY_VALUE_RE = re.compile(r"\b(?P<k>[A-Za-z][\w.]{1,40})\s*[=:]\s*(?P<v>-?\d+(?:\.\d+)?)\s*(?P<u>%|percent\b|ms\b|s\b|sec\b|seconds\b|MB\b|GB\b|C\b)?(?![\w:/.-]*\d)", re.I)
PHRASES = [
    ("cpu", re.compile(r"\bcpu\b[^\d%=:]{0,30}(\d+(?:\.\d+)?)\s*(%|percent)", re.I)),
    ("memory", re.compile(r"\b(?:memory|ram|heap)\b[^\d%=:]{0,30}(\d+(?:\.\d+)?)\s*(%|percent)", re.I)),
    ("disk", re.compile(r"\bdisk\b[^\d%=:]{0,30}(\d+(?:\.\d+)?)\s*(%|percent)", re.I)),
    ("temperature", re.compile(r"\btemperature\b\D{0,40}?(\d+(?:\.\d+)?)\s*(°?C\b|celsius|degrees)", re.I)),
    ("response_time", re.compile(r"\b(?:latency|response time|responded in|completed in)\b[^\d=:]{0,20}(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds)\b", re.I)),
]
NOT_METRICS = {"id", "pid", "tid", "port", "line", "status", "code", "errno", "version", "seq", "user", "uid", "year", "thread", "request", "http"}
ALIASES = [(r"cpu", "cpu"), (r"^(mem|memory|ram|heap)", "memory"), (r"^disk", "disk"), (r"temp(erature)?(_|$)", "temperature"),
           (r"(latency|response_?time|duration|elapsed)", "response_time")]


class BadInput(ValueError):
    pass


@dataclass
class Log:
    name: str
    kind: str                      # bgl, openstack, json, csv or text
    events: pd.DataFrame           # line_no, ts, component, node, level, is_error, message, template_id, template, and IDS
    metrics: pd.DataFrame          # ts, metric, component, value, line_no
    lines: int                     # without blank lines and the CSV header
    failed: int
    new_templates: set[str] = field(default_factory=set)      # BGL only: never seen before this log started
    merged: int = 0                # traceback or wrapped lines counted as part of the line above
    blank: int = 0
    header: int = 0                # 1 for CSV

    @property
    def line_counts(self) -> dict[str, int]:
        """Every line of the file falls into exactly one group."""
        out = {"read": self.lines - self.failed - self.merged, "merged into the line above": self.merged, "blank": self.blank, "not readable": self.failed}
        return {"total": sum(out.values()) + self.header} | out | ({"header": 1} if self.header else {})

    @property
    def start(self):
        return min(x.ts.min() for x in (self.events, self.metrics) if len(x))

    @property
    def end(self):
        return max(x.ts.max() for x in (self.events, self.metrics) if len(x))


def unit_name(key: str, unit: str | None) -> tuple[str, float]:
    """A common name for a metric, with its unit, and the factor to convert the value."""
    k = re.sub(r"[^a-z0-9]+", "_", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", key).lower()).strip("_")
    u = (unit or "").lower()
    base = next((name for rx, name in ALIASES if re.search(rx, k)), None)
    if base in ("cpu", "memory", "disk") and (u in ("%", "percent") or re.search(r"percent|pct|usage|util|load|^(cpu|memory|mem|disk)$", k)) and u not in ("mb", "gb"):
        return f"{base}_percent", 1
    if base == "response_time":
        seconds = u in ("s", "sec", "seconds") or re.search(r"_(s|sec|seconds)$", k)
        return "response_time_ms", 1000 if seconds else 1
    if base == "temperature":
        return "temperature_c", 1
    return k + {"%": "_percent", "percent": "_percent", "mb": "_mb", "gb": "_gb"}.get(u, ""), 1


def message_metrics(message: str, pairs: bool = True) -> dict[str, float]:
    out = {}
    for m in KEY_VALUE_RE.finditer(message) if pairs else ():
        if m["k"].lower() not in NOT_METRICS and not m["k"].lower().endswith(("_id", "port")):
            name, f = unit_name(m["k"], m["u"])
            out.setdefault(name, float(m["v"]) * f)
    for key, rx in PHRASES:
        m = rx.search(message)
        if m:
            name, f = unit_name(key, m[2])
            out.setdefault(name, float(m[1]) * f)
    return out


def find_time(line: str):
    """(timestamp, rest of the line) or None. Times without a zone are read as UTC."""
    for rx in TIME_RES:
        m = rx.search(line[:80])
        if not m:
            continue
        g = m.groupdict()
        try:
            if g.get("iso"):
                ts = pd.Timestamp(g["iso"].replace("/", "-").replace(",", ".") + (g["tz"] or ""))
            elif g.get("web"):
                ts = pd.Timestamp(datetime.strptime(g["web"], "%d/%b/%Y:%H:%M:%S %z"))
            elif g.get("sys"):
                ts = pd.Timestamp(datetime.strptime(f"{datetime.now().year} {g['sys']}", "%Y %b %d %H:%M:%S"))
            else:
                ts = pd.Timestamp(float(g["epoch"]), unit="s")
        except ValueError:
            continue
        return (ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")), (line[:m.start()].rstrip(" [(") + " " + line[m.end():].lstrip(" ])|,\t")).strip()
    return None


def level_name(x: str) -> str:
    x = x.upper()
    return LEVELS.get(x, x)


def read_text(lines):
    events, metrics, failed, merged = [], [], 0, 0
    for no, line in lines:
        t = find_time(line)
        if t is None:
            if events:                       # a traceback or wrapped line belongs to the event above it
                events[-1]["message"] = (events[-1]["message"] + " " + line.strip())[:2000]
                merged += 1
            else:
                failed += 1
            continue
        ts, rest = t
        m = LEVEL_RE.search(rest[:80])
        level = level_name(m[1]) if m else "INFO"
        if m:
            rest = (rest[:m.start()].rstrip(" [|-:") + " " + rest[m.end():].lstrip(" ]|-:")).strip()
        c = COMPONENT_RE.match(rest)
        component = next((x for x in c.groups() if x), "log") if c else "log"
        message = normalise(rest[c.end():] if c else rest)
        events.append({"line_no": no, "ts": ts, "component": component, "level": level, "message": message})
        metrics += [{"ts": ts, "metric": k, "component": component, "value": v, "line_no": no} for k, v in message_metrics(message).items()]
    return events, metrics, failed, merged


def pick(d: dict, *names):
    low = {k.lower().lstrip("@"): k for k in d}
    return next((low[n] for n in names if n in low), None)


TIME_KEYS = ("timestamp", "time", "ts", "datetime", "date")


def record(row: dict, no: int):
    """One JSON object or CSV row."""
    tk = pick(row, *TIME_KEYS)
    raw = row.get(tk) if tk else None
    try:
        if isinstance(raw, (int, float)):
            ts = pd.Timestamp(raw, unit="ms" if raw > 1e11 else "s", tz="UTC")
        else:
            ts = pd.Timestamp(str(raw))
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    except (ValueError, TypeError):
        return None
    if ts is pd.NaT:
        return None
    lk, ck, mk = pick(row, "level", "severity", "loglevel"), pick(row, "service", "component", "host", "server", "node", "logger"), pick(row, "message", "msg", "log", "event")
    component = str(row[ck]) if ck and row[ck] else "log"
    message = normalise(str(row[mk])) if mk and row[mk] else ""
    values = message_metrics(message)
    for k, v in row.items():
        if k in (tk, lk, ck, mk) or isinstance(v, bool) or k.lower() in NOT_METRICS:
            continue
        try:
            name, f = unit_name(k, None)
            values[name] = float(v) * f
        except (TypeError, ValueError):
            pass
    event = {"line_no": no, "ts": ts, "component": component, "level": level_name(str(row[lk])) if lk and row[lk] else "INFO", "message": message} if message else None
    return event, [{"ts": ts, "metric": k, "component": component, "value": v, "line_no": no} for k, v in values.items() if v == v]


def read_records(rows):
    events, metrics, failed = [], [], 0
    for no, row in rows:
        r = record(row, no) if isinstance(row, dict) else None
        if r is None:
            failed += 1
            continue
        events += [r[0]] if r[0] else []
        metrics += r[1]
    return events, metrics, failed, 0


def read_bgl(lines):
    events, metrics, failed = [], [], 0
    for no, line in lines:
        p = bgl.parse_line(line)
        if p is None:
            failed += 1
            continue
        e = p[0]                             # p[1] is the label; it is not used
        ts, message = pd.Timestamp(e["ts_us"], unit="us", tz="UTC"), normalise(e["message"])
        events.append({"line_no": no, "ts": ts, "component": e["node_group"], "node": e["node"], "level": e["level"], "message": message})
        metrics += [{"ts": ts, "metric": k, "component": e["node_group"], "value": v, "line_no": no} for k, v in message_metrics(message, pairs=False).items()]
    return events, metrics, failed, 0


def read_openstack(lines):
    events, metrics, failed, merged = [], [], 0, 0
    for no, line in lines:
        p = openstack.parse_line(line)
        if p is None:
            failed += 1
            continue
        e = p[0]
        ts = pd.Timestamp(e["ts_us"], unit="us", tz="UTC")
        if e["is_continuation"] and events and events[-1]["is_continuation"]:
            merged += 1                      # one traceback counts once
            continue
        events.append({"line_no": no, "ts": ts, "component": e["service"], "level": e["level"], "message": normalise(e["message"]), "is_continuation": e["is_continuation"]} | {k: e[k] for k in IDS})
        values = {"response_time_ms": e["response_time_s"] and e["response_time_s"] * 1000, f"{e['operation']}_time_s": e["operation_s"]}
        metrics += [{"ts": ts, "metric": k, "component": e["service"], "value": v, "line_no": no} for k, v in values.items() if v is not None]
    return events, metrics, failed, merged


@lru_cache(1)
def openstack_routine() -> frozenset[str]:
    """Masked messages of a fault-free OpenStack run. A reference of normal operation, not an earlier history."""
    return frozenset(json.loads(OPENSTACK_KNOWN.read_text(encoding="utf-8")))


def not_routine(messages: pd.Series) -> pd.Series:
    """OpenStack messages that are missing from the routine list."""
    return ~messages.map({m: mask(m) in openstack_routine() for m in messages.unique()}).astype(bool)


@lru_cache(1)
def bgl_templates() -> tuple[TemplateIndex, dict[str, str], pd.Series]:
    t = pd.read_parquet(PROCESSED / "bgl_templates.parquet", columns=["template_id", "template", "first_seen"]).astype({"template_id": str, "template": str}).set_index("template_id")
    return TemplateIndex(t.template.to_dict(), known_messages()), t.template.to_dict(), t.first_seen


def read(text: str, name: str = "input") -> Log:
    everything = text.lstrip("\ufeff").removesuffix("\n").split("\n")
    lines = [(i, x.rstrip("\r")) for i, x in enumerate(everything, 1) if x.strip()]
    if not lines:
        raise BadInput("The log is empty.")
    if len(lines) > MAX_LINES:
        raise BadInput(f"The log has {len(lines):,} lines; the limit is {MAX_LINES:,}.")
    probe = [x for _, x in lines[:50]]
    share = lambda f: sum(f(x) is not None for x in probe) / len(probe)
    header = [h.strip().strip('"').lower() for h in probe[0].split(",")]
    if share(bgl.parse_line) > 0.5:
        kind, parts = "bgl", read_bgl(lines)
    elif share(openstack.parse_line) > 0.5:
        kind, parts = "openstack", read_openstack(lines)
    elif probe[0].lstrip().startswith("{"):
        def load(x):
            try:
                return json.loads(x)
            except ValueError:
                return None
        kind, parts = "json", read_records((no, load(x)) for no, x in lines)
    elif len(header) > 1 and any(h in TIME_KEYS for h in header):
        try:
            d = pd.read_csv(io.StringIO("\n".join(x for _, x in lines)))
        except (pd.errors.ParserError, ValueError) as e:
            raise BadInput(f"The CSV file could not be read: {e}") from e
        kind, parts = "csv", read_records(zip(range(2, len(d) + 2), d.to_dict("records")))
        parts = (*parts[:3], len(lines) - 1 - len(d))       # a quoted field may run over several lines
    else:
        kind, parts = "text", read_text(lines)
    events, metrics, failed, merged = parts
    if not events and not metrics:
        raise BadInput("No line has a timestamp I can read. Supported: BGL, OpenStack, JSON lines, CSV with a time column, or text lines with a timestamp.")

    ev = pd.DataFrame(events, columns=["line_no", "ts", "component", "node", "level", "message", *IDS])
    ev["node"] = ev.node.astype(object).fillna(ev.component)
    ev["ts"] = pd.to_datetime(ev.ts, utc=True)
    ev = ev.sort_values("ts", kind="stable").reset_index(drop=True)
    ev["is_error"] = ev.level.isin(ERROR_LEVELS)
    ev["http_status"] = ev.http_status.astype(float)
    fresh: set[str] = set()
    if kind == "bgl":
        index, texts, first_seen = bgl_templates()
        new: dict[str, str] = {}
        ev["template_id"] = [index.find(m, new) for m in ev.message]
        ev["template"] = ev.template_id.map(texts | {i: t for t, i in new.items()})
        seen_at = ev.template_id.map(first_seen)
        fresh = set(ev.template_id[seen_at.isna() | (seen_at >= ev.ts.min())])
    else:
        miner = TemplateExtractor(sim_th=0.6)
        ids = [miner.add(m) for m in ev.message]
        texts = miner.texts()
        ev["template_id"], ev["template"] = [f"T{i}" for i in ids], [texts[i] for i in ids]
    mt = pd.DataFrame(metrics, columns=["ts", "metric", "component", "value", "line_no"])
    mt["ts"] = pd.to_datetime(mt.ts, utc=True)
    mt["value"] = mt.value.astype(float)
    if len(mt):
        mt = mt[mt.groupby("metric").value.transform("size") >= 3].sort_values("ts", kind="stable").reset_index(drop=True)
    header = int(kind == "csv")
    return Log(name, kind, ev, mt, len(lines) - header, failed, fresh, merged, len(everything) - len(lines), header)
