"""The tools the agents can call. Each one is a normal function on the current log.

The LLM sees names, descriptions and parameters, and decides what to call. The numbers always
come from this code, never from the LLM.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from logpulse.advise import store
from logpulse.advise.risk import assess
from logpulse.advise.rules import suggest
from logpulse.detect import forest, service, threshold
from logpulse.detect.noise_filter import incidents as runs
from logpulse.detect.stuck import MIN_HISTORY, stuck
from logpulse.parse.anylog import Log, bgl_templates, not_routine

MIN_SIMILARITY, CLOSE = 0.35, 0.7   # set by hand: no match below the first, the same kind of problem above the second
STEPS = ["10s", "1min", "5min", "15min", "1h", "6h", "1D"]
WORST = {"Normal": 0, "Suspicious": 1, "Critical": 2}


class ToolError(ValueError):
    """Told to the LLM, so it can correct its call."""


@lru_cache(1)
def detector() -> forest.Detector:
    return forest.load()


def when(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else f"{pd.Timestamp(ts):%Y-%m-%d %H:%M:%S}"


def number(x) -> float | int:
    x = round(float(x), 2)
    return int(x) if x == int(x) else x


class Toolbox:
    def __init__(self, log: Log):
        self.log = log
        self.anomalies: dict[str, dict] = {}
        self._found: dict = {}               # level and reason, from tools only; decides the final class
        self.limits: dict = {}               # the user's limits and their results
        self.stuck: list[dict] = []          # operations that hung, from find_stuck_operations
        self.response: dict = {}             # component -> minutes and slow periods, for the chart
        self.evidence: dict[str, dict] = {}  # E1, E2, ...: every tool call with its result
        span = log.end - log.start
        self.step = next((s for s in STEPS if span / pd.Timedelta(s) <= 300), STEPS[-1])
        if log.kind == "bgl":
            self.step = "5min"

    # ---------- look around ----------
    def get_overview(self) -> dict:
        ev, mt = self.log.events, self.log.metrics
        return {"format": self.log.kind, "lines": self.log.lines, "lines_not_readable": self.log.failed, "from": when(self.log.start), "to": when(self.log.end),
                "components": int(pd.concat([ev.component, mt.component]).nunique()), "busiest_components": {k: int(v) for k, v in ev.component.value_counts().head(6).items()},
                "levels": {k: int(v) for k, v in ev.level.value_counts().items()}, "error_lines": int(ev.is_error.sum()),
                "message_types": int(ev.template_id.nunique()),
                "metrics": {m: {"values": len(g), "lowest": number(g.value.min()), "highest": number(g.value.max()), "latest": number(g.value.iloc[-1])}
                            for m, g in mt.groupby("metric")}}

    def service_health(self) -> pd.DataFrame:
        """Per component, for the dashboard."""
        ev, mt = self.log.events, self.log.metrics
        g = ev.groupby("component")
        out = pd.DataFrame({"lines": g.size(), "errors": g.is_error.sum()})
        out["error_share"] = out.errors / out.lines
        out["p95_response_ms"] = mt[mt.metric == "response_time_ms"].groupby("component").value.quantile(0.95)
        out["http_5xx"] = (ev.http_status >= 500).groupby(ev.component).sum().where(g.http_status.count() > 0)     # empty where no status is logged
        return out.sort_values(["errors", "lines"], ascending=False)

    def get_top_messages(self, level: str = "any", component: str = "any", limit: int = 8) -> dict:
        ev = self._filter(component)
        if level == "errors":
            ev = ev[ev.is_error]
        elif level == "warnings":
            ev = ev[ev.level == "WARNING"]
        g = ev.groupby("template").agg(count=("ts", "size"), level=("level", "first"), components=("component", "nunique"), first=("ts", "min"), last=("ts", "max"), line_no=("line_no", "first"))
        g = g.sort_values("count", ascending=False).head(max(1, min(int(limit), 15)))
        return {"messages": [{"message": t[:220], "count": int(r["count"]), "level": r.level, "components": int(r.components), "first": when(r["first"]), "last": when(r["last"]),
                              "example_line": int(r.line_no)} for t, r in g.iterrows()]}

    # ---------- detect ----------
    def detect_anomalies(self) -> dict:
        for i in self.anomalies:
            self._found.pop(i, None)
        self.anomalies.clear()
        if self.log.kind == "bgl":
            method, rows = "Random Forest trained on past BGL failures", self._forest()
        else:
            method, rows = "statistical check against the earlier part of this log (no trained model for this format)", self._statistics() + self._service()
            self._judge_busy(rows)
        for k, a in enumerate(sorted(rows, key=lambda a: a["start"]), 1):
            a["id"] = f"A{k}"
            self.anomalies[a["id"]] = a
            self._find(a["id"], a["level"], f"{a['id']}: {a['why']}", a["start"] if a["known_at"] is None else a["known_at"])
        shown = self.ranked()[:8]
        real = {} if self.log.kind == "bgl" else {"real_problems": sum(a["level"] != "Normal" for a in rows), "meaning_of_normal": "shown for information: unusual, but not enough for an alarm"}
        more = lambda a: {} if a["kind"] is None else {"kind": a["kind"]} | ({"known_at": when(a["known_at"])} if a["known_at"] is not None else {})
        return {"method": method, "anomalies_found": len(rows)} | real | {"anomalies": [more(a) | {
            "id": a["id"], "level": a["level"], "score": number(a["score"]), "first_component": a["component"], "components_affected": len(a["components"]),
             "from": when(a["start"]), "to": when(a["end"]), "error_lines": a["errors"], "why": a["why"], "main_messages": a["messages"][:3]} for a in shown]}

    def ranked(self) -> list[dict]:
        """Worst first. Those without an alarm always come last."""
        return sorted(self.anomalies.values(), key=lambda a: (-WORST[a["level"]], -a["score"]))

    def _forest(self) -> list[dict]:
        ev = self.log.events.rename(columns={"component": "node_group"})
        d = detector()
        rows, X = forest.features(ev, d.templates)
        rows["score"] = d.score(X)
        self.scores = rows.assign(level=rows.score.map(forest.level), row=np.arange(len(rows)))
        self.X = X
        hot = self.scores[self.scores.score >= forest.SUSPICIOUS]
        if hot.empty:
            return []
        t0 = rows.window_start.min()
        w = ((hot.window_start - t0) // pd.Timedelta("5min")).to_numpy()
        flag = np.zeros(w.max() + 1, bool)
        flag[w] = True
        out = []
        for i, j in runs(flag, 6):
            part = hot[(w >= i) & (w <= j)]
            peak, first = part.loc[part.score.idxmax()], part.sort_values(["window_start", "score"], ascending=[True, False]).iloc[0]
            out.append(self._anomaly(part.window_start.min(), part.window_start.max() + pd.Timedelta("5min"), list(dict.fromkeys(part.sort_values("window_start").node_group)),
                                     first.node_group, float(peak.score), forest.level(peak.score), f"failure score {peak.score:.2f} on {peak.node_group}", peak_row=int(peak.row)))
        return out

    def _statistics(self) -> list[dict]:
        """Windows whose error or line count is far above all earlier windows of the same component."""
        ev, step = self.log.events, pd.Timedelta(self.step)
        if ev.empty:
            return []
        grid = pd.date_range(self.log.start.floor(self.step), self.log.end.floor(self.step), freq=self.step)
        table, rows = [], []
        for comp, g in ev.groupby("component"):
            for kind, s in (("error lines", g[g.is_error].ts), ("log lines", g.ts)):
                c = s.dt.floor(self.step).value_counts().reindex(grid, fill_value=0).sort_index()
                x = np.log1p(c.to_numpy(float))
                for k in range(5, len(x)):
                    past = x[max(0, k - 200):k]
                    z = (x[k] - np.median(past)) / max(1.4826 * np.median(np.abs(past - np.median(past))), 0.35)
                    if z >= 4 and c.iloc[k] >= 3:
                        rows.append({"t": grid[k], "comp": comp, "kind": kind, "z": z, "count": int(c.iloc[k]), "usual": float(np.median(c.iloc[max(0, k - 200):k]))})
        if not rows:
            return []
        d = pd.DataFrame(rows).sort_values("t")
        for _, part in d.groupby((d.t.diff() > 10 * step).cumsum()):
            errors = part[part.kind == "error lines"]
            lead = (errors if len(errors) else part).sort_values("z", ascending=False).iloc[0]
            bad = len(errors) > 0 and (errors["count"].sum() >= 10 or errors.comp.nunique() > 1)
            table.append(self._anomaly(part.t.min(), part.t.max() + step, list(dict.fromkeys(part.comp)), part.iloc[0].comp, float(min(lead.z / 10, 1)), "Critical" if bad else "Suspicious",
                                       f"{lead['count']} {lead.kind} in {self.step} on {lead.comp}, usually {lead.usual:g}", kind="errors" if len(errors) else "busy"))
        return table

    def _service(self) -> list[dict]:
        """Log lines that almost stop, and slow responses, per component."""
        ev, mt, out = self.log.events, self.log.metrics, []
        for comp, g in ev.groupby("component"):
            for d in service.traffic_drops(g.ts, self.log.start, self.log.end):
                out.append(self._anomaly(d["start"], d["end"], [comp], comp, 1.0, "Critical",
                                         f"log lines from {comp} almost stopped: {d['lines']} lines in {service.DROP_MINUTES} minutes, usually about {number(d['usual'])} a minute"
                                         + ("" if d["recovered"] else ", and they did not recover before the log ends"), kind="traffic_drop", known_at=d["known_at"]))
        self.response = {}
        for comp, g in mt[mt.metric == "response_time_ms"].groupby("component"):
            table = service.response_times(g.set_index("ts").value, self.log.end)
            periods = service.slow_periods(table, ev.ts[(ev.component == comp) & (ev.is_error | (ev.http_status >= 500))])
            self.response[comp] = {"table": table, "periods": periods}
            for p in periods:
                what = f"responses of {comp} took {p['peak']:.0f} ms at {p['peak_at']:%H:%M} (95th percentile), usually {p['usual']:.0f} ms"
                out.append(self._anomaly(p["start"], p["end"], [comp], comp, min(p["peak"] / p["usual"] / 10, 1), "Suspicious" if p["real"] else "Normal",
                                         what if p["real"] else f"short spike, too brief for an alarm: {what}", kind="slow_responses", known_at=p["known_at"]))
        return out

    @staticmethod
    def _judge_busy(rows: list[dict]) -> None:
        """More lines alone are no problem, so they never raise the level."""
        slow = [a for a in rows if a["kind"] == "slow_responses" and a["level"] != "Normal"]
        for a in rows:
            if a["kind"] == "busy":
                also = any(s["start"] < a["end"] and a["start"] < s["end"] and set(s["components"]) & set(a["components"]) for s in slow)
                a["level"] = "Normal"
                a["why"] = ("busy while responses were slow: " if also else "busy, but healthy (no extra errors or slow responses): ") + a["why"]

    def _anomaly(self, start, end, components, first, score, level, why, peak_row=None, kind=None, known_at=None) -> dict:
        """kind: errors, busy, traffic_drop or slow_responses; None for the BGL model. known_at: when the alarm was possible."""
        ev = self.log.events
        part = ev[(ev.ts >= start) & (ev.ts < end) & ev.component.isin(components)]
        order = part.assign(bad=part.is_error * 2 + (part.level == "WARNING")).groupby("template").agg(bad=("bad", "max"), n=("ts", "size")).sort_values(["bad", "n"], ascending=False)
        return {"start": start, "end": end, "components": components, "component": first, "score": score, "level": level, "why": why, "peak_row": peak_row, "kind": kind, "known_at": known_at,
                "errors": int(part.is_error.sum()), "messages": [f"{t[:180]} ({int(r.n)} times)" for t, r in order.head(5).iterrows()], "templates": list(order.index[order.bad > 0][:8])}

    def find_new_messages(self) -> dict:
        """First appearances. BGL: never seen in the history before this log. OpenStack: not on the routine list. Others: absent from the first quarter."""
        ev = self.log.events
        if ev.empty:
            return {"new_messages": [], "note": "this log has no text messages"}
        if self.log.kind == "bgl":
            new, basis = ev[ev.template_id.isin(self.log.new_templates)], "never seen in the BGL history before this log"
        elif self.log.kind == "openstack":
            new, basis = ev[not_routine(ev.message)], "not in the list of routine messages from a fault-free OpenStack run"
        else:
            cut = self.log.start + (self.log.end - self.log.start) / 4
            new, basis = ev[~ev.template_id.isin(ev.template_id[ev.ts <= cut])], "absent from the first quarter of this log"
        bad = new[new.is_error | (new.level == "WARNING")]
        if len(bad):
            errors = bad[bad.is_error]
            self._find("new", "Critical" if len(errors) >= 10 else "Suspicious", f"{bad.template_id.nunique()} new warning or error message type(s), the first: {bad.loc[bad.ts.idxmin(), 'message'][:120]}", bad.ts.min())
        g = new.groupby("template").agg(count=("ts", "size"), level=("level", "first"), components=("component", "nunique"), first=("ts", "min"), where=("component", "first"), line_no=("line_no", "first"), bad=("is_error", "max"))
        g = g.assign(w=g.level.eq("WARNING") | g.bad).sort_values(["w", "first"], ascending=[False, True]).head(8)
        return {"meaning_of_new": basis, "new_message_types": int(new.template_id.nunique()), "first_warning_or_error": when(bad.ts.min()) if len(bad) else None, "new_messages": [
            {"message": t[:220], "level": r.level, "count": int(r["count"]), "components": int(r.components), "first_seen": when(r["first"]), "first_component": r["where"], "example_line": int(r.line_no)} for t, r in g.iterrows()]}

    def find_stuck_operations(self) -> dict:
        """Virtual machines that did not start in the usual time of this log."""
        if self.log.kind != "openstack":
            raise ToolError("This check knows the steps of OpenStack virtual machines only.")
        ev = self.log.events[self.log.events.instance_id.notna()]
        having = lambda text: ev[ev.message.str.contains(text, regex=False)].drop_duplicates("instance_id").set_index("instance_id")
        begin, end, spawned = having("Creating image"), having("VM Started"), having("seconds to spawn")
        found, checked = stuck(begin.ts, end.ts, self.log.end)
        self._found.pop("stuck", None)
        self.stuck = [x | {"component": begin.component[x["id"]], "line_no": int(begin.line_no[x["id"]]), "spawned": spawned.ts.get(x["id"])} for x in found]
        out = {"operation": "start of a virtual machine, from 'Creating image' to 'VM Started'", "started": len(begin), "checked": checked, "not_checked": len(begin) - checked}
        if not checked:
            return out | {"stuck": None, "status": "not enough history" if len(begin) else "no virtual machine was started in this log",
                          "note": f"each start is compared with at least {MIN_HISTORY} earlier finished ones, so this is not a sign that all is well"}
        if found:
            first = min(self.stuck, key=lambda x: x["alarm"])
            self._find("stuck", "Suspicious", f"{len(found)} virtual machine start(s) got stuck, the first: {first['id']}", first["alarm"])
        shown = sorted(self.stuck, key=lambda x: x["alarm"])
        return out | {"stuck": len(found), "status": "stuck operations found" if found else "ok", "operations": [
            {"vm": x["id"], "component": x["component"], "started_at": when(x["start"]), "alarm_at": when(x["alarm"]), "usual_seconds": number(x["usual_s"]), "limit_seconds": number(x["limit_s"]),
             "start_took_seconds": "not finished" if x["took_s"] is None else number(x["took_s"]),
             "seconds_from_alarm_to_spawn_finished": None if x["spawned"] is None else number((x["spawned"] - x["alarm"]).total_seconds()), "example_line": x["line_no"]} for x in shown[:10]]}

    # ---------- the user's own limits ----------
    def check_limit(self, metric: str, limit: float, direction: str = "above", component: str = "any", horizon_minutes: float = 30) -> dict:
        name, series = self._metric(metric, component)
        if direction not in ("above", "below"):
            raise ToolError("direction must be 'above' or 'below'")
        if not 1 <= float(horizon_minutes) <= 1440:
            raise ToolError("horizon_minutes must be between 1 and 1440")
        limit, rows = float(limit), []
        for comp, s in series.items():
            r = threshold.check(s, limit, direction == "above", float(horizon_minutes))
            rows.append({"component": comp} | r)
        key = (name, direction, component)
        self._found.pop(key, None)
        rank = {"limit crossed": 0, "early warning": 1, "warning passed": 2, "ok": 3}
        rows.sort(key=lambda r: (rank[r["state"]], r["first_crossed_at"] or r["first_warning_at"] or self.log.end))
        top = rows[0]
        if top["state"] == "limit crossed":
            self._find(key, "Critical", f"{name} on {top['component']} crossed your limit of {number(limit)}", top["first_warning_at"] or top["first_crossed_at"])
        elif top["state"] != "ok":
            self._find(key, "Suspicious", f"{name} on {top['component']} moved towards your limit of {number(limit)}", top["first_warning_at"])
        self.limits[key] = {"metric": name, "limit": limit, "direction": direction, "component": component, "horizon_minutes": float(horizon_minutes), "rows": rows}
        clean = lambda v: when(v) if isinstance(v, pd.Timestamp) else number(v) if isinstance(v, float) else v
        return {"metric": name, "your_limit": number(limit), "direction": direction, "horizon_minutes": number(horizon_minutes), "components_checked": len(rows),
                "components_beyond_limit": sum(r["state"] == "limit crossed" for r in rows), "results": [{k: clean(v) for k, v in r.items()} for r in rows[:6]]}

    def get_metric_trend(self, metric: str, component: str = "any") -> dict:
        name, series = self._metric(metric, component)
        out = []
        for comp, s in list(series.items())[:8]:
            part = s.groupby(np.minimum(np.arange(len(s)) * 6 // len(s), 5))
            t = (s.index - s.index[0]).total_seconds().to_numpy() / 60
            slope, agree = threshold.trend(t[-30:], s.to_numpy()[-30:])
            out.append({"component": comp, "values": len(s), "average": number(s.mean()), "highest": number(s.max()), "highest_at": when(s.idxmax()), "latest": number(s.iloc[-1]),
                        "averages_over_time": [number(x) for x in part.mean()], "recent_direction": "rising" if agree > 0.4 else "falling" if agree < -0.4 else "no clear trend", "recent_change_per_minute": round(slope, 3)})
        return {"metric": name, "components": out}

    def _metric(self, metric: str, component: str):
        mt, step = self.log.metrics, self.step
        name = re.sub(r"[^a-z0-9]+", "_", metric.lower()).strip("_")
        if name in ("error_lines", "log_lines"):              # every log has these, counted per window
            ev = self._filter(component)
            ev = ev[ev.is_error] if name == "error_lines" else ev
            grid = pd.date_range(self.log.start.floor(step), self.log.end.floor(step), freq=step)
            return f"{name}_per_{step}", {"all components" if component == "any" else component: ev.ts.dt.floor(step).value_counts().reindex(grid, fill_value=0).sort_index().astype(float)}
        have = sorted(mt.metric.unique())
        match = [m for m in have if m == name] or [m for m in have if name and (name in m or m in name or name.split("_")[0] == m.split("_")[0])]
        if not match:
            raise ToolError(f"This log has no metric '{metric}'. Available: {', '.join(have) or 'none'}, and for every log: error_lines, log_lines (per {step}).")
        if len(match) > 1:
            raise ToolError(f"'{metric}' is unclear. Choose one of: {', '.join(match)}")
        d = mt[mt.metric == match[0]]
        if component != "any":
            d = d[d.component == self._component(component)]
            if d.empty:
                raise ToolError(f"{component} has no values for {match[0]}")
        return match[0], {c: g.set_index("ts").value for c, g in d.groupby("component")}

    # ---------- investigate ----------
    def explain_anomaly(self, anomaly_id: str) -> dict:
        a = self._get(anomaly_id)
        if a["peak_row"] is None:
            return {"anomaly_id": anomaly_id, "kind": a["kind"], "level": a["level"], "method": "comparison with the earlier part of the log", "reason": a["why"], "main_messages": a["messages"]}
        _, texts, _ = bgl_templates()
        row = self.scores.iloc[a["peak_row"]]
        # Absent messages also move the score, but "X did not happen" explains little to a person.
        a["reasons"] = [r for r in detector().reasons(self.X[a["peak_row"]], texts, top=60) if r["count"]][:6]
        return {"anomaly_id": anomaly_id, "method": "SHAP values of the Random Forest", "window": when(row.window_start), "component": row.node_group, "failure_score": number(row.score),
                "reasons": a["reasons"], "how_to_read": "effect is how much the message raised (+) or lowered (-) the failure score"}

    def search_logs(self, text: str = "", level: str = "any", component: str = "any", start: str = "", end: str = "", limit: int = 10) -> dict:
        ev = self._filter(component)
        if level == "errors":
            ev = ev[ev.is_error]
        elif level == "warnings":
            ev = ev[ev.level == "WARNING"]
        for value, side in ((start, "ge"), (end, "le")):
            if value:
                try:
                    t = pd.Timestamp(value)
                except ValueError as e:
                    raise ToolError("use times like 2026-12-08 10:30:00") from e
                ev = ev[getattr(ev.ts, side)(t.tz_localize("UTC") if t.tzinfo is None else t)]
        for word in text.lower().split():
            ev = ev[np.logical_or.reduce([ev[c].fillna("").astype(str).str.lower().str.contains(word, regex=False).to_numpy(bool) for c in ("message", "component", "request_id", "instance_id")])]
        return {"matching_lines": len(ev), "lines": self._lines(ev.head(max(1, min(int(limit), 20))))}

    def get_lines_around(self, line_no: int, count: int = 5) -> dict:
        ev = self.log.events.sort_values("line_no")
        near = ev[(ev.line_no - int(line_no)).abs() <= max(1, min(int(count), 15))]
        if near.empty:
            raise ToolError(f"no readable line near {line_no}")
        return {"lines": self._lines(near)}

    def compare_components(self, anomaly_id: str) -> dict:
        """Who was hit first. Order in time is a hint about the cause, not proof."""
        a = self._get(anomaly_id)
        ev = self.log.events
        part = ev[(ev.ts >= a["start"]) & (ev.ts < a["end"]) & (ev.is_error | (ev.level == "WARNING"))]
        if part.empty:
            return {"anomaly_id": anomaly_id, "components": [], "note": "no warnings or errors in this anomaly"}
        g = part.groupby("component").agg(first=("ts", "min"), lines=("ts", "size"), message=("message", "first")).sort_values("first")
        return {"anomaly_id": anomaly_id, "components_with_problems": len(g), "note": "earliest first; being first does not prove being the cause",
                "components": [{"component": c, "first_problem": when(r["first"]), "warning_or_error_lines": int(r.lines), "first_message": r.message[:160]} for c, r in g.head(8).iterrows()]}

    # ---------- advise ----------
    def find_similar_incidents(self, anomaly_id: str) -> dict:
        if self.log.kind != "bgl":
            raise ToolError("The incident database holds BGL incidents only, so it cannot be compared with this log.")
        a = self._get(anomaly_id)
        ev = self.log.events
        first = ev[(ev.ts >= a["start"]) & (ev.ts < a["start"] + pd.Timedelta("5min")) & ev.component.isin(a["components"])]
        # Same layout as the stored incidents: key lines first, then the most frequent message types.
        order = first.assign(b=first.is_error).groupby("template").agg(b=("b", "max"), n=("ts", "size"))
        key = list(dict.fromkeys([*order[order.b].sort_values("n", ascending=False).index[:2], *order.sort_values("n", ascending=False).index[:3]]))
        lines = first.drop_duplicates("template").set_index("template")
        text = store.describe({"sample_lines": [{"level": lines.level[t], "text": lines.message[t]} for t in key],
                               "top_templates": [{"template": t} for t in order.sort_values("n", ascending=False).index[:5]]})
        at = int((a["start"] + pd.Timedelta("5min")).timestamp())
        col, history = store.collection(), store.load_history()
        known = store.past(col, at)
        near = store.similar(col, text, at) if sum(known.values()) else []
        near = [n for n in near if n["similarity"] >= MIN_SIMILARITY]
        if not near:
            return {"anomaly_id": anomaly_id, "similar_incidents": 0, "risk": "Unknown", "note": "no earlier incident is similar enough; this may be a new kind of problem"}
        words = {"failing": "failure was already under way", "failure_soon": "failure began within the next hour", "none": "no failure"}
        return {"anomaly_id": anomaly_id, "similar_incidents": len(near),
                "match": "close" if near[0]["similarity"] >= CLOSE else "weak: these incidents only resemble it, the same problem has probably not happened before", "already_failing": sum(n["outcome"] == "failing" for n in near), "failed_within_the_hour": sum(n["outcome"] == "failure_soon" for n in near),
                "no_failure": sum(n["outcome"] == "none" for n in near), "risk": assess(near, known)["level"],
                "closest": [{"incident": n["anomaly_id"], "similarity": n["similarity"], "what_followed": words[n["outcome"]], "when": when(history[n["anomaly_id"]]["incident"]["window_start"]),
                             "component": history[n["anomaly_id"]]["incident"]["first_component"]} for n in near[:4]]}

    def suggest_actions(self) -> dict:
        """Hand-written rules, applied to what the other tools found."""
        texts = [f"{c['metric'].split('_per_')[0].replace('_', ' ')} beyond or near the limit" for c in self.limits.values() if c["rows"][0]["state"] != "ok"]
        texts += ["VM start is stuck"] if self.stuck else []
        named = {"traffic_drop": "log lines from a service almost stopped", "slow_responses": "slow responses"}
        for a in [a for a in self.ranked() if a["level"] != "Normal"][:3]:
            texts += ([named[a["kind"]]] if a["kind"] in named else []) + a["templates"][:4]
        ev = self.log.events
        new = not_routine(ev.message) if self.log.kind == "openstack" else ev.template_id.isin(self.log.new_templates)
        texts += list(ev[new & (ev.is_error | (ev.level == "WARNING"))].template.unique()[:5])
        if not texts:
            return {"actions": [], "note": "no problem was found, so there is nothing to suggest"}
        return {"actions": suggest(texts, self.log.kind == "bgl") or suggest(texts, False), "source": "hand-written rules"}

    # ---------- helpers ----------
    def _find(self, key, level, why, at):
        if level != "Normal":
            self._found[key] = {"level": level, "why": why, "at": at}

    @property
    def findings(self) -> list[dict]:
        return sorted(self._found.values(), key=lambda f: (-WORST[f["level"]], f["at"]))

    def forget_limit(self, key):
        self.limits.pop(key, None)
        self._found.pop(key, None)

    def run(self, name: str, args: dict) -> tuple[str, dict]:
        """Call a tool and keep the result as evidence. The same call again returns the same evidence."""
        result = call(self, name, args)
        for i, e in self.evidence.items():
            if (e["tool"], e["asked"], e["result"]) == (name, args, result):
                return i, result
        i = f"E{len(self.evidence) + 1}"
        self.evidence[i] = {"tool": name, "asked": args, "result": result}
        return i, result

    @property
    def analysed(self) -> bool:
        """Without these tools, "nothing found" does not mean "Normal"."""
        return set(self.must_run) <= {e["tool"] for e in self.evidence.values()}

    @property
    def must_run(self) -> list[str]:
        return ["detect_anomalies", "find_new_messages", *(["find_stuck_operations"] if self.log.kind == "openstack" else [])]

    @property
    def level(self) -> str:
        return max((f["level"] for f in self.findings), key=WORST.get, default="Normal")

    def _get(self, anomaly_id: str) -> dict:
        if anomaly_id not in self.anomalies:
            raise ToolError(f"No anomaly {anomaly_id}. " + (f"Known: {', '.join(self.anomalies)}" if self.anomalies else "detect_anomalies found none, or was not called yet."))
        return self.anomalies[anomaly_id]

    def _component(self, name: str) -> str:
        have = sorted(set(self.log.events.component) | set(self.log.metrics.component))
        hit = [c for c in have if c.lower() == name.lower()] or [c for c in have if name.lower() in c.lower()]
        if len(hit) != 1:
            raise ToolError(f"Component '{name}' {'is unclear' if hit else 'is not in this log'}. Some components: {', '.join((hit or have)[:12])}")
        return hit[0]

    def _filter(self, component: str) -> pd.DataFrame:
        ev = self.log.events
        return ev if component in ("any", "", None) else ev[ev.component == self._component(component)]

    def _lines(self, ev) -> list[dict]:
        return [{"line_no": int(e.line_no), "time": when(e.ts), "component": e.component, "level": e.level, "text": e.message[:260]} | {k: v for k in ("request_id", "instance_id") if isinstance(v := getattr(e, k), str)} for e in ev.itertuples()]


S, N, I = {"type": "string"}, {"type": "number"}, {"type": "integer"}
LEVEL = {"type": "string", "enum": ["any", "errors", "warnings"]}
COMP = {"type": "string", "description": "component name, or 'any'"}
ANOMALY = {"type": "string", "description": "ID from detect_anomalies, e.g. A1"}
# name: (description, parameters, required)
SPECS = {
    "get_overview": ("Format, time range, components, levels and available metrics of the log.", {}, []),
    "get_top_messages": ("Most frequent message types, optionally only errors or warnings.", {"level": LEVEL, "component": COMP, "limit": I}, []),
    "detect_anomalies": ("Run anomaly detection on the whole log. Returns anomalies with IDs and a level. BGL logs: the trained model. Other logs: more errors than usual, a service whose log lines almost stop, "
                         "and slow responses; short spikes and busy but healthy periods are listed as Normal.", {}, []),
    "find_stuck_operations": ("Find virtual machines that hang while starting. The alarm time is when the usual start time ran out, so it warns while the machine is still stuck. OpenStack logs only.", {}, []),
    "find_new_messages": ("Find message types that were never seen before. New warnings often come before a failure, and the detection model cannot recognise them.", {}, []),
    "check_limit": ("Check a limit the user gave for a metric, e.g. CPU above 80. Says if and when it was crossed, when an early warning was possible, and when it will be crossed if the trend continues. "
                    "Works on metrics from get_overview, and on error_lines or log_lines.",
                    {"metric": S, "limit": N | {"description": "in the unit of the metric, e.g. 500 for 0.5 s on a metric in ms"}, "direction": {"type": "string", "enum": ["above", "below"], "description": "which side of the limit is bad"}, "component": COMP,
                     "horizon_minutes": {"type": "number", "description": "how far ahead to warn, default 30"}}, ["metric", "limit"]),
    "get_metric_trend": ("How a metric developed over time, per component.", {"metric": S, "component": COMP}, ["metric"]),
    "explain_anomaly": ("Why the model flagged an anomaly: the messages that raised its score (SHAP).", {"anomaly_id": ANOMALY}, ["anomaly_id"]),
    "compare_components": ("Which components were affected in an anomaly, and in what order.", {"anomaly_id": ANOMALY}, ["anomaly_id"]),
    "search_logs": ("Search log lines by words, level, component and time. The words may be a request ID or virtual machine ID.", {"text": S, "level": LEVEL, "component": COMP, "start": S, "end": S, "limit": I}, []),
    "get_lines_around": ("Log lines just before and after a line number.", {"line_no": I, "count": I}, ["line_no"]),
    "find_similar_incidents": ("Search the vector database for earlier incidents like this anomaly, and what followed them. BGL logs only.", {"anomaly_id": ANOMALY}, ["anomaly_id"]),
    "suggest_actions": ("Suggested next steps for the problems found so far. Call it after the detection tools.", {}, []),
}


def call(box: Toolbox, name: str, args: dict) -> dict:
    """Run one tool. Mistakes come back as text the LLM can act on."""
    if name not in SPECS:
        return {"error": f"There is no tool {name}"}
    unknown = set(args) - set(SPECS[name][1])
    missing = set(SPECS[name][2]) - set(args)
    if unknown or missing:
        return {"error": f"wrong parameters: {', '.join(sorted(unknown | missing))}"}
    try:
        return getattr(box, name)(**{k: v for k, v in args.items() if v is not None})
    except ToolError as e:
        return {"error": str(e)}
    except (TypeError, ValueError) as e:
        return {"error": f"wrong value: {e}"}
