"""LogPulse dashboard: give it a log, set your own limits, watch the agents choose their tools.

    .venv/bin/streamlit run app/dashboard.py
"""
import json
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from logpulse.agents.analyst import AGENTS, stream
from logpulse.agents.tools import SPECS, Toolbox
from logpulse.detect import forest
from logpulse.parse.anylog import BadInput, read
from logpulse.parse.pipeline import PROCESSED, SAMPLES

DEMO = SAMPLES / "demo"
CASES = {"Web shop: CPU is rising (synthetic)": "6_synthetic_server_cpu_rising", "Web shop: CPU failure (synthetic)": "7_synthetic_server_cpu_failure",
         "OpenStack cloud: virtual machines get stuck (real)": "8_openstack_slow_vms", "OpenStack cloud: API outage (real)": "9_openstack_api_outage",
         "Supercomputer: unseen cooling failure (synthetic)": "4_synthetic_cooling_failure", "Supercomputer: normal hour (synthetic)": "5_synthetic_normal",
         "Supercomputer: real failure": "2_failure_under_way", "Supercomputer: real normal hour": "3_normal_operation",
         "Supercomputer: real failure, hour before": "1_warning_before_failure", "OpenStack cloud: small sample (real)": "openstack"}
FORMATS = {"bgl": "BGL", "openstack": "OpenStack", "json": "JSON", "csv": "CSV", "text": "Text"}
COLOR = {"Normal": "#2e7d32", "Suspicious": "#b26a00", "Critical": "#c62828"}
ICON = {"Normal": "✅", "Suspicious": "⚠️", "Critical": "🚨"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]     # checked for colour blindness
GRAY = "#b9b8b3"
WHO = {"Parser": "📄", "Detective": "🔎", "Safety check": "🛡️", "Advisor": "💡", "Assistant": "💬", "Skeptic": "⚖️", "Fixed plan": "📋"}

st.set_page_config(page_title="LogPulse", page_icon="📈", layout="wide")


def safe(text) -> str:
    """Log and LLM text goes into Markdown as plain characters."""
    return re.sub(r"([\\`*_{}\[\]<>#|~$:])", r"\\\1", str(text).replace("\n", " "))


def look(fig, height=260, y=None, **kw):
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=28, b=0), plot_bgcolor="white", yaxis_title=y, legend=dict(orientation="h", y=1.14, x=0), **kw)
    fig.update_yaxes(gridcolor="#eceae4", zeroline=False)
    fig.update_xaxes(showgrid=False)
    return fig


# ---------- 1 Explore ----------
def explore(box: Toolbox):
    log, o = box.log, box.get_overview()
    c = st.columns([1.5, 1, 1, 1, 1])
    for col, (k, v) in zip(c, {"Format": FORMATS[log.kind], "Lines read": f"{log.line_counts['read']:,}", "Components": o["components"], "Message types": o["message_types"], "Error lines": f"{o['error_lines']:,}"}.items()):
        col.metric(k, v)
    n = log.line_counts
    st.caption(f"From {o['from']} to {o['to']}. {n['total']:,} lines in total = " + " + ".join(f"{v:,} {k}" for k, v in n.items() if k != "total") + ".")
    ev = log.events
    if len(ev):
        st.subheader("Service health")
        h = box.service_health().dropna(axis=1, how="all").reset_index()
        st.dataframe(h, hide_index=True, width="stretch", height=min(38 + 35 * len(h), 260), column_config={
            "component": "Component", "lines": st.column_config.NumberColumn("Lines", format="localized"), "errors": st.column_config.NumberColumn("Errors", format="localized"),
            "error_share": st.column_config.NumberColumn("Error rate", format="percent"), "p95_response_ms": st.column_config.NumberColumn("Response time, 95th percentile (ms)", format="%.0f"),
            "http_5xx": st.column_config.NumberColumn("Server errors (HTTP 5xx)", format="%d")})
    if len(ev):
        st.subheader("Log lines over time")
        g = ev.assign(t=ev.ts.dt.floor(box.step), kind=ev.is_error.map({True: "Error lines", False: "Other lines"})).groupby(["t", "kind"]).size().unstack(fill_value=0)
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq=box.step), fill_value=0)
        fig = go.Figure([go.Bar(x=g.index, y=g[k], name=k, marker_color=col) for k, col in (("Other lines", GRAY), ("Error lines", COLOR["Critical"])) if k in g])
        st.plotly_chart(look(fig, y=f"Lines per {box.step.replace("1min", "minute")}", barmode="stack", hovermode="x unified", showlegend=True), width="stretch", key="volume")
    if len(log.metrics):
        st.subheader("Metrics found in the log")
        name = st.selectbox("Metric", sorted(log.metrics.metric.unique()))
        st.plotly_chart(metric_chart(box, name), width="stretch", key="metric")
    if len(ev):
        st.subheader("Message types")
        st.caption("The Parser replaces changing parts with <*>, so thousands of lines become a few types.")
        t = ev.groupby("template").agg(Lines=("ts", "size"), Level=("level", "first"), Components=("component", "nunique"), First=("ts", "min"), Last=("ts", "max")).sort_values("Lines", ascending=False)
        st.dataframe(t.reset_index(names="Message type"), hide_index=True, width="stretch", height=260)
        with st.expander("Structured table with filters"):
            structured(ev)


def structured(ev: pd.DataFrame):
    a, b, c = st.columns([2, 1, 1])
    text = a.text_input("Text in the message")
    levels = b.multiselect("Level", sorted(ev.level.unique()))
    components = c.multiselect("Component", sorted(ev.component.unique()))
    ids = {}
    if ev.instance_id.notna().any() or ev.request_id.notna().any():
        a, b = st.columns(2)
        ids = {"instance_id": a.text_input("Virtual machine ID, or part of it"), "request_id": b.text_input("Request ID, or part of it")}
    d = ev[ev.message.str.contains(text.strip(), case=False, regex=False)] if text.strip() else ev
    d = d[d.level.isin(levels)] if levels else d
    d = d[d.component.isin(components)] if components else d
    for col, x in ids.items():
        d = d[d[col].fillna("").astype(str).str.contains(x.strip(), case=False, regex=False)] if x.strip() else d
    st.caption(f"{len(d):,} of {len(ev):,} events match" + (", the first 500 are shown." if len(d) > 500 else "."))
    st.dataframe(d[["line_no", "ts", "component", "node", "level", "template_id", "message", *ids]].head(500), hide_index=True, width="stretch")


def with_gaps(s: pd.Series) -> pd.Series:
    """An empty point in every long pause, so the chart draws no line across missing data."""
    step = s.index.to_series().diff()
    far = step > max(10 * step.median(), pd.Timedelta("2min")) if len(s) > 2 else step.isna() & False
    return pd.concat([s, pd.Series(float("nan"), s.index[far] - pd.Timedelta("1ms"))]).sort_index() if far.any() else s


def metric_chart(box: Toolbox, name: str, limit: dict | None = None):
    d = box.log.metrics[box.log.metrics.metric == name]
    if limit and d.empty:                                         # error_lines / log_lines, counted from the log
        s = box._metric(name.split("_per_")[0], limit["component"])[1]
        parts = list(s.items())
    else:
        order = d.component.value_counts().index[:6] if not limit else [r["component"] for r in limit["rows"][:6]]
        parts = [(c, d[d.component == c].set_index("ts").value) for c in sorted(order)]
    fig = go.Figure([go.Scatter(x=(g := with_gaps(s)).index, y=g, name=c, mode="lines", line=dict(width=2, color=SERIES[i])) for i, (c, s) in enumerate(parts)])
    if limit:
        fig.add_hline(y=limit["limit"], line_dash="dash", line_color=COLOR["Critical"], annotation_text=f"Your limit: {limit['limit']:g}", annotation_position="top left")
        r = limit["rows"][0]
        if r["first_warning_at"] is not None:
            fig.add_trace(go.Scatter(x=[r["first_warning_at"]], y=[r["value_at_warning"]], mode="markers+text", text=["⚠️ first warning"], textposition="top left", showlegend=False,
                                     marker=dict(size=12, color=COLOR["Suspicious"], line=dict(width=2, color="white")), hovertemplate="First warning %{x|%H:%M}, value %{y:.1f}<extra></extra>"))
    return look(fig, y=name.replace("_", " "), hovermode="x unified", showlegend=True)


# ---------- the user's limits ----------
def limits_form(box: Toolbox):
    have = [*sorted(box.log.metrics.metric.unique()), "error_lines", "log_lines"]
    with st.form("limit", border=False):
        metric = st.selectbox("Metric", have, format_func=lambda m: m.replace("_", " ") + (f" per {box.step}" if m in ("error_lines", "log_lines") else ""))
        a, b = st.columns(2)
        side = a.selectbox("Bad when", ["above", "below"])
        value = b.number_input("Limit", value=80.0)
        ahead = st.number_input("Warn me this many minutes ahead", 1, 1440, 30)
        if st.form_submit_button("Add limit", width="stretch"):
            box.run("check_limit", {"metric": metric, "limit": value, "direction": side, "horizon_minutes": ahead})
    for key, x in list(box.limits.items()):
        a, b = st.columns([5, 1])
        a.markdown(f"**{safe(x['metric'])}** {x['direction']} {x['limit']:g}" + ("" if x["component"] == "any" else f" on {safe(x['component'])}"))
        if b.button("✕", key=f"del{key}", help="Remove this limit"):
            box.forget_limit(key)
            st.rerun()


def show_limits(box: Toolbox, where: str):
    for key, x in box.limits.items():
        r = x["rows"][0]
        name = f"{safe(x['metric'].replace('_', ' '))} on {safe(r['component'])}"
        if r["state"] == "limit crossed":
            st.error(f"**{name} crossed your limit of {x['limit']:g}** at {r['first_crossed_at']:%H:%M}. " + (
                f"The first warning was possible at {r['first_warning_at']:%H:%M}, **{r['minutes_of_warning']:g} minutes earlier**." if r["first_warning_at"] is not None else "The log gave no warning before it."), icon="🚨")
        elif r["state"] == "early warning":
            st.warning(f"**Early warning: {name} is heading for your limit of {x['limit']:g}.** It is at {r['latest']:g} now" + (
                f" and would reach the limit in about **{r['minutes_until_limit']:g} minutes** at this rate." if r["minutes_until_limit"] else "."), icon="⚠️")
        elif r["state"] == "warning passed":
            st.warning(f"**{name} moved towards your limit of {x['limit']:g}** at {r['first_warning_at']:%H:%M}, but did not reach it. It is at {r['latest']:g} now.", icon="⚠️")
        else:
            st.success(f"No component came near your limit of {x['limit']:g} for {safe(x['metric'].replace('_', ' '))}.", icon="✅")
        st.plotly_chart(metric_chart(box, x["metric"], x), width="stretch", key=f"{where}{key}")


# ---------- agents ----------
def show_step(x: dict):
    icon = WHO.get(x["agent"], "•")
    if "note" in x:
        st.markdown(f"{icon} **{x['agent']}** {safe(x['note'])}")
        for d in x.get("dropped", []):
            st.markdown(f"&nbsp;&nbsp;&nbsp;❌ rejected: {safe(d['text'])} ({safe(d['reason'])})")
        return
    args = ", ".join(f"{k}={v}" for k, v in x["args"].items() if v not in ("", "any", None))
    st.markdown(f"{icon} **{x['agent']}** used `{x['tool']}({args.replace('`', '')})` → {x['evidence']}  \n&nbsp;&nbsp;&nbsp;:gray[{safe(x['why'])}]")


def run_agents(box: Toolbox, use_llm: bool, question=None, earlier=()) -> dict:
    steps = []
    with st.status("The agents are working...", expanded=True) as status:
        for x in stream(box, question, earlier, use_llm):
            if "final" in x:
                break
            steps.append(x)
            show_step(x)
        n = sum("tool" in s for s in steps)
        status.update(label=f"Finished: {n} tool calls", state="complete", expanded=False)
    return x["final"] | {"steps": steps}


def show_claims(box: Toolbox, r: dict):
    for c in r["claims"]:
        st.markdown(f"**{c['kind'].replace('_', ' ').capitalize()}.** {safe(c['text'])} :gray[({', '.join(c['citations'])})]")
    if not r["claims"]:
        st.info("There is not enough evidence for an answer.")
    if r["off"]:
        st.caption(f"Written by the fixed plan, without Gemini ({safe(r['off'])}).")
    else:
        st.caption(f"Written by {r['written_by']}. Every number and name was checked against the cited tool results.")
    used = list(dict.fromkeys(i for c in r["claims"] for i in c["citations"]))
    if used:
        with st.expander(f"Evidence ({', '.join(used)})"):
            for i in used:
                st.markdown(f"**{i}**: `{box.evidence[i]['tool']}`")
                st.json(box.evidence[i]["result"], expanded=1)


def score_chart(box: Toolbox):
    s = box.scores.groupby("window_start").score.max()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="5min"), fill_value=0)
    lv = s.map(forest.level)
    fig = go.Figure([go.Bar(x=s.index[lv == k], y=s[lv == k], name=k, marker_color=GRAY if k == "Normal" else COLOR[k], width=4.4 * 60_000, hovertemplate="%{x|%H:%M}: %{y:.2f}<extra>" + k + "</extra>") for k in COLOR if (lv == k).any()])
    fig.add_hline(y=forest.CRITICAL, line_dash="dot", line_color=COLOR["Critical"], annotation_text="Critical", annotation_position="top left")
    fig.add_hline(y=forest.SUSPICIOUS, line_dash="dot", line_color=COLOR["Suspicious"], annotation_text="Suspicious", annotation_position="top left")
    return look(fig, y="Failure score", yaxis_range=[0, 1.05], showlegend=True)


def shap_chart(reasons: list[dict]):
    r = reasons[::-1]
    fig = go.Figure(go.Bar(x=[x["effect"] for x in r], y=[f"{x['message'][:60]}{'…' if len(x['message']) > 60 else ''} ({x['count']}×)" for x in r], orientation="h",
                           marker_color=["#ec4647" if x["effect"] > 0 else "#257de0" for x in r], text=[f"{x['effect']:+.2f}" for x in r], hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    return look(fig, 70 + 38 * len(r), showlegend=False, xaxis_title="Raised (+) or lowered (−) the failure score")


def response_chart(x: dict):
    """Response time per minute against its usual value. Problems and short spikes differ in shape, not only in colour."""
    t = x["table"]
    v = with_gaps(t.value)
    fig = go.Figure([go.Scatter(x=v.index, y=v, name="95th percentile per minute", mode="lines", line=dict(width=2, color=SERIES[0])),
                     go.Scatter(x=(u := with_gaps(t.usual.dropna())).index, y=u, name="Usual value", mode="lines", line=dict(width=2, color="#6b6a66", dash="dot"))])
    for real, name, symbol, color in ((True, "Real problem", "triangle-up", COLOR["Critical"]), (False, "Short spike, no alarm", "circle-open", "#6b6a66")):
        hit = pd.concat([t[t.slow & (t.index >= p["start"]) & (t.index < p["end"])] for p in x["periods"] if p["real"] == real] or [t[:0]])
        if len(hit):
            fig.add_trace(go.Scatter(x=hit.index, y=hit.value, name=name, mode="markers", marker=dict(size=11, symbol=symbol, color=color, line=dict(width=2, color=color))))
    return look(fig, y="Response time (ms)", hovermode="x unified", showlegend=True, yaxis_rangemode="tozero")


def stuck_table(box: Toolbox):
    st.dataframe(pd.DataFrame([{"Virtual machine": x["id"], "Started at": f"{x['start']:%H:%M:%S}", "Alarm at": f"{x['alarm']:%H:%M:%S}", "Usual (s)": round(x["usual_s"], 1), "Alarm after (s)": round(x["limit_s"], 1),
                                "Start took (s)": "not finished" if x["took_s"] is None else f"{x['took_s']:.1f}", "Line": x["line_no"]} for x in box.stuck]), hide_index=True, width="stretch")


def truth(name: str):
    """Only for real demo logs, and only on request."""
    answer = json.loads((DEMO / "answers.json").read_text()).get(name)
    if answer and st.toggle("Show what really happened", help="From the dataset's failure labels. The agents never see this."):
        if "failed_vms" in answer:
            st.info(f"The dataset marks {len(answer['failed_vms'])} virtual machines as failed: " + ", ".join(f"{v[:8]} (started {t[11:]})" for v, t in answer["failed_vms"].items()) + "." if answer["failed_vms"]
                    else "The dataset has no failure labels for this period. The outage is visible in the log, but nobody has confirmed its cause.")
            return
        st.info(f"The first recorded failure line came at {pd.Timestamp(answer['failure_start']):%d %b %Y, %H:%M} UTC." if answer["failure_start"]
                else "No failure was recorded during this log or in the 3 hours after it.")


def analysis(box: Toolbox, use_llm: bool, name: str):
    if st.button("Run the agents", type="primary"):
        st.session_state.result = run_agents(box, use_llm)
    elif "result" in st.session_state:
        steps = st.session_state.result["steps"]
        with st.expander(f"What the agents did: {sum('tool' in s for s in steps)} tool calls"):
            for x in steps:
                show_step(x)
    r = st.session_state.get("result")
    if not r:
        show_limits(box, "before")
        st.info("The Detective gets this log and a set of tools, and decides itself which ones to use. Click **Run the agents**.")
        return
    level = box.level                                             # follows limits added after the run
    why = "; ".join(f["why"] for f in box.findings[:3]) or "No tool found a problem."
    with st.container(border=True):
        st.markdown(f"<span style='background:{COLOR[level]};color:white;padding:6px 16px;border-radius:8px;font-size:1.3rem;font-weight:700'>{ICON[level]} {level}</span>", unsafe_allow_html=True)
        st.markdown(safe(why))
        if box.findings:
            first = min(box.findings, key=lambda f: f["at"])
            st.markdown(f"**First sign:** {first['at']:%d %b %Y, %H:%M} ({safe(first['why'])})")
    truth(name)
    show_limits(box, "after")
    st.subheader("What the Advisor says")
    show_claims(box, r)
    if box.log.kind == "bgl" and hasattr(box, "scores"):
        st.subheader("Failure score from the Random Forest")
        st.plotly_chart(score_chart(box), width="stretch", key="score")
    if box.stuck:
        st.subheader("Virtual machines that got stuck while starting")
        st.caption("The alarm comes when the usual start time has run out, while the machine is still stuck.")
        stuck_table(box)
    judged = {c: x for c, x in box.response.items() if x["table"].usual.notna().any()}
    if judged:
        st.subheader("Response time")
        order = sorted(judged, key=lambda c: (-sum(p["real"] for p in judged[c]["periods"]), -len(judged[c]["periods"]), c))
        st.plotly_chart(response_chart(judged[st.selectbox("Component", order) if len(order) > 1 else order[0]]), width="stretch", key="response")
    if box.anomalies:
        st.subheader("Anomalies")
        order = box.ranked()
        pick = st.selectbox("Anomaly", order, format_func=lambda a: f"{a['id']}: {a['level'] if a['level'] != 'Normal' else 'No alarm'}, {a['start']:%H:%M} to {a['end']:%H:%M}, {a['component']}")
        st.markdown(safe(pick["why"]))
        if pick["peak_row"] is not None:
            why = box.explain_anomaly(pick["id"])["reasons"]
            if why:
                st.markdown("**Why the model flagged it (SHAP)**")
                st.plotly_chart(shap_chart(why), width="stretch", key="shap")
        ev = box.log.events
        part = ev[(ev.ts >= pick["start"]) & (ev.ts < pick["end"]) & ev.component.isin(pick["components"])]
        title = "Log lines of this anomaly (first 200)"
        if pick["kind"] == "traffic_drop":
            part, title = ev[(ev.ts < pick["start"]) & ev.component.isin(pick["components"])].tail(50), f"Last log lines of {pick['component']} before they almost stopped"
        with st.expander(title):
            st.dataframe(part[["line_no", "ts", "component", "level", "message"]].head(200), hide_index=True, width="stretch")


def chat(box: Toolbox, use_llm: bool):
    st.caption("Give your own limit in plain words, or ask anything about this log. The Assistant picks the tools it needs.")
    talk = st.session_state.setdefault("chat", [])
    cpu = "cpu_percent" in set(box.log.metrics.metric)
    ideas = ["My CPU will crash if it goes beyond 80%. Are there any early warnings in my log?" if cpu else "Did any virtual machine get stuck while starting?" if box.log.kind == "openstack" else "Warn me if there are more than 20 error lines at once. Any early warnings?",
             "Which component had a problem first?", "What should I do next?"]
    cols = st.columns(len(ideas))
    asked = next((q for c, q in zip(cols, ideas) if c.button(q, width="stretch")), None)
    for t in talk:
        with st.chat_message("user"):
            st.text(t["question"])
        with st.chat_message("assistant"):
            with st.expander(f"{sum('tool' in s for s in t['result']['steps'])} tool calls"):
                for x in t["result"]["steps"]:
                    show_step(x)
            show_claims(box, t["result"])
    q = st.chat_input("Ask about this log") or asked
    if q:
        with st.chat_message("user"):
            st.text(q)
        with st.chat_message("assistant"):
            r = run_agents(box, use_llm, q, [{"question": t["question"], "answer": " ".join(c["text"] for c in t["result"]["claims"])} for t in talk])
        talk.append({"question": q, "result": r})
        st.rerun()
    if box.limits:
        st.subheader("Your limits")
        show_limits(box, "chat")


# ---------- about ----------
@st.cache_data(show_spinner="Reading 4.7 million lines")
def bgl_days() -> pd.DataFrame | None:
    path = PROCESSED / "bgl_events.parquet"
    if not path.exists():
        return None
    ev = pd.read_parquet(path, columns=["ts", "is_error"])
    return ev.groupby(ev.ts.dt.floor("D")).is_error.agg(lines="size", errors="sum")


def about():
    st.subheader("The agents and their tools")
    st.markdown("An agent is an LLM with a goal and tools. It chooses a tool, reads the result, and decides what to do next. The numbers always come from the tools.")
    st.dataframe(pd.DataFrame([{"Tool": n, "What it does": d[0], "Used by": ", ".join(a for a, s in AGENTS.items() if n in s["tools"])} for n, d in SPECS.items()]), hide_index=True, width="stretch")
    st.subheader("Detection model, final test")
    st.markdown("Random Forest, trained on days 1 to 90 of the BGL supercomputer log and tested once on the days after that, with 362 failures.")
    st.dataframe(pd.DataFrame({"": ["Precision", "Recall", "F1", "False alarms per day"], "Random Forest": ["0.908", "0.997", "0.950", "0.29"], "Our statistical filter": ["0.732", "0.920", "0.815", "0.98"]}), hide_index=True)
    st.markdown("""
- It recognises failure types it has seen. New kinds of messages are the job of `find_new_messages`.
- It detects failures as they start; it does not predict them. Its early-warning rate is no better than chance.
- Early warnings come from your own limits and from new messages. The limit check was tested on simulated values only.
- Logs other than BGL get statistical checks, because no model was trained for them: more errors than usual, log lines that almost stop, and slow responses.
""")
    st.subheader("OpenStack checks")
    st.markdown("""
- The stuck-machine alarm found 4 of the 4 labelled failures, with 1 other alarm, in about 29.5 hours of logs. That other machine was also slow.
- For those 4 failures, it came 13 to 34 seconds before the slow start finished. It warns while the problem is happening; it does not predict it.
- Four failures are few, and the limits were set by hand on this same data, so this is not an independent test.
""")
    if st.toggle("Show the full BGL training data"):
        d = bgl_days()
        if d is None:
            st.info("The parsed BGL file is not on this machine.")
        else:
            st.markdown(f"{d.lines.sum():,} lines, {d.errors.sum():,} of them error lines, from {d.index.min():%d %b %Y} to {d.index.max():%d %b %Y}.")
            st.plotly_chart(look(go.Figure(go.Bar(x=d.index, y=d.errors, marker_color=SERIES[0])), y="Error lines per day (log scale)", yaxis_type="log"), width="stretch", key="days")


# ---------- page ----------
st.title("LogPulse")
st.write("Give it a log and your own limits. The agents look for problems and early warnings, and back every statement with evidence.")

with st.sidebar:
    st.header("Log")
    source = st.radio("Source", ["Demo log", "Upload a file", "Paste lines"], label_visibility="collapsed")
    text, name = "", "pasted lines"
    if source == "Demo log":
        name = CASES[st.selectbox("Example", list(CASES))]
        text = (SAMPLES / "OpenStack_2k.log" if name == "openstack" else DEMO / f"{name}.log").read_text(encoding="utf-8")
        st.caption("Made-up log. It shows how the system works, not how accurate it is." if "synthetic" in name else "Real log lines. Answer labels are removed or ignored.")
        st.download_button("Download this log", text, f"{name}.log", width="stretch")
    elif source == "Upload a file":
        up = st.file_uploader("Text, JSON lines or CSV with timestamps", type=["log", "txt", "json", "jsonl", "csv"])
        if up:
            text, name = up.getvalue().decode("utf-8", errors="replace"), up.name
    else:
        text = st.text_area("Log lines with timestamps", height=200)

if not text.strip():
    st.info("Choose a log on the left.")
    st.stop()
if st.session_state.get("text") != text:
    for k in ("box", "result", "chat"):
        st.session_state.pop(k, None)
    try:
        with st.spinner("The Parser is reading the log"):
            st.session_state.box = Toolbox(read(text, name))
        st.session_state.text = text
    except BadInput as e:
        st.session_state.pop("text", None)
        st.error(str(e))
        st.stop()
box = st.session_state.box

with st.sidebar:
    st.header("My limits")
    limits_form(box)
    st.header("Settings")
    use_llm = st.toggle("Use Gemini", value=True, help="Sends tool results, including log lines, to Google. Off: the tools run in a fixed order.")

page = st.segmented_control("Page", ["1 Explore the log", "2 Agent analysis", "3 Ask", "About"], default="1 Explore the log", label_visibility="collapsed") or "1 Explore the log"
if page.startswith("1"):
    explore(box)
elif page.startswith("2"):
    analysis(box, use_llm, name)
elif page.startswith("3"):
    chat(box, use_llm)
else:
    about()
