"""Live early warnings: what the early-warning agents publish to Postgres, refreshed every few seconds.

Start a live run in a terminal first:  python -m logpulse.early_warning.replay
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from logpulse.early_warning import store

LEVEL_COLOR = {"High": "#c62828", "Medium": "#b26a00", "Low": "#2e7d32"}
ICON = {"High": "🚨", "Medium": "⚠️", "Low": "ℹ️"}

st.set_page_config(page_title="LogPulse: live early warnings", page_icon="🚨", layout="wide")
st.title("Live early warnings")
st.caption("BGL supercomputer log, replayed as a live stream on days the model never saw. A warning means a failure within the hour "
           "is more likely than usual on that midplane. BGL failures are hard to foresee, so read the risk next to the usual rate.")


@st.cache_resource
def connection():
    return store.open_connection()


try:
    conn = connection()
    runs = store.runs(conn)
except Exception as e:                       # the database is not running
    st.error(f"Cannot reach the database: {e}. Start it with `docker compose up -d`.")
    st.stop()
if not runs:
    st.info("No live run yet. Start one in a terminal:  `python -m logpulse.early_warning.replay`")
    st.stop()

run_id = st.selectbox("Run", [r["run_id"] for r in runs], format_func=lambda r: next(f"{x['run_id']} ({x['source']}, {x['status']})" for x in runs if x["run_id"] == r))


def chain_table(chain: dict) -> pd.DataFrame:
    rows = [{"When": s["window"], "Message": e["message"][:120], "Count": e["count"], "Push towards failure": e["push"]}
            for s in chain["steps"] for e in s["events"]]
    rows += [{"When": "system, background", "Message": e["message"], "Count": e["count"], "Push towards failure": e["push"]} for e in chain["background"]]
    return pd.DataFrame(rows)


def show_warning(w: dict, live: bool):
    ev, r = w["evidence"], w["evidence"]["risk"]
    head = f"{ICON[w['level']]} **{w['level']}** · {w['component']} · since {w['opened_at']:%d %b %H:%M}" + ("" if live else f" · closed {w['closed_at']:%H:%M}")
    with st.expander(head, expanded=not live):
        st.write(w["summary"])
        c = st.columns(4)
        c[0].metric("Failure within the hour", f"{w['probability']:.1%}")
        c[1].metric("Usual rate", f"{r['usual_rate']:.1%}")
        c[2].metric("Times the usual rate", f"{w['lift']:.1f}×")
        c[3].metric("Similar past chains that failed", f"{r['similar_failed']} of {r['similar']}")
        st.markdown("**Chain of events** (from the Random Forest's decision paths)")
        st.dataframe(chain_table(ev["chain"]), hide_index=True, width="stretch")
        if r["closest"]:
            st.markdown("**Most similar past chains** (pgvector)")
            st.dataframe(pd.DataFrame(r["closest"]), hide_index=True, width="stretch")
        corr = ev["correlation"]
        st.markdown(f"**Correlation:** {corr['scope']}; midplanes at risk in this window: {', '.join(corr['midplanes_at_risk'])}; "
                    f"first to warn: {corr['first_to_warn']}" + (f"; shared messages: {'; '.join(m[:60] for m in corr['shared_messages'])}" if corr["shared_messages"] else ""))
        for a in w["actions"]:
            st.markdown(f"- **{a['problem']}**: {a['action']}")
        if st.button("Investigate in the chat", key=f"ask{w['id']}{live}"):
            st.session_state.ask = {"run_id": run_id, "warning_id": w["id"],
                                   "question": f"Why is {w['component']} at risk, has this happened before, and what can be done?"}
            st.switch_page("pages/2_Investigate.py")


@st.fragment(run_every="3s")
def live():
    run = next(r for r in store.runs(conn) if r["run_id"] == run_id)
    windows = store.run_windows(conn, run_id)
    warnings = store.run_warnings(conn, run_id)
    open_now = [w for w in warnings if w["closed_at"] is None]
    c = st.columns(5)
    c[0].metric("Log time", f"{run['clock']:%d %b, %H:%M}" if run["clock"] else "starting")
    c[1].metric("Status", run["status"])
    for col, lvl in zip(c[2:], ["High", "Medium", "Low"]):
        col.metric(f"Open {lvl}", sum(w["level"] == lvl for w in open_now))
    if not windows.empty:
        fig = go.Figure()
        fig.add_bar(x=windows.window_start, y=windows.errors, name="error lines", marker_color="#257de0")
        hit = windows[windows.top_risk.notna()]
        for lvl in ["Medium", "High"]:
            h = hit[hit.top_risk == lvl]
            fig.add_scatter(x=h.window_start, y=h.errors, mode="markers", name=f"{lvl} warning", marker=dict(color=LEVEL_COLOR[lvl], size=10, symbol="triangle-up"))
        fig.update_layout(height=260, margin=dict(l=0, r=10, t=28, b=0), plot_bgcolor="white", yaxis_title="Error lines per 5 min", yaxis_type="log",
                          legend=dict(orientation="h", y=1.15, x=0))
        st.plotly_chart(fig, width="stretch")
    st.subheader(f"Open warnings ({len(open_now)})")
    if not open_now:
        st.success("No open warning.")
    for w in sorted(open_now, key=lambda w: w["opened_at"]):
        show_warning(w, True)


live()

# Outside the live fragment, so an inspected warning stays open while the run goes on.
st.subheader("Earlier warnings")
closed = sorted((w for w in store.run_warnings(conn, run_id) if w["closed_at"] is not None), key=lambda w: w["opened_at"], reverse=True)
if not closed:
    st.caption("None yet.")
else:
    st.dataframe(pd.DataFrame([{"Level": w["level"], "Midplane": w["component"], "Opened": w["opened_at"], "Closed": w["closed_at"],
                                "Failure within the hour": f"{w['probability']:.1%}", "Times usual": w["lift"]} for w in closed]),
                 hide_index=True, width="stretch", height=240)
    pick = st.selectbox("Inspect", range(len(closed)), format_func=lambda i: f"{closed[i]['level']} · {closed[i]['component']} · {closed[i]['opened_at']:%d %b %H:%M}")
    show_warning(closed[pick], False)
