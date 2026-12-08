"""Investigate: chat with the Milestone 3 agents about the live run and the log's history."""
import re

import streamlit as st

from logpulse.early_warning import store
from logpulse.investigate.agents import ask

WHO = {"Retriever": "📚", "Correlator": "🔗", "Web Researcher": "🌐", "Skeptic": "⚖️"}
KIND = {"answer": "Answer", "risk": "Risk", "what_happened": "What happened", "past": "Before", "possible_cause": "Possible cause",
        "possible_fix": "Found online", "next_step": "Next step"}

st.set_page_config(page_title="LogPulse: investigate", page_icon="💬", layout="wide")
st.title("Investigate")
st.caption("Ask about the warnings and the log. The agents search the knowledge base (message types, past incidents, chains of "
           "events), correlate the warning with similar past incidents, look the messages up online, and answer with evidence.")


def safe(text) -> str:
    return re.sub(r"([\\`*_{}\[\]<>#|~$:])", r"\\\1", str(text).replace("\n", " "))


@st.cache_resource
def connection():
    return store.open_connection()


try:
    conn = connection()
    runs = [r["run_id"] for r in store.runs(conn)]
except Exception as e:
    st.error(f"Cannot reach the database: {e}. Start it with `docker compose up -d`.")
    st.stop()

pending = st.session_state.pop("ask", None)
if pending:
    st.session_state.focus = pending["warning_id"]          # follow-up questions stay on the clicked warning
with st.sidebar:
    run_id = st.selectbox("Live run", runs or [None], index=runs.index(pending["run_id"]) if pending and pending["run_id"] in runs else 0)
    use_llm = st.toggle("Use Gemini", value=True, help="Sends the evidence (message texts, counts, times) to Google.")
    use_web = st.toggle("Search the web", value=True, help="Sends only cleaned message text: no numbers, addresses or midplane names.")
    if st.button("Clear the chat"):
        st.session_state.pop("talk", None)
        st.session_state.pop("focus", None)

talk = st.session_state.setdefault("talk", [])


def show(t: dict):
    with st.chat_message("user"):
        st.text(t["question"])
    with st.chat_message("assistant"):
        r = t["result"]
        with st.expander(f"{len(r['steps'])} agent steps"):
            for s in r["steps"]:
                st.markdown(f"{WHO.get(s['agent'], '🤖')} **{s['agent']}** " + (f"`{s['tool']}` → {s['evidence']}: {safe(s['why'])}" if "tool" in s else safe(s["note"])))
        for c in r["claims"]:
            st.markdown(f"**{KIND.get(c['kind'], c['kind'])}:** {safe(c['text'])} <sub>{', '.join(c['citations'])}</sub>", unsafe_allow_html=True)
        if not r["claims"]:
            st.info("No claim passed the evidence check.")
        web = next((e["result"] for e in r["evidence"].values() if e["tool"] == "search_web"), None)
        if web and "sources" in web:
            st.markdown("**Sources found online** (not verified fixes): " + " · ".join(f"[{safe(s['title'])}]({s['url']})" for s in web["sources"]))
        elif web:
            st.caption(web["error"])
        with st.expander("Evidence"):
            st.json(r["evidence"], expanded=False)
        if r["dropped"]:
            with st.expander(f"{len(r['dropped'])} claims dropped by the Skeptic"):
                for c in r["dropped"]:
                    st.markdown(f"- {safe(c['text'])} — *{safe(c['reason'])}*")
        st.caption(f"Written by: {r['written_by']}")


for t in talk:
    show(t)
ideas = ["Which midplane is at risk right now, and why?", "Has this happened before, and what followed?", "What should I do about the latest warning?"]
cols = st.columns(len(ideas))
clicked = next((q for c, q in zip(cols, ideas) if c.button(q, width="stretch")), None)
question = (pending or {}).get("question") or st.chat_input("Ask about the warnings or the log") or clicked
if question:
    with st.spinner("The agents are investigating"):
        earlier = [{"question": t["question"], "answer": " ".join(c["text"] for c in t["result"]["claims"])} for t in talk]
        result = ask(conn, question, run_id, earlier, use_llm, use_web, st.session_state.get("focus"))
    talk.append({"question": question, "result": result})
    st.rerun()
