from __future__ import annotations

import json
import uuid
import os 
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from src.graph import build_scout_graph
from src.logger import ScoutAuditLogger

load_dotenv()

# Bridge Streamlit Community Cloud st.secrets into os.environ
for secret_key in (
    "GROQ_API_KEY",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
    "GROQ_REASONING_MODEL",
    "GROQ_EXTRACTION_MODEL",
):
    if secret_key in st.secrets and not os.getenv(secret_key):
        os.environ[secret_key] = str(st.secrets[secret_key])

st.set_page_config(page_title="Talent Market Scout Agent", page_icon="🧭", layout="wide")

if "graph" not in st.session_state:
    st.session_state.graph = build_scout_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "interrupt_questions" not in st.session_state:
    st.session_state.interrupt_questions = []
if "final_state" not in st.session_state:
    st.session_state.final_state = None

audit_logger = ScoutAuditLogger()

st.title("🧭 Talent Market Scout Agent")
st.caption("LangGraph HITL Market Intelligence for Joveo Customer Success Managers")

with st.form("request_form"):
    hiring_request = st.text_input(
        "Hiring Request",
        placeholder="e.g., Data Analyst, Bangalore  OR  Engineer, Texas",
    )
    submitted = st.form_submit_button("Scout Market", type="primary")

if submitted and hiring_request.strip():
    thread_id = str(uuid.uuid4())
    st.session_state.thread_id = thread_id
    st.session_state.interrupt_questions = []
    st.session_state.final_state = None

    config = {"configurable": {"thread_id": thread_id}, "max_concurrency": 3}
    with st.spinner("Analyzing request and scouting market..."):
        res = st.session_state.graph.invoke(
            {"run_id": thread_id, "raw_request": hiring_request.strip()},
            config=config,
        )
        snapshot = st.session_state.graph.get_state(config)
        if snapshot.next and "clarify_node" in snapshot.next:
            payload = snapshot.tasks[0].interrupts[0].value
            st.session_state.interrupt_questions = payload.get("questions", [])
        else:
            st.session_state.final_state = res

# Render Human-in-the-Loop Clarification Pause if triggered
if st.session_state.interrupt_questions and not st.session_state.final_state:
    st.warning("Clarification required before searching live job boards:")
    for idx, q in enumerate(st.session_state.interrupt_questions, 1):
        st.markdown(f"**{idx}. {q}**")

    with st.form("clarify_form"):
        clarify_reply = st.text_input(
            "Your Answer",
            placeholder="e.g., Senior Backend Software Engineer, hybrid in Austin, TX",
        )
        resumed = st.form_submit_button("Resume Market Scout", type="primary")

    if resumed:
        config = {"configurable": {"thread_id": st.session_state.thread_id}, "max_concurrency": 3}
        with st.spinner("Resuming graph, fetching postings, and running batch analysis..."):
            res = st.session_state.graph.invoke(Command(resume=clarify_reply), config=config)
            st.session_state.interrupt_questions = []
            st.session_state.final_state = res
            st.rerun()

# Render Final Brief & Audit Logs
if st.session_state.final_state:
    state = st.session_state.final_state
    brief_md = state.get("market_brief_markdown", "")
    brief_json = state.get("market_brief_json", {})

    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(brief_md)
    with col2:
        st.subheader("Export Brief")
        st.download_button(
            "Download JSON",
            data=json.dumps(brief_json, indent=2, ensure_ascii=False),
            file_name="talent_market_brief.json",
            mime="application/json",
        )
        st.download_button(
            "Download Markdown",
            data=brief_md,
            file_name="talent_market_brief.md",
            mime="text/markdown",
        )

    st.divider()
    with st.expander("🔍 Debug & Audit Logs (SQLite: Deduplication & LLM Activity)"):
        logs = audit_logger.fetch_run_summary(st.session_state.thread_id)
        st.markdown(f"**Dropped Duplicate Postings ({len(logs['dropped_duplicates'])}):**")
        if logs["dropped_duplicates"]:
            st.dataframe(logs["dropped_duplicates"], use_container_width=True)
        else:
            st.info("No duplicate postings were dropped in this run.")

        st.markdown(f"**LLM Node Execution Trace ({len(logs['llm_activity_logs'])} calls):**")
        if logs["llm_activity_logs"]:
            st.dataframe(logs["llm_activity_logs"], use_container_width=True)