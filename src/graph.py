from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt
from tenacity import retry, stop_after_attempt, wait_exponential

from src.analytics import (
    aggregate_skills_and_evp,
    compute_compensation_metrics,
    compute_demand_and_recency,
)
from src.logger import ScoutAuditLogger
from src.schemas import (
    AgentState,
    BatchSkillExtraction,
    ClarificationCheck,
    MarketBrief,
    SearchPlan,
)
from src.tools import deduplicate_postings, resolve_country_code, search_adzuna_jobs

load_dotenv()

MIN_POSTINGS_THRESHOLD = 15
MAX_SEARCH_ATTEMPTS = 3  # 1 initial search + up to 2 broadenings
BATCH_SIZE = 20          # Complete job records per parallel batch worker

audit_logger = ScoutAuditLogger()


def _get_reasoning_llm() -> ChatGroq:
    return ChatGroq(
        model=os.getenv("GROQ_REASONING_MODEL", "openai/gpt-oss-120b"),
        temperature=0.1,
        max_tokens=4096,
    )


def _get_extraction_llm() -> ChatGroq:
    return ChatGroq(
        model=os.getenv("GROQ_EXTRACTION_MODEL", "openai/gpt-oss-20b"),
        temperature=0.0,
        max_tokens=4096,
    )


def _extract_token_usage(raw_msg: Any) -> tuple[int, int]:
    """Safely extracts (prompt_tokens, completion_tokens) from LangChain AIMessage metadata."""
    if raw_msg is None:
        return 0, 0
    meta = getattr(raw_msg, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or getattr(raw_msg, "usage_metadata", {}) or {}
    prompt_t = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    comp_t = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return prompt_t, comp_t


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
def _call_structured_with_retry(llm: ChatGroq, schema: Any, messages: list[Any]) -> dict[str, Any]:
    structured_llm = llm.with_structured_output(schema, include_raw=True)
    return structured_llm.invoke(messages)


def _invoke_structured_logged(
    llm: ChatGroq,
    schema: Any,
    messages: list[Any],
    *,
    run_id: str,
    node_name: str,
) -> Any:
    """Invokes structured LLM output with retries and logs latency/tokens/errors to SQLite."""
    t0 = time.perf_counter()
    model_name = getattr(llm, "model_name", "unknown")
    try:
        result = _call_structured_with_retry(llm, schema, messages)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_msg = result.get("raw")
        parsed = result.get("parsed")
        if parsed is None:
            raise ValueError(f"Structured output parsing returned None: {result.get('parsing_error')}")
        prompt_t, comp_t = _extract_token_usage(raw_msg)
        audit_logger.log_llm_call(
            run_id=run_id,
            node_name=node_name,
            model_name=model_name,
            latency_ms=latency_ms,
            status="ok",
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
        )
        return parsed
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        audit_logger.log_llm_call(
            run_id=run_id,
            node_name=node_name,
            model_name=model_name,
            latency_ms=latency_ms,
            status="error",
            detail=f"{type(exc).__name__}: {exc}",
        )
        raise


# =====================================================================
# NODE 1: Intake & Ambiguity Detection
# =====================================================================

def intake_node(state: AgentState) -> dict[str, Any]:
    """
    Parses the initial hiring request and determines if 1-3 clarifying
    questions are required before searching.
    """
    run_id = state.get("run_id") or str(uuid.uuid4())
    raw_request = state["raw_request"].strip()
    llm = _get_reasoning_llm()

    sys_prompt = (
        "You are an expert Talent Market Scout assisting a Joveo Customer Success Manager. "
        "Analyze the user's hiring request to decide if it is clear enough to search a live jobs API.\n"
        "Rules:\n"
        "1. Mark is_clear=True if the request specifies BOTH a concrete role specialization "
        "(e.g., 'Data Analyst', 'Senior Python Backend Engineer', 'Registered Nurse') AND a specific "
        "target city/metro or explicit Remote + country (e.g., 'Bangalore', 'Austin, TX', 'Remote US').\n"
        "2. Mark is_clear=False if the role is too generic (e.g., 'Engineer', 'Manager', 'Consultant') "
        "OR the location is missing or ambiguous (e.g., 'Texas' without clarifying statewide vs specific city, "
        "or 'Remote' without specifying country/region).\n"
        "3. When is_clear=False, generate 1 to 3 short, high-impact clarifying questions."
    )

    check: ClarificationCheck = _invoke_structured_logged(
        llm,
        ClarificationCheck,
        [SystemMessage(content=sys_prompt), HumanMessage(content=f"Hiring request: {raw_request}")],
        run_id=run_id,
        node_name="intake_node",
    )

    country_code = resolve_country_code(check.inferred_location, fallback=check.inferred_country_code)

    return {
        "run_id": run_id,
        "clarification_needed": not check.is_clear,
        "clarification_questions": check.questions[:3] if not check.is_clear else [],
        "normalized_role": check.inferred_role or raw_request,
        "normalized_location": check.inferred_location or "",
        "country_code": country_code,
        "work_mode": check.inferred_work_mode,
        "seniority": check.inferred_seniority,
        "search_attempt": 0,
        "broadening_notes": [],
        "raw_postings": [],
        "deduped_postings": [],
        "api_errors": [],
    }


def route_after_intake(state: AgentState) -> str:
    """Conditional edge: pause for clarification if ambiguous, else proceed to planning."""
    if state.get("clarification_needed") and state.get("clarification_questions"):
        return "clarify_node"
    return "plan_search_node"


# =====================================================================
# NODE 2: Human-in-the-Loop Clarification Pause
# =====================================================================

def clarify_node(state: AgentState) -> dict[str, Any]:
    """
    Pauses execution via LangGraph interrupt() so the user can answer 1-3
    clarifying questions, then merges the user's response into normalized fields.
    """
    run_id = state["run_id"]
    questions = state.get("clarification_questions", [])
    user_reply = interrupt(
        {
            "type": "clarification_required",
            "questions": questions,
            "original_request": state["raw_request"],
        }
    )

    reply_text = str(user_reply or "").strip()
    if not reply_text:
        return {
            "user_clarification_answer": "(No additional details provided; proceeded with defaults.)",
            "clarification_needed": False,
        }

    llm = _get_reasoning_llm()
    merge_prompt = (
        "Update the normalized hiring parameters using the original request, the clarifying questions asked, "
        "and the user's reply. Set is_clear=True and keep questions empty."
    )
    merged: ClarificationCheck = _invoke_structured_logged(
        llm,
        ClarificationCheck,
        [
            SystemMessage(content=merge_prompt),
            HumanMessage(
                content=(
                    f"Original request: {state['raw_request']}\n"
                    f"Questions asked: {json.dumps(questions)}\n"
                    f"User answer: {reply_text}"
                )
            ),
        ],
        run_id=run_id,
        node_name="clarify_node",
    )

    resolved_loc = merged.inferred_location or state.get("normalized_location", "")
    resolved_cc = resolve_country_code(resolved_loc, fallback=merged.inferred_country_code)

    return {
        "user_clarification_answer": reply_text,
        "clarification_needed": False,
        "normalized_role": merged.inferred_role or state["normalized_role"],
        "normalized_location": resolved_loc,
        "country_code": resolved_cc,
        "work_mode": merged.inferred_work_mode,
        "seniority": merged.inferred_seniority,
    }


# =====================================================================
# NODE 3: Search Planning & Tool-Calling Execution
# =====================================================================

def plan_search_node(state: AgentState) -> dict[str, Any]:
    """Drafts an initial search plan (primary title, variants, location, recency)."""
    run_id = state["run_id"]
    llm = _get_reasoning_llm()
    sys_prompt = (
        "Create a focused job search plan for the Adzuna Jobs API. "
        "Provide a clean primary_query (standard job title without noise words), "
        "1-2 realistic title_variants, the target location, 2-letter country_code, "
        "max_days_old (default 30), and target_postings (default 100)."
    )
    user_msg = (
        f"Role: {state['normalized_role']}\n"
        f"Location: {state['normalized_location']}\n"
        f"Country Code: {state['country_code']}\n"
        f"Seniority: {state.get('seniority', 'unspecified')}\n"
        f"Work Mode: {state.get('work_mode', 'unspecified')}"
    )
    plan: SearchPlan = _invoke_structured_logged(
        llm,
        SearchPlan,
        [SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)],
        run_id=run_id,
        node_name="plan_search_node",
    )

    plan_dict = plan.model_dump()
    plan_dict["country_code"] = resolve_country_code(plan.location, fallback=state["country_code"])

    return {
        "search_plan": plan_dict,
        "search_attempt": 1,
    }


def execute_search_node(state: AgentState) -> dict[str, Any]:
    """
    Uses a tool-bound LLM to invoke search_adzuna_jobs for the current search plan,
    collects results across queries, deduplicates postings, and logs dropped duplicates.
    """
    run_id = state["run_id"]
    plan = state["search_plan"]
    attempt = state.get("search_attempt", 1)
    llm = _get_reasoning_llm()
    llm_with_tools = llm.bind_tools([search_adzuna_jobs])

    tool_prompt = (
        "Call `search_adzuna_jobs` to gather real job postings for this search plan. "
        "Call the tool for the primary_query, and if title_variants are provided, call it for "
        "up to 2 distinct variants so we capture market coverage.\n"
        f"Plan: {json.dumps(plan)}"
    )

    t0 = time.perf_counter()
    try:
        ai_msg = llm_with_tools.invoke(
            [
                SystemMessage(content="You execute job market searches strictly via the provided tool."),
                HumanMessage(content=tool_prompt),
            ]
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        prompt_t, comp_t = _extract_token_usage(ai_msg)
        audit_logger.log_llm_call(
            run_id=run_id,
            node_name=f"execute_search_node_attempt_{attempt}",
            model_name=getattr(llm, "model_name", "unknown"),
            latency_ms=latency_ms,
            status="ok",
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
        )
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        audit_logger.log_llm_call(
            run_id=run_id,
            node_name=f"execute_search_node_attempt_{attempt}",
            model_name=getattr(llm, "model_name", "unknown"),
            latency_ms=latency_ms,
            status="fallback",
            detail=f"Tool binding call failed, using direct fallback: {exc}",
        )
        tool_calls = []

    accumulated_raw = list(state.get("raw_postings", []))
    errors = list(state.get("api_errors", []))

    if not tool_calls:
        tool_calls = [
            {
                "name": "search_adzuna_jobs",
                "args": {
                    "query": plan["primary_query"],
                    "location": plan["location"],
                    "country_code": plan["country_code"],
                    "max_days_old": plan.get("max_days_old", 30),
                    "max_results": plan.get("target_postings", 100),
                },
                "id": f"fallback_call_{attempt}",
            }
        ]

    for tc in tool_calls[:3]:
        args = dict(tc.get("args", {}))
        args.setdefault("location", plan["location"])
        args.setdefault("country_code", plan["country_code"])
        args.setdefault("max_days_old", plan.get("max_days_old", 30))
        args["max_results"] = min(150, int(args.get("max_results", 100)))

        result = search_adzuna_jobs.invoke(args)
        if result.get("errors"):
            errors.extend(result["errors"])
        accumulated_raw.extend(result.get("postings", []))

    deduped, dropped = deduplicate_postings(accumulated_raw)
    audit_logger.log_duplicates(run_id=run_id, dropped_records=dropped)

    return {
        "raw_postings": accumulated_raw,
        "deduped_postings": deduped,
        "api_errors": errors,
    }


def broaden_search_node(state: AgentState) -> dict[str, Any]:
    """
    Broadens the search plan (wider job title, broader geography, or 60-day window)
    when deduplicated postings fall below MIN_POSTINGS_THRESHOLD.
    """
    run_id = state["run_id"]
    attempt = state.get("search_attempt", 1)
    current_plan = state["search_plan"]
    llm = _get_reasoning_llm()

    broaden_prompt = (
        f"Our previous search (attempt {attempt}) only returned {len(state.get('deduped_postings', []))} "
        f"unique postings (target minimum: {MIN_POSTINGS_THRESHOLD}). "
        "Broaden the search plan so we capture enough market signal:\n"
        "- On retry 1: generalize niche title modifiers (e.g., drop seniority/stack prefixes) and expand max_days_old to 60.\n"
        "- On retry 2: broaden location to the wider state/region or country level while keeping the core role family."
    )

    new_plan: SearchPlan = _invoke_structured_logged(
        llm,
        SearchPlan,
        [
            SystemMessage(content=broaden_prompt),
            HumanMessage(content=f"Previous plan: {json.dumps(current_plan)}"),
        ],
        run_id=run_id,
        node_name=f"broaden_search_node_retry_{attempt}",
    )

    plan_dict = new_plan.model_dump()
    plan_dict["country_code"] = resolve_country_code(new_plan.location, fallback=current_plan["country_code"])

    notes = list(state.get("broadening_notes", []))
    notes.append(
        f"Retry {attempt}: Broadened query from '{current_plan['primary_query']}' ({current_plan['location']}) "
        f"to '{plan_dict['primary_query']}' ({plan_dict['location']}, {plan_dict['max_days_old']}d window)."
    )

    return {
        "search_plan": plan_dict,
        "search_attempt": attempt + 1,
        "broadening_notes": notes,
    }


# =====================================================================
# CONDITIONAL EDGE & MAP-REDUCE FAN-OUT (LangGraph Send API)
# =====================================================================

def route_after_search(state: AgentState) -> str | list[Send]:
    """
    Decision 2: If postings are sparse and we have retries left (max 2 broadenings),
    loop back to broaden_search_node. Otherwise, fan out complete record batches via Send().
    """
    deduped = state.get("deduped_postings", [])
    attempt = state.get("search_attempt", 1)

    if len(deduped) < MIN_POSTINGS_THRESHOLD and attempt < MAX_SEARCH_ATTEMPTS:
        return "broaden_search_node"

    if not deduped:
        return "reduce_and_brief_node"

    # Pass run_id into each parallel worker payload so batch logs tie back to the run
    return [
        Send(
            "extract_batch_node",
            {
                "run_id": state["run_id"],
                "batch_index": idx // BATCH_SIZE + 1,
                "batch": deduped[idx : idx + BATCH_SIZE],
            },
        )
        for idx in range(0, len(deduped), BATCH_SIZE)
    ]


def extract_batch_node(worker_state: dict[str, Any]) -> dict[str, Any]:
    """
    Parallel Map Worker: Extracts normalized skills, work_mode, and EVP signals
    from a batch of up to 20 complete job postings.
    """
    batch = worker_state.get("batch", [])
    run_id = worker_state.get("run_id", "unknown")
    batch_idx = worker_state.get("batch_index", 0)
    if not batch:
        return {"batch_extractions": []}

    compact_records = [
        {
            "posting_id": p["id"],
            "title": p["title"],
            "description": p["description"],
        }
        for p in batch
    ]

    llm = _get_extraction_llm()
    sys_prompt = (
        "Extract structured hiring signals from each job posting in the JSON list.\n"
        "For each posting:\n"
        "1. `posting_id`: copy the exact ID.\n"
        "2. `skills`: list specific technical skills, tools, frameworks, or domain competencies required "
        "(use standard canonical names like 'PostgreSQL', 'Python', 'AWS', 'Kubernetes', 'SQL', 'Excel').\n"
        "3. `work_mode`: 'remote', 'hybrid', 'onsite', or 'unspecified'.\n"
        "4. `perks_and_evp`: notable benefits or employer selling points if mentioned (max 3)."
    )

    try:
        extracted: BatchSkillExtraction = _invoke_structured_logged(
            llm,
            BatchSkillExtraction,
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=json.dumps(compact_records)),
            ],
            run_id=run_id,
            node_name=f"extract_batch_node_{batch_idx}",
        )
        return {"batch_extractions": [item.model_dump() for item in extracted.items]}
    except Exception as exc:
        audit_logger.log_llm_call(
            run_id=run_id,
            node_name=f"extract_batch_node_{batch_idx}",
            model_name=getattr(llm, "model_name", "unknown"),
            latency_ms=0.0,
            status="fallback",
            detail=f"Keyword fallback triggered: {exc}",
        )
        fallback_items = []
        common_terms = [
            "Python", "SQL", "Excel", "Tableau", "Power BI", "AWS", "Azure", "GCP",
            "Docker", "Kubernetes", "React", "Node.js", "Java", "Spark", "Snowflake",
            "PostgreSQL", "MySQL", "Machine Learning", "PyTorch", "TensorFlow", "Git",
        ]
        for rec in compact_records:
            text_lower = f"{rec['title']} {rec['description']}".lower()
            found = [t for t in common_terms if t.lower() in text_lower]
            wm = "remote" if "remote" in text_lower else ("hybrid" if "hybrid" in text_lower else "unspecified")
            fallback_items.append(
                {
                    "posting_id": rec["posting_id"],
                    "skills": found,
                    "work_mode": wm,
                    "perks_and_evp": [],
                }
            )
        return {"batch_extractions": fallback_items}


# =====================================================================
# NODE 4: Deterministic Reduce & Final Structured Brief Generation
# =====================================================================

def _render_brief_markdown(brief: MarketBrief) -> str:
    """Formats the validated MarketBrief Pydantic object into clean, client-ready Markdown."""
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook}**",
        f"> {brief.hiring_outlook_reason}",
        "",
        "## Evidence-Backed Market Insights",
    ]
    for item in brief.insights:
        lines.append(
            f"- **[{item.category}]** {item.finding} "
            f"*(`Confidence: {item.confidence}` | `{item.supporting_postings_count} postings`)*"
        )

    rec = brief.recommendations
    lines.extend(
        [
            "",
            "## Campaign & Job Description Recommendations",
            f"- **Suggested Primary Job Title:** {rec.suggested_job_title}",
            f"- **Alternative Title Variants:** {', '.join(rec.alternative_titles) if rec.alternative_titles else 'None'}",
            f"- **Recommended Salary Band:** {rec.recommended_salary_band}",
            f"- **Top Skills to Lead JD With:** {', '.join(rec.top_skills_to_lead_with)}",
            f"- **Ad Positioning Angle:** {rec.ad_positioning_angle}",
            "",
            "## Run Notes & Methodology",
            f"- **Clarifying Questions Asked:** {'; '.join(brief.run_notes.clarifying_questions_asked) if brief.run_notes.clarifying_questions_asked else 'None'}",
            f"- **User Answers:** {brief.run_notes.user_answers}",
            f"- **Postings Analyzed:** {brief.run_notes.deduplicated_postings_analyzed} unique postings "
            f"(from {brief.run_notes.raw_postings_fetched} raw fetched across {brief.run_notes.search_attempts} search pass(es))",
            f"- **Search Broadening Applied:** {'Yes' if brief.run_notes.broadening_applied else 'No'}",
        ]
    )
    if brief.run_notes.assumptions_and_caveats:
        lines.append("- **Assumptions & Caveats:**")
        for note in brief.run_notes.assumptions_and_caveats:
            lines.append(f"  - {note}")

    return "\n".join(lines)


def reduce_and_brief_node(state: AgentState) -> dict[str, Any]:
    """
    Computes exact deterministic statistics in Python, passes the compact metrics
    payload to the LLM for structured MarketBrief synthesis, and renders Markdown.
    """
    run_id = state["run_id"]
    deduped = state.get("deduped_postings", [])
    raw_count = len(state.get("raw_postings", []))
    batch_exts = state.get("batch_extractions", [])

    comp_metrics = compute_compensation_metrics(deduped)
    demand_metrics = compute_demand_and_recency(deduped)
    skill_metrics = aggregate_skills_and_evp(deduped, batch_exts)

    metrics_bundle = {
        "role": state["normalized_role"],
        "location": state["normalized_location"],
        "demand": demand_metrics,
        "compensation": comp_metrics,
        "skills_and_evp": skill_metrics,
        "run_metadata": {
            "clarifying_questions_asked": state.get("clarification_questions", []),
            "user_answers": state.get("user_clarification_answer", "None (request was clear on intake)."),
            "raw_postings_fetched": raw_count,
            "deduplicated_postings_analyzed": len(deduped),
            "search_attempts": state.get("search_attempt", 1),
            "broadening_applied": len(state.get("broadening_notes", [])) > 0,
            "broadening_notes": state.get("broadening_notes", []),
            "api_errors": state.get("api_errors", []),
        },
    }

    llm = _get_reasoning_llm()
    sys_prompt = (
        "You are a senior Joveo Customer Success Analyst writing an evidence-backed Talent Market Brief.\n"
        "Use ONLY the exact numbers in the provided metrics JSON—never invent statistics.\n"
        "Apply these deterministic Confidence Tag rules strictly on EVERY insight:\n"
        "- High: >= 40 deduplicated postings backing the insight (and for Compensation, >= 30% salary disclosure rate).\n"
        "- Medium: 15 to 39 deduplicated postings (or >= 40 postings with 10-29% salary disclosure).\n"
        "- Low: < 15 deduplicated postings, < 10% salary disclosure, or relied on search broadening.\n"
        "Hiring Outlook must be strictly one of: 'Favourable', 'Competitive', or 'Hard to fill' with a crisp 1-line reason.\n"
        "Ensure `insights` covers Demand, Compensation, Skills, and Competition & Positioning, each with its exact `supporting_postings_count`."
    )

    brief: MarketBrief = _invoke_structured_logged(
        llm,
        MarketBrief,
        [
            SystemMessage(content=sys_prompt),
            HumanMessage(content=f"Computed Market Metrics:\n{json.dumps(metrics_bundle, indent=2)}"),],
        run_id=run_id,
        node_name="reduce_and_brief_node",
    )

    # Enforce exact audit numbers from state so LLM cannot drift on run_notes counts
    brief.run_notes.clarifying_questions_asked = state.get("clarification_questions", [])
    brief.run_notes.user_answers = state.get("user_clarification_answer", "None (request was clear on intake).")
    brief.run_notes.raw_postings_fetched = raw_count
    brief.run_notes.deduplicated_postings_analyzed = len(deduped)
    brief.run_notes.search_attempts = state.get("search_attempt", 1)
    brief.run_notes.broadening_applied = len(state.get("broadening_notes", [])) > 0

    brief_json = brief.model_dump()
    brief_md = _render_brief_markdown(brief)

    return {
        "computed_metrics": metrics_bundle,
        "market_brief_json": brief_json,
        "market_brief_markdown": brief_md,
    }


# =====================================================================
# GRAPH COMPILATION
# =====================================================================

def build_scout_graph():
    """Compiles the LangGraph StateGraph with InMemorySaver checkpointer."""
    builder = StateGraph(AgentState)

    builder.add_node("intake_node", intake_node)
    builder.add_node("clarify_node", clarify_node)
    builder.add_node("plan_search_node", plan_search_node)
    builder.add_node("execute_search_node", execute_search_node)
    builder.add_node("broaden_search_node", broaden_search_node)
    builder.add_node("extract_batch_node", extract_batch_node)
    builder.add_node("reduce_and_brief_node", reduce_and_brief_node)

    builder.add_edge(START, "intake_node")
    builder.add_conditional_edges(
        "intake_node",
        route_after_intake,
        {"clarify_node": "clarify_node", "plan_search_node": "plan_search_node"},
    )
    builder.add_edge("clarify_node", "plan_search_node")
    builder.add_edge("plan_search_node", "execute_search_node")

    builder.add_conditional_edges(
        "execute_search_node",
        route_after_search,
    )
    builder.add_edge("broaden_search_node", "execute_search_node")
    builder.add_edge("extract_batch_node", "reduce_and_brief_node")
    builder.add_edge("reduce_and_brief_node", END)

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)