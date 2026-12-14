# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, **Groq**, and the **Adzuna Jobs API** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown) for Customer Success Managers.

## Features
- **Explicit LangGraph StateGraph:** Typed `AgentState` with conditional routing for clarification (`interrupt()` / `Command(resume=...)`) and adaptive search broadening (up to 2 retries).
- **Tool-Calling Job Search:** Binds `search_adzuna_jobs` (`@tool`) to fetch live postings, paginate safely, and deduplicate listings by `(company, title, location)`.
- **Record-Based Parallel Map-Reduce (`Send` API):** Slices deduplicated postings into batches of 20 complete records so no posting is split mid-text, extracting canonical skills, work modes, and Employer Value Proposition (EVP) signals concurrently.
- **Deterministic Statistical Hygiene:** Computes annual normalized median salary, middle 50% IQR (25th–75th percentile), pay disclosure rate, posting recency, and per-posting skill frequency in Python—preventing LLM arithmetic hallucinations.
- **SQLite Audit & Debug Logging:** Logs dropped duplicate pointers and per-node LLM latency/token usage in `logs/scout_audit.db`.

## Setup
1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt