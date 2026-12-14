# Talent Market Scout Agent — Technical Write-Up

## 1. Graph Architecture & State Design
The agent is implemented as an explicit `LangGraph` `StateGraph` backed by a typed `AgentState` (`TypedDict`). Separating deterministic numerical aggregation from LLM semantic reasoning ensures every statistic in the final brief is auditable:
- **Intake & Routing (`intake_node` $\rightarrow$ `route_after_intake`):** Evaluates whether role specialization and location granularity are unambiguous. Ambiguous requests (e.g., *"Engineer, Texas"*) route to `clarify_node`; specific requests (e.g., *"Data Analyst, Bangalore"*) route directly to `plan_search_node`.
- **Search & Broadening Loop (`plan_search_node` $\rightarrow$ `execute_search_node` $\rightarrow$ `route_after_search`):** Uses a tool-bound LLM (`@tool search_adzuna_jobs`) to query primary and variant titles, deduplicating results via normalized `(company, title, location)` fingerprints. If unique postings fall below 15, `broaden_search_node` widens title modifiers or geography up to **2 retries** before proceeding.
- **Record-Based Parallel Map-Reduce (`Send` API):** Whole posting records are sliced into batches of 20 (`postings[i:i+20]`) and dispatched concurrently to `extract_batch_node`, merging results via `Annotated[list, operator.add]`.
- **Deterministic Reduce & Synthesis (`reduce_and_brief_node`):** Python computes exact median salary, 25th–75th percentile IQR, pay disclosure %, recency buckets, and single-count-per-posting skill frequencies. The LLM receives only this compact verified metrics JSON to synthesize a Pydantic-validated `MarketBrief`.

## 2. Human-in-the-Loop (HITL) Pause & Resume
When `clarification_needed` is `True`, `clarify_node` invokes LangGraph's `interrupt()` primitive with 1–3 targeted questions and checkpoints state via `InMemorySaver` under a unique `thread_id`. When the user submits answers in Streamlit or the CLI, execution resumes via `Command(resume=user_reply)`, re-entering `clarify_node` cleanly, merging user constraints into `AgentState`, and continuing to search planning without losing prior state.

## 3. Honest Failure Modes & Edge Cases
- **Sparse Pay Disclosure:** In markets like India, >70% of job postings omit explicit salary fields. Rather than trusting algorithmic estimates (`salary_is_predicted="1"`), the agent excludes predicted salaries and surfaces low disclosure rates transparently with a `Low` confidence tag.
- **Cross-Company Reposting / Staffing Agencies:** Different recruiting agencies sometimes advertise the same underlying role under slightly altered titles, which exact `(company, title, location)` hashing cannot catch.
- **Free-Tier TPM Throttling:** High-volume queries (>200 postings) generate multiple parallel batches; `max_concurrency=3` and exponential backoff prevent Groq `429` bursts at the cost of a few seconds of latency.

## 4. What's Next (With More Time)
1. **Embedding-Based Near-Duplicate Clustering:** Use cosine similarity on job description embeddings to collapse staffing-agency reposts across different company names.
2. **Plan-Approval Second Pause:** Add an optional HITL checkpoint after `plan_search_node` so CSMs can edit title variants before API execution.
3. **Licensed Employer Sentiment Integration:** Connect licensed employer review feeds (e.g., Glassdoor/Comparably) to benchmark a client's Employer Value Proposition against top hiring competitors.

