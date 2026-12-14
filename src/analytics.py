from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any


# Canonical skill normalization map (merges common spelling/acronym variants)
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "mysql": "MySQL",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "amazon web services": "AWS",
    "aws": "AWS",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "gcp": "GCP",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "py": "Python",
    "python3": "Python",
    "python": "Python",
    "scikit learn": "Scikit-learn",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "rag": "RAG",
    "retrieval augmented generation": "RAG",
    "retrieval-augmented generation": "RAG",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "fastapi": "FastAPI",
    "docker": "Docker",
    "terraform": "Terraform",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "snowflake": "Snowflake",
    "tableau": "Tableau",
    "git": "Git",
    "github": "Git",
}


def canonicalize_skill(raw_skill: str) -> str:
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    # Preserve standard casing for short acronyms; title-case multi-word terms cleanly
    if len(cleaned) <= 4 and cleaned.isupper():
        return cleaned
    return cleaned[0].upper() + cleaned[1:]


def _annualize_salary(val: float, description: str = "") -> float:
    """
    Normalizes obvious hourly or monthly figures to an annual equivalent
    so mixed-period listings do not corrupt median/IQR stats.
    """
    desc_lower = (description or "").lower()
    # Explicit hourly rate detection (e.g. $45/hr or < 250)
    if val < 300 or any(tok in desc_lower for tok in ("per hour", "/hr", "hourly", "an hour")):
        if val < 500:
            return val * 2080.0  # 40 hrs/week * 52 weeks
    # Monthly salary detection (e.g. ₹45,000/month or $5,000/mo)
    if any(tok in desc_lower for tok in ("per month", "/month", "/mo", "monthly", "p.m.")):
        if val < 250_000:
            return val * 12.0
    return val


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Computes linear-interpolated percentile on a pre-sorted non-empty list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    idx = (pct / 100.0) * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def compute_compensation_metrics(postings: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Computes median, middle 50% (25th-75th IQR), and disclosure rate
    normalized to annual pay in the target country's currency.
    """
    total = len(postings)
    if total == 0:
        return {
            "total_postings": 0,
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "currency": "USD",
            "currency_symbol": "$",
            "period": "annual",
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
            "note": "No postings available.",
        }

    currency = postings[0].get("currency", "USD")
    symbol = postings[0].get("currency_symbol", "$")
    annual_midpoints: list[float] = []
    predicted_excluded = 0

    for p in postings:
        # Exclude Adzuna algorithmic salary estimates if flagged as predicted
        if str(p.get("salary_is_predicted", "0")) == "1":
            predicted_excluded += 1
            continue

        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        nums = [float(x) for x in (s_min, s_max) if x is not None and float(x) > 0]
        if not nums:
            continue

        midpoint = sum(nums) / len(nums)
        annualized = _annualize_salary(midpoint, p.get("description", ""))
        annual_midpoints.append(annualized)

    disclosed = len(annual_midpoints)
    disclosure_pct = round((disclosed / total) * 100.0, 1)

    if disclosed == 0:
        return {
            "total_postings": total,
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "predicted_excluded": predicted_excluded,
            "currency": currency,
            "currency_symbol": symbol,
            "period": "annual",
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
            "note": "0% of analyzed postings disclosed explicit employer salary bands.",
        }

    sorted_pay = sorted(annual_midpoints)
    return {
        "total_postings": total,
        "disclosed_count": disclosed,
        "disclosure_rate_pct": disclosure_pct,
        "predicted_excluded": predicted_excluded,
        "currency": currency,
        "currency_symbol": symbol,
        "period": "annual",
        "median": round(statistics.median(sorted_pay), 2),
        "p25": round(_percentile(sorted_pay, 25), 2),
        "p75": round(_percentile(sorted_pay, 75), 2),
        "min": round(sorted_pay[0], 2),
        "max": round(sorted_pay[-1], 2),
    }


def compute_demand_and_recency(postings: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes posting recency distribution and top hiring employers."""
    total = len(postings)
    now = datetime.now(timezone.utc)
    within_7d = 0
    within_14d = 0
    within_30d = 0
    employer_counts: Counter[str] = Counter()

    for p in postings:
        emp = (p.get("company") or "Undisclosed Employer").strip()
        if emp.lower() not in {"undisclosed", "undisclosed employer", "confidential", ""}:
            employer_counts[emp] += 1

        created_str = p.get("created", "")
        if created_str:
            try:
                dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
                age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
                if age_days <= 7:
                    within_7d += 1
                if age_days <= 14:
                    within_14d += 1
                if age_days <= 30:
                    within_30d += 1
            except ValueError:
                pass

    top_employers = [
        {"employer": emp, "postings": count}
        for emp, count in employer_counts.most_common(8)
    ]

    return {
        "deduplicated_total": total,
        "posted_last_7_days": within_7d,
        "posted_last_14_days": within_14d,
        "posted_last_30_days": within_30d,
        "top_hiring_employers": top_employers,
    }


def aggregate_skills_and_evp(
    postings: list[dict[str, Any]],
    batch_extractions: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Merges parallel batch LLM extractions, enforces AT MOST ONE count per skill
    per posting, and summarizes work-mode & EVP signals.
    """
    total_postings = len(postings)
    extraction_by_id: dict[str, dict[str, Any]] = {}
    for item in batch_extractions:
        pid = str(item.get("posting_id", ""))
        if pid and pid not in extraction_by_id:
            extraction_by_id[pid] = item

    skill_doc_freq: Counter[str] = Counter()
    work_mode_counts: Counter[str] = Counter()
    evp_counts: Counter[str] = Counter()

    for p in postings:
        pid = str(p.get("id", ""))
        ext = extraction_by_id.get(pid)
        if not ext:
            continue

        # Deduplicate canonical skills WITHIN a single posting (counted once per posting)
        unique_skills_in_post: set[str] = set()
        for raw_skill in ext.get("skills", []):
            canon = canonicalize_skill(raw_skill)
            if canon:
                unique_skills_in_post.add(canon)

        for skill in unique_skills_in_post:
            skill_doc_freq[skill] += 1

        wm = (ext.get("work_mode") or "unspecified").lower()
        work_mode_counts[wm] += 1

        unique_evp = {e.strip() for e in ext.get("perks_and_evp", []) if e and e.strip()}
        for evp in unique_evp:
            evp_counts[evp] += 1

    top_skills = [
        {
            "skill": skill,
            "posting_count": count,
            "share_pct": round((count / max(1, total_postings)) * 100.0, 1),
        }
        for skill, count in skill_doc_freq.most_common(15)
    ]

    return {
        "postings_analyzed_for_skills": len(extraction_by_id),
        "top_skills": top_skills,
        "work_mode_breakdown": dict(work_mode_counts),
        "top_evp_signals": [
            {"benefit": b, "posting_count": c} for b, c in evp_counts.most_common(8)
        ],
    }