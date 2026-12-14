from __future__ import annotations

import os
import re
import time
import hashlib
from typing import Any
import httpx
from langchain_core.tools import tool
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# Supported Adzuna country endpoints (https://developer.adzuna.com/overview)
SUPPORTED_COUNTRIES = {
    "in": {"name": "India", "currency": "INR", "symbol": "₹"},
    "us": {"name": "United States", "currency": "USD", "symbol": "$"},
    "gb": {"name": "United Kingdom", "currency": "GBP", "symbol": "£"},
    "ca": {"name": "Canada", "currency": "CAD", "symbol": "CA$"},
    "au": {"name": "Australia", "currency": "AUD", "symbol": "A$"},
    "de": {"name": "Germany", "currency": "EUR", "symbol": "€"},
    "fr": {"name": "France", "currency": "EUR", "symbol": "€"},
    "nl": {"name": "Netherlands", "currency": "EUR", "symbol": "€"},
    "sg": {"name": "Singapore", "currency": "SGD", "symbol": "S$"},
    "nz": {"name": "New Zealand", "currency": "NZD", "symbol": "NZ$"},
    "za": {"name": "South Africa", "currency": "ZAR", "symbol": "R"},
    "br": {"name": "Brazil", "currency": "BRL", "symbol": "R$"},
}

LOCATION_TO_COUNTRY_HINTS = {
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in",
    "hyderabad": "in", "chennai": "in", "pune": "in", "kolkata": "in",
    "noida": "in", "gurgaon": "in", "gurugram": "in", "india": "in",
    "new york": "us", "san francisco": "us", "austin": "us", "seattle": "us",
    "texas": "us", "california": "us", "chicago": "us", "boston": "us", "usa": "us", "united states": "us",
    "london": "gb", "manchester": "gb", "birmingham": "gb", "edinburgh": "gb", "uk": "gb", "united kingdom": "gb",
    "toronto": "ca", "vancouver": "ca", "montreal": "ca", "canada": "ca",
    "sydney": "au", "melbourne": "au", "brisbane": "au", "australia": "au",
    "berlin": "de", "munich": "de", "germany": "de",
    "singapore": "sg",
}


def resolve_country_code(location: str, fallback: str = "in") -> str:
    """Maps a city/region/country string to a valid Adzuna 2-letter country code."""
    loc_lower = location.lower().strip()
    if loc_lower in SUPPORTED_COUNTRIES:
        return loc_lower
    for key, code in LOCATION_TO_COUNTRY_HINTS.items():
        if key in loc_lower:
            return code
    return fallback if fallback in SUPPORTED_COUNTRIES else "in"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


def deduplicate_postings(
    postings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Removes duplicate/reposted listings using a normalized fingerprint of
    (company, title, location).
    Returns:
        - unique_postings: deduplicated list preserving insertion order
        - dropped_records: audit entries mapping each duplicate to its kept_posting_id
    """
    seen_hashes: dict[str, str] = {}  # fingerprint -> kept_posting_id
    unique: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for post in postings:
        post_id = str(post.get("id", ""))
        company = _normalize_text(post.get("company", ""))
        title = _normalize_text(post.get("title", ""))
        location = _normalize_text(post.get("location", ""))
        fingerprint = hashlib.md5(f"{company}|{title}|{location}".encode("utf-8")).hexdigest()

        if fingerprint not in seen_hashes:
            seen_hashes[fingerprint] = post_id
            unique.append(post)
        else:
            dropped.append(
                {
                    "dropped_posting_id": post_id,
                    "kept_posting_id": seen_hashes[fingerprint],
                    "title": post.get("title", ""),
                    "company": post.get("company", ""),
                    "location": post.get("location", ""),
                    "reason": "exact_company_title_location_fingerprint",
                }
            )

    return unique, dropped


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
    reraise=True,
)
def _fetch_adzuna_page(
    client: httpx.Client,
    country_code: str,
    page: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{page}"
    resp = client.get(url, params=params, timeout=12.0)
    if resp.status_code == 429:
        time.sleep(2.0)
        resp.raise_for_status()
    resp.raise_for_status()
    return resp.json()


@tool
def search_adzuna_jobs(
    query: str,
    location: str,
    country_code: str = "in",
    max_days_old: int = 30,
    max_results: int = 100,
) -> dict[str, Any]:
    """
    Searches live job postings from the Adzuna Jobs API for a role query and location.
    Handles pagination, rate-limit retries, and normalizes fields for downstream analysis.
    """
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return {
            "status": "error",
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
            "total_available": 0,
            "postings": [],
        }

    resolved_cc = resolve_country_code(location, fallback=country_code.lower())
    country_meta = SUPPORTED_COUNTRIES[resolved_cc]
    results_per_page = 50
    max_pages = max(1, min(5, (max_results + results_per_page - 1) // results_per_page))

    collected: list[dict[str, Any]] = []
    total_available = 0
    errors: list[str] = []

    clean_where = location.strip()
    if clean_where.lower() in {"india", "us", "usa", "united states", "uk", "united kingdom", "remote", "anywhere"}:
        clean_where = ""

    with httpx.Client(headers={"Accept": "application/json"}) as client:
        for page in range(1, max_pages + 1):
            params: dict[str, Any] = {
                "app_id": app_id,
                "app_key": app_key,
                "what": query.strip(),
                "results_per_page": results_per_page,
                "max_days_old": max_days_old,
                "sort_by": "date",
            }
            if clean_where:
                params["where"] = clean_where

            try:
                data = _fetch_adzuna_page(client, resolved_cc, page, params)
            except Exception as exc:
                errors.append(f"Page {page} failed: {type(exc).__name__}: {exc}")
                break

            if page == 1:
                total_available = int(data.get("count", 0))

            raw_results = data.get("results", [])
            if not raw_results:
                break

            for item in raw_results:
                company_obj = item.get("company") or {}
                loc_obj = item.get("location") or {}
                collected.append(
                    {
                        "id": str(item.get("id", "")),
                        "title": (item.get("title") or "").strip(),
                        "company": (company_obj.get("display_name") or "Undisclosed Employer").strip(),
                        "location": (loc_obj.get("display_name") or location).strip(),
                        "created": item.get("created", ""),
                        "salary_min": item.get("salary_min"),
                        "salary_max": item.get("salary_max"),
                        "salary_is_predicted": str(item.get("salary_is_predicted", "0")),
                        "contract_time": item.get("contract_time") or "",
                        "contract_type": item.get("contract_type") or "",
                        "currency": country_meta["currency"],
                        "currency_symbol": country_meta["symbol"],
                        "country_code": resolved_cc,
                        "description": re.sub(r"\s+", " ", (item.get("description") or "")).strip()[:1200],
                        "redirect_url": item.get("redirect_url", ""),
                    }
                )

            if len(collected) >= max_results or len(raw_results) < results_per_page:
                break

    return {
        "status": "ok" if collected or not errors else "error",
        "country_code": resolved_cc,
        "currency": country_meta["currency"],
        "total_available": total_available,
        "fetched_count": len(collected),
        "errors": errors,
        "postings": collected[:max_results],
    }