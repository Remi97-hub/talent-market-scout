from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(os.getenv("SCOUT_AUDIT_DB", "logs/scout_audit.db"))


class ScoutAuditLogger:
    """
    Zero-dependency SQLite audit logger for:
    1. Dropped duplicate job postings (with pointer to the retained posting).
    2. Node-level LLM latency, token usage, and error/fallback traces.
    """

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS dropped_duplicates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    logged_at TEXT NOT NULL,
                    dropped_posting_id TEXT,
                    kept_posting_id TEXT,
                    title TEXT,
                    company TEXT,
                    location TEXT,
                    reason TEXT
                );

                CREATE TABLE IF NOT EXISTS llm_activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    logged_at TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    model_name TEXT,
                    latency_ms REAL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    status TEXT NOT NULL,
                    detail TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_dup_run ON dropped_duplicates(run_id);
                CREATE INDEX IF NOT EXISTS idx_llm_run ON llm_activity_logs(run_id);
                """
            )

    def log_duplicates(self, run_id: str, dropped_records: list[dict[str, Any]]) -> None:
        if not dropped_records:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                run_id,
                now,
                str(r.get("dropped_posting_id", "")),
                str(r.get("kept_posting_id", "")),
                r.get("title", ""),
                r.get("company", ""),
                r.get("location", ""),
                r.get("reason", "company_title_location_fingerprint"),
            )
            for r in dropped_records
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO dropped_duplicates
                (run_id, logged_at, dropped_posting_id, kept_posting_id, title, company, location, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def log_llm_call(
        self,
        run_id: str,
        node_name: str,
        model_name: str,
        latency_ms: float,
        status: str = "ok",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        detail: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_activity_logs
                (run_id, logged_at, node_name, model_name, latency_ms, prompt_tokens, completion_tokens, status, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    now,
                    node_name,
                    model_name,
                    round(latency_ms, 2),
                    prompt_tokens,
                    completion_tokens,
                    status,
                    detail[:500],
                ),
            )

    def fetch_run_summary(self, run_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            dups = [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM dropped_duplicates WHERE run_id = ? ORDER BY id", (run_id,)
                ).fetchall()
            ]
            llm_calls = [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM llm_activity_logs WHERE run_id = ? ORDER BY id", (run_id,)
                ).fetchall()
            ]
        return {"dropped_duplicates": dups, "llm_activity_logs": llm_calls}