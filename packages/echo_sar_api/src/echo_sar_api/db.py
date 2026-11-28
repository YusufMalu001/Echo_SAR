"""Persistent SQLite job store and non-blocking background worker for ECHO-SAR API."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

JobStatus = Literal["QUEUED", "RUNNING", "SUCCEEDED", "FAILED"]


class JobStore:
    """Thread-safe SQLite persistent job table."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_job(self, job_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        job_id = str(uuid.uuid4())[:12]
        now = datetime.now(tz=UTC).isoformat()
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, job_type, status, progress,
                    payload_json, result_json, error, created_at, updated_at
                )
                VALUES (?, ?, 'QUEUED', 0, ?, NULL, NULL, ?, ?)
                """,
                (job_id, job_type, json.dumps(payload), now, now),
            )
            conn.commit()
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus,
        progress: int,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        now = datetime.now(tz=UTC).isoformat()
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, progress = ?, result_json = ?, error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    progress,
                    json.dumps(result) if result is not None else None,
                    error,
                    now,
                    job_id,
                ),
            )
            conn.commit()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return {
            "job_id": row["job_id"],
            "job_type": row["job_type"],
            "status": row["status"],
            "progress": row["progress"],
            "payload": json.loads(row["payload_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {
                "job_id": r["job_id"],
                "job_type": r["job_type"],
                "status": r["status"],
                "progress": r["progress"],
                "payload": json.loads(r["payload_json"]),
                "result": json.loads(r["result_json"]) if r["result_json"] else None,
                "error": r["error"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]


_EXECUTOR = ThreadPoolExecutor(max_workers=2)


def submit_background_job(fn: Any, *args: Any, **kwargs: Any) -> None:
    """Dispatch CPU-bound SAR work to background worker pool without blocking event loop."""
    _EXECUTOR.submit(fn, *args, **kwargs)
