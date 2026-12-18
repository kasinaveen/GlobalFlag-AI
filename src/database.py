"""SQLite persistence layer for GlobalFlag AI prediction history.

Kept strictly decoupled from ML preprocessing and inference logic.
All queries use parameterized SQL placeholders and support optional `user_id`
scoping so multi-user authentication can be added without schema redesign.
"""

from __future__ import annotations

import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

from src.config import DB_PATH


def utc_now_iso() -> str:
    """Return current UTC timestamp in consistent ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_filename_reference(filename: Optional[str]) -> Optional[str]:
    """Extract only a safe basename reference (never paths or file contents)."""
    if not filename:
        return None
    # Handle both POSIX and Windows client paths safely
    name = PureWindowsPath(filename).name
    name = PurePosixPath(name).name
    name = name.strip()
    if not name:
        return None
    return name[:120]


def _escape_like(value: str) -> str:
    """Escape SQLite LIKE wildcard characters."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class PredictionHistoryDB:
    """Thread-safe SQLite repository for `prediction_history`."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def init_db(self) -> None:
        """Initialize database schema and indexes if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT DEFAULT NULL,
                    country_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    searched_at TEXT NOT NULL,
                    image_filename TEXT DEFAULT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_prediction_history_user_searched
                    ON prediction_history (user_id, searched_at DESC, id DESC);
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_prediction_history_country
                    ON prediction_history (country_name);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def get_or_create_device_secret(self) -> str:
        """Return persistent server HMAC secret for signing device tokens."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_meta WHERE key = 'device_hmac_secret'"
            ).fetchone()
            if row and row["value"]:
                return str(row["value"])
            candidate = secrets.token_urlsafe(32)
            conn.execute(
                "INSERT OR IGNORE INTO app_meta (key, value) VALUES ('device_hmac_secret', ?)",
                (candidate,),
            )
            final_row = conn.execute(
                "SELECT value FROM app_meta WHERE key = 'device_hmac_secret'"
            ).fetchone()
            return str(final_row["value"]) if final_row else candidate

    @staticmethod
    def _user_scope_clause(user_id: Optional[str]) -> Tuple[str, List[Any]]:
        if user_id is None:
            return "user_id IS NULL", []
        return "user_id = ?", [str(user_id)]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "user_id": row["user_id"],
            "country_name": row["country_name"],
            "confidence": round(float(row["confidence"]), 2),
            "searched_at": row["searched_at"],
            "image_filename": row["image_filename"],
        }

    def add_prediction(
        self,
        country_name: str,
        confidence: float,
        image_filename: Optional[str] = None,
        user_id: Optional[str] = None,
        searched_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Insert a successful prediction record into `prediction_history`."""
        clean_country = (country_name or "").strip()
        if not clean_country:
            raise ValueError("country_name must be a non-empty string.")
        conf_val = round(float(confidence), 2)
        if not (0.0 <= conf_val <= 100.0):
            raise ValueError("confidence must be between 0 and 100.")

        timestamp = searched_at or utc_now_iso()
        safe_name = sanitize_filename_reference(image_filename)
        clean_user_id = str(user_id) if user_id is not None else None

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_history (
                    user_id, country_name, confidence, searched_at, image_filename
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_user_id, clean_country, conf_val, timestamp, safe_name),
            )
            record_id = int(cursor.lastrowid)

        return {
            "id": record_id,
            "user_id": clean_user_id,
            "country_name": clean_country,
            "confidence": conf_val,
            "searched_at": timestamp,
            "image_filename": safe_name,
        }

    def list_predictions(
        self,
        query: Optional[str] = None,
        min_confidence: Optional[float] = None,
        max_confidence: Optional[float] = None,
        country: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Search and filter prediction history records using parameterized SQL."""
        user_clause, user_params = self._user_scope_clause(user_id)
        clauses: List[str] = [user_clause]
        params: List[Any] = list(user_params)

        if query and query.strip():
            escaped = f"%{_escape_like(query.strip())}%"
            clauses.append(
                "(country_name LIKE ? ESCAPE '\\' OR COALESCE(image_filename, '') LIKE ? ESCAPE '\\')"
            )
            params.extend([escaped, escaped])

        if country and country.strip():
            clauses.append("LOWER(country_name) = LOWER(?)")
            params.append(country.strip())

        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(float(min_confidence))

        if max_confidence is not None:
            clauses.append("confidence <= ?")
            params.append(float(max_confidence))

        if date_from and date_from.strip():
            clauses.append("searched_at >= ?")
            params.append(f"{date_from.strip()}T00:00:00Z")

        if date_to and date_to.strip():
            clauses.append("searched_at <= ?")
            params.append(f"{date_to.strip()}T23:59:59Z")

        where_sql = " AND ".join(clauses)
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))

        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM prediction_history WHERE {user_clause}",
                user_params,
            ).fetchone()
            filtered_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM prediction_history WHERE {where_sql}",
                params,
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT id, user_id, country_name, confidence, searched_at, image_filename
                FROM prediction_history
                WHERE {where_sql}
                ORDER BY searched_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                params + [safe_limit, safe_offset],
            ).fetchall()

        return {
            "records": [self._row_to_dict(r) for r in rows],
            "filtered_count": int(filtered_row["cnt"]),
            "total_count": int(total_row["cnt"]),
        }

    def get_summary(
        self, top_n: int = 5, user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return total prediction count and most frequently predicted countries."""
        user_clause, user_params = self._user_scope_clause(user_id)
        safe_top_n = max(1, min(int(top_n), 50))

        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM prediction_history WHERE {user_clause}",
                user_params,
            ).fetchone()
            top_rows = conn.execute(
                f"""
                SELECT
                    country_name,
                    COUNT(*) AS prediction_count,
                    ROUND(AVG(confidence), 2) AS avg_confidence
                FROM prediction_history
                WHERE {user_clause}
                GROUP BY country_name
                ORDER BY prediction_count DESC, avg_confidence DESC, country_name ASC
                LIMIT ?
                """,
                user_params + [safe_top_n],
            ).fetchall()

        return {
            "total_predictions": int(total_row["cnt"]),
            "top_countries": [
                {
                    "country_name": r["country_name"],
                    "count": int(r["prediction_count"]),
                    "avg_confidence": float(r["avg_confidence"]),
                }
                for r in top_rows
            ],
        }

    def delete_prediction(
        self, record_id: int, user_id: Optional[str] = None
    ) -> bool:
        """Delete a single prediction history record by ID."""
        user_clause, user_params = self._user_scope_clause(user_id)
        with self._connect() as conn:
            cursor = conn.execute(
                f"DELETE FROM prediction_history WHERE id = ? AND {user_clause}",
                [int(record_id)] + user_params,
            )
            return cursor.rowcount > 0

    def clear_history(self, user_id: Optional[str] = None) -> int:
        """Delete all prediction history records for the given user scope."""
        user_clause, user_params = self._user_scope_clause(user_id)
        with self._connect() as conn:
            cursor = conn.execute(
                f"DELETE FROM prediction_history WHERE {user_clause}",
                user_params,
            )
            return int(cursor.rowcount)
