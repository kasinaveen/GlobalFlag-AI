"""Unit and security tests for the SQLite PredictionHistoryDB module."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.database import PredictionHistoryDB, sanitize_filename_reference


def test_schema_columns_and_insert_retrieve(tmp_path: Path):
    db_file = tmp_path / "globalflag.db"
    db = PredictionHistoryDB(db_path=db_file)

    assert db_file.is_file()
    with sqlite3.connect(db_file) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(prediction_history)").fetchall()]
    assert cols == [
        "id",
        "user_id",
        "country_name",
        "confidence",
        "searched_at",
        "image_filename",
    ]

    rec = db.add_prediction(
        country_name="Japan",
        confidence=94.25,
        image_filename=r"C:\fakepath\japan_flag.png",
        searched_at="2026-12-15T07:30:00Z",
    )
    assert rec["id"] == 1
    assert rec["country_name"] == "Japan"
    assert rec["confidence"] == 94.25
    assert rec["image_filename"] == "japan_flag.png"
    assert rec["searched_at"] == "2026-12-15T07:30:00Z"


def test_filename_sanitization():
    assert sanitize_filename_reference("/tmp/uploads/../../secret.png") == "secret.png"
    assert sanitize_filename_reference(r"D:\Users\test\flag.jpg") == "flag.jpg"
    assert sanitize_filename_reference("") is None
    assert sanitize_filename_reference(None) is None


def test_search_filter_summary_delete_and_clear(tmp_path: Path):
    db = PredictionHistoryDB(db_path=tmp_path / "globalflag.db")
    r1 = db.add_prediction("Japan", 91.5, "jp1.png", searched_at="2026-12-14T10:00:00Z")
    db.add_prediction("Japan", 84.0, "jp2.jpg", searched_at="2026-12-15T11:00:00Z")
    db.add_prediction("France", 58.2, "fr_photo.jpg", searched_at="2026-12-15T12:00:00Z")

    # Summary: total count & most frequent countries
    summary = db.get_summary(top_n=5)
    assert summary["total_predictions"] == 3
    assert summary["top_countries"][0]["country_name"] == "Japan"
    assert summary["top_countries"][0]["count"] == 2
    assert summary["top_countries"][1]["country_name"] == "France"

    # Search by query
    res_q = db.list_predictions(query="fr_photo")
    assert res_q["filtered_count"] == 1
    assert res_q["records"][0]["country_name"] == "France"

    # Filter by confidence
    res_hi = db.list_predictions(min_confidence=80.0)
    assert res_hi["filtered_count"] == 2

    # Filter by date
    res_date = db.list_predictions(date_from="2026-12-15", date_to="2026-12-15")
    assert res_date["filtered_count"] == 2

    # Delete single record
    assert db.delete_prediction(r1["id"]) is True
    assert db.delete_prediction(99999) is False
    assert db.get_summary()["total_predictions"] == 2

    # Clear remaining history
    cleared = db.clear_history()
    assert cleared == 2
    assert db.get_summary()["total_predictions"] == 0


def test_sql_injection_protection_and_user_scoping(tmp_path: Path):
    db = PredictionHistoryDB(db_path=tmp_path / "globalflag.db")
    db.add_prediction("Chad", 62.0, "chad.png", user_id="user_a")
    db.add_prediction("Romania", 74.0, "ro.png", user_id="user_b")
    db.add_prediction("Brazil", 88.0, "br.png", user_id=None)

    # Attempt SQL injection via search query & country filter
    malicious = "Japan' OR '1'='1'; DROP TABLE prediction_history; --"
    res = db.list_predictions(query=malicious, user_id="user_a")
    assert res["filtered_count"] == 0
    assert res["total_count"] == 1

    # User scoping keeps records isolated across user_a, user_b, and anonymous (None)
    assert db.list_predictions(user_id="user_a")["records"][0]["country_name"] == "Chad"
    assert db.list_predictions(user_id="user_b")["records"][0]["country_name"] == "Romania"
    assert db.list_predictions(user_id=None)["records"][0]["country_name"] == "Brazil"

    # user_b cannot delete user_a's record
    user_a_id = db.list_predictions(user_id="user_a")["records"][0]["id"]
    assert db.delete_prediction(user_a_id, user_id="user_b") is False
    assert db.delete_prediction(user_a_id, user_id="user_a") is True


def test_device_secret_persists_without_modifying_legacy_records(tmp_path: Path):
    db_file = tmp_path / "globalflag.db"
    db1 = PredictionHistoryDB(db_path=db_file)
    db1.add_prediction("India", 92.0, "in.png", user_id=None)
    secret1 = db1.get_or_create_device_secret()

    db2 = PredictionHistoryDB(db_path=db_file)
    secret2 = db2.get_or_create_device_secret()
    assert len(secret1) >= 24
    assert secret1 == secret2
    assert db2.list_predictions(user_id=None)["total_count"] == 1
