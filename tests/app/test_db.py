"""
Unit tests for SQLite history, severity persistence, and safe schema migrations (app/db.py).
"""

import sqlite3

import pytest

from app.db import get_history, init_db, save_prediction


def test_history_connections_close_immediately(tmp_path, monkeypatch):
    connections = []
    connect = sqlite3.connect

    def track(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", track)
    path = str(tmp_path / "history.db")
    init_db(path)
    assert get_history(path) == []
    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_init_db_migrates_legacy_history_table_and_persists_severity(tmp_path):
    """init_db safely adds plot_id, severity_tier, and affected_area_pct to legacy tables."""
    db_file = tmp_path / "legacy_history.db"
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TABLE history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                model_name TEXT NOT NULL,
                image_path TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO history (created_at, predicted_class, confidence, status, model_name, image_path)
            VALUES ('2026-01-01T00:00:00+00:00', 'Tomato___healthy', 0.91, 'confident', 'resnet50', NULL)
            """
        )
        conn.commit()

    init_db(str(db_file))
    with sqlite3.connect(db_file) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(history)").fetchall()}
    assert {"plot_id", "severity_tier", "affected_area_pct"}.issubset(cols)

    save_prediction(
        db_path=str(db_file),
        predicted_class="Tomato___Early_blight",
        confidence=0.88,
        status="confident",
        model_name="resnet50+efficientnet_v2_s+vit_b_16",
        plot_id="block-A1",
        severity_tier="moderate",
        affected_area_pct=27.4,
    )
    save_prediction(
        db_path=str(db_file),
        predicted_class="Potato___Late_blight",
        confidence=0.82,
        status="confident",
        model_name="resnet50",
        plot_id="block-B2",
        severity_tier="severe",
        affected_area_pct=48.1,
    )

    all_rows = get_history(str(db_file), limit=10)
    assert len(all_rows) == 3
    assert all_rows[0]["severity_tier"] == "severe"
    assert all_rows[0]["affected_area_pct"] == 48.1

    a_rows = get_history(str(db_file), limit=10, plot_id="block-A1")
    assert len(a_rows) == 1
    assert a_rows[0]["plot_id"] == "block-A1"
    assert a_rows[0]["severity_tier"] == "moderate"
    assert a_rows[0]["affected_area_pct"] == 27.4

    legacy_row = [r for r in all_rows if r["predicted_class"] == "Tomato___healthy"][0]
    assert legacy_row["severity_tier"] is None
    assert legacy_row["affected_area_pct"] is None
