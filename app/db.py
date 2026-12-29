"""
SQLite Database interface for diagnosis history.
"""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def get_connection(db_path: str) -> sqlite3.Connection:
    """Creates a connection with row factory enabled."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str) -> None:
    """Initializes the SQLite schema and performs safe backward-compatible migrations."""
    db_file = Path(db_path).resolve()
    db_file.parent.mkdir(parents=True, exist_ok=True)

    with closing(get_connection(str(db_file))) as conn, conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                model_name TEXT NOT NULL,
                image_path TEXT,
                plot_id TEXT,
                severity_tier TEXT,
                affected_area_pct REAL
            )
            """
        )
        # Safe migration for existing SQLite databases created before plot_id / severity columns
        cursor.execute("PRAGMA table_info(history)")
        existing_cols = {row[1] for row in cursor.fetchall()}
        if "plot_id" not in existing_cols:
            cursor.execute("ALTER TABLE history ADD COLUMN plot_id TEXT")
        if "severity_tier" not in existing_cols:
            cursor.execute("ALTER TABLE history ADD COLUMN severity_tier TEXT")
        if "affected_area_pct" not in existing_cols:
            cursor.execute("ALTER TABLE history ADD COLUMN affected_area_pct REAL")

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT,
                predicted_class TEXT NOT NULL,
                corrected_label TEXT,
                is_correct INTEGER NOT NULL,
                notes TEXT,
                plot_id TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(
    db_path: str,
    predicted_class: str,
    confidence: float,
    status: str,
    model_name: str,
    image_path: Optional[str] = None,
    plot_id: Optional[str] = None,
    severity_tier: Optional[str] = None,
    affected_area_pct: Optional[float] = None,
) -> int:
    """Inserts a new diagnosis entry and returns its generated ID."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    norm_plot_id = plot_id.strip() if isinstance(plot_id, str) and plot_id.strip() else None
    norm_sev_tier = (
        severity_tier.strip()
        if isinstance(severity_tier, str) and severity_tier.strip()
        else None
    )
    norm_area_pct = float(affected_area_pct) if affected_area_pct is not None else None
    with closing(get_connection(db_path)) as conn, conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO history (
                created_at, predicted_class, confidence, status, model_name,
                image_path, plot_id, severity_tier, affected_area_pct
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                predicted_class,
                float(confidence),
                status,
                model_name,
                image_path,
                norm_plot_id,
                norm_sev_tier,
                norm_area_pct,
            ),
        )
        conn.commit()
        return cursor.lastrowid


def get_history(
    db_path: str,
    limit: int = 50,
    plot_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieves up to limit history entries ordered by id DESC, optionally filtered by plot_id."""
    init_db(db_path)
    capped_limit = max(1, min(limit, 500))
    norm_plot_id = plot_id.strip() if isinstance(plot_id, str) and plot_id.strip() else None
    with closing(get_connection(db_path)) as conn, conn:
        cursor = conn.cursor()
        if norm_plot_id is not None:
            cursor.execute(
                """
                SELECT id, created_at, predicted_class, confidence, status, model_name,
                       image_path, plot_id, severity_tier, affected_area_pct
                FROM history
                WHERE plot_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (norm_plot_id, capped_limit),
            )
        else:
            cursor.execute(
                """
                SELECT id, created_at, predicted_class, confidence, status, model_name,
                       image_path, plot_id, severity_tier, affected_area_pct
                FROM history
                ORDER BY id DESC
                LIMIT ?
                """,
                (capped_limit,),
            )
        rows = cursor.fetchall()
        return [dict(r) for r in rows]


def save_feedback(
    db_path: str,
    predicted_class: str,
    is_correct: bool,
    request_id: Optional[str] = None,
    corrected_label: Optional[str] = None,
    notes: Optional[str] = None,
    plot_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Inserts a user/agronomist feedback entry and returns the persisted record dict."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    norm_req = request_id.strip() if isinstance(request_id, str) and request_id.strip() else None
    norm_corr = corrected_label.strip() if isinstance(corrected_label, str) and corrected_label.strip() else None
    norm_notes = notes.strip() if isinstance(notes, str) and notes.strip() else None
    norm_plot = plot_id.strip() if isinstance(plot_id, str) and plot_id.strip() else None
    is_correct_int = 1 if is_correct else 0

    with closing(get_connection(db_path)) as conn, conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO feedback (request_id, predicted_class, corrected_label, is_correct, notes, plot_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (norm_req, predicted_class.strip(), norm_corr, is_correct_int, norm_notes, norm_plot, created_at),
        )
        conn.commit()
        row_id = cursor.lastrowid

    return {
        "id": row_id,
        "request_id": norm_req,
        "predicted_class": predicted_class.strip(),
        "corrected_label": norm_corr,
        "is_correct": bool(is_correct),
        "notes": norm_notes,
        "plot_id": norm_plot,
        "created_at": created_at,
    }


def get_feedback(
    db_path: str,
    limit: int = 50,
    plot_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieves feedback entries ordered by id DESC, optionally filtered by plot_id."""
    init_db(db_path)
    capped_limit = max(1, min(limit, 500))
    norm_plot = plot_id.strip() if isinstance(plot_id, str) and plot_id.strip() else None
    with closing(get_connection(db_path)) as conn, conn:
        cursor = conn.cursor()
        if norm_plot is not None:
            cursor.execute(
                """
                SELECT id, request_id, predicted_class, corrected_label, is_correct, notes, plot_id, created_at
                FROM feedback
                WHERE plot_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (norm_plot, capped_limit),
            )
        else:
            cursor.execute(
                """
                SELECT id, request_id, predicted_class, corrected_label, is_correct, notes, plot_id, created_at
                FROM feedback
                ORDER BY id DESC
                LIMIT ?
                """,
                (capped_limit,),
            )
        rows = cursor.fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_correct"] = bool(item["is_correct"])
            out.append(item)
        return out


def clear_history(db_path: str, upload_dir: Optional[str] = None) -> int:
    """Clears all history entries and optionally removes stored image files."""
    init_db(db_path)
    count = 0
    with closing(get_connection(db_path)) as conn, conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM history")
        count = cursor.fetchone()[0]
        cursor.execute("DELETE FROM history")
        conn.commit()

    if upload_dir and Path(upload_dir).exists():
        for f in Path(upload_dir).glob("*"):
            if f.is_file():
                try:
                    f.unlink()
                except OSError:
                    pass

    return count
