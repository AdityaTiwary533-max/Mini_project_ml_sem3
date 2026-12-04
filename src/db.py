"""SQLite storage and audit logging for wardrobe items, outfits, and ratings."""

import contextlib
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from config.settings import APP_LOG_PATH, DB_PATH, LOGS_DIR


def get_logger(log_path: Path = APP_LOG_PATH) -> logging.Logger:
    """Configure a simple file logger for uploads, recommendations, and API errors."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("wardrobe_app")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


@contextlib.contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open and cleanly close a SQLite connection with foreign keys enabled."""
    target = db_path or DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        # Close explicitly so Windows file handles are released immediately
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create users, clothing_items, outfits, and ratings tables if missing."""
    target = db_path or DB_PATH
    with get_connection(target) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL DEFAULT 'default_user',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS clothing_items (
                item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                type TEXT NOT NULL,
                color TEXT NOT NULL,
                season TEXT NOT NULL,
                occasion TEXT NOT NULL,
                fabric TEXT NOT NULL,
                pattern TEXT NOT NULL DEFAULT 'plain',
                is_neutral INTEGER NOT NULL DEFAULT 1,
                feature_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS outfits (
                outfit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 1,
                date TEXT NOT NULL,
                item_ids TEXT NOT NULL,
                score REAL NOT NULL,
                event TEXT NOT NULL DEFAULT 'casual',
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS ratings (
                rating_id INTEGER PRIMARY KEY AUTOINCREMENT,
                outfit_id INTEGER NOT NULL,
                stars INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
                created_at TEXT NOT NULL,
                FOREIGN KEY (outfit_id) REFERENCES outfits(outfit_id)
            );
            """
        )

        # Ensure a default demo user exists for single-user flows
        row = conn.execute("SELECT user_id FROM users WHERE user_id = 1").fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (user_id, name, created_at) VALUES (1, ?, ?)",
                ("Demo User", datetime.now().isoformat(timespec="seconds")),
            )


def add_clothing_item(
    image_path: str,
    item_type: str,
    color: str,
    season: str,
    occasion: str,
    fabric: str,
    pattern: str = "plain",
    is_neutral: bool = True,
    feature_vector: list[float] | None = None,
    user_id: int = 1,
    db_path: Path | None = None,
) -> int:
    """Insert a clothing item with cached handcrafted features and log the upload."""
    target = db_path or DB_PATH
    init_db(target)
    feat_json = json.dumps(feature_vector or [])
    now_str = datetime.now().isoformat(timespec="seconds")

    with get_connection(target) as conn:
        cursor = conn.execute(
            """
            INSERT INTO clothing_items (
                user_id, image_path, type, color, season, occasion, fabric,
                pattern, is_neutral, feature_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                image_path,
                item_type,
                color,
                season,
                occasion,
                fabric,
                pattern,
                1 if is_neutral else 0,
                feat_json,
                now_str,
            ),
        )
        item_id = int(cursor.lastrowid)

    get_logger().info(
        "UPLOAD item_id=%s user_id=%s type=%s color=%s pattern=%s",
        item_id,
        user_id,
        item_type,
        color,
        pattern,
    )
    return item_id


def update_clothing_item_tags(
    item_id: int,
    item_type: str,
    color: str,
    season: str,
    occasion: str,
    fabric: str,
    pattern: str,
    feature_vector: list[float] | None = None,
    db_path: Path | None = None,
) -> None:
    """Update user-confirmed tags and refresh cached feature vector if provided."""
    with get_connection(db_path or DB_PATH) as conn:
        if feature_vector is not None:
            conn.execute(
                """
                UPDATE clothing_items
                SET type = ?, color = ?, season = ?, occasion = ?, fabric = ?,
                    pattern = ?, feature_json = ?
                WHERE item_id = ?
                """,
                (
                    item_type,
                    color,
                    season,
                    occasion,
                    fabric,
                    pattern,
                    json.dumps(feature_vector),
                    item_id,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE clothing_items
                SET type = ?, color = ?, season = ?, occasion = ?, fabric = ?, pattern = ?
                WHERE item_id = ?
                """,
                (item_type, color, season, occasion, fabric, pattern, item_id),
            )


def get_wardrobe_items(user_id: int = 1, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Fetch all wardrobe items for a user with parsed feature vectors."""
    target = db_path or DB_PATH
    init_db(target)
    with get_connection(target) as conn:
        rows = conn.execute(
            "SELECT * FROM clothing_items WHERE user_id = ? ORDER BY item_id DESC",
            (user_id,),
        ).fetchall()

    items = []
    for row in rows:
        item = dict(row)
        item["is_neutral"] = bool(item["is_neutral"])
        try:
            item["feature_vector"] = json.loads(item["feature_json"])
        except json.JSONDecodeError:
            item["feature_vector"] = []
        items.append(item)
    return items


def delete_clothing_item(item_id: int, db_path: Path | None = None) -> bool:
    """Delete a clothing item from SQLite (and return True if a row was removed)."""
    target = db_path or DB_PATH
    init_db(target)
    with get_connection(target) as conn:
        cursor = conn.execute("DELETE FROM clothing_items WHERE item_id = ?", (item_id,))
        deleted = cursor.rowcount > 0
    if deleted:
        get_logger().info("DELETE item_id=%s", item_id)
    return deleted


def log_worn_outfit(
    item_ids: list[int],
    score: float,
    worn_date: str | None = None,
    event: str = "casual",
    user_id: int = 1,
    db_path: Path | None = None,
) -> int:
    """Save a worn outfit with clamped 0-1 score for repeat-penalty tracking."""
    target = db_path or DB_PATH
    init_db(target)
    date_str = worn_date or datetime.now().date().isoformat()
    clamped_score = max(0.0, min(1.0, float(score)))

    with get_connection(target) as conn:
        cursor = conn.execute(
            """
            INSERT INTO outfits (user_id, date, item_ids, score, event)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, date_str, json.dumps([int(i) for i in item_ids]), clamped_score, event),
        )
        outfit_id = int(cursor.lastrowid)

    get_logger().info("WORN outfit_id=%s date=%s items=%s", outfit_id, date_str, item_ids)
    return outfit_id


def get_outfit_history(user_id: int = 1, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return past outfits joined with their latest star rating if any."""
    target = db_path or DB_PATH
    init_db(target)
    with get_connection(target) as conn:
        rows = conn.execute(
            """
            SELECT o.*,
                   (SELECT r.stars FROM ratings r WHERE r.outfit_id = o.outfit_id
                    ORDER BY r.rating_id DESC LIMIT 1) AS stars
            FROM outfits o
            WHERE o.user_id = ?
            ORDER BY o.date DESC, o.outfit_id DESC
            """,
            (user_id,),
        ).fetchall()

    history = []
    for row in rows:
        entry = dict(row)
        entry["item_ids"] = json.loads(entry["item_ids"])
        history.append(entry)
    return history


def add_outfit_rating(outfit_id: int, stars: int, db_path: Path | None = None) -> int:
    """Store a 1-5 star rating for a saved outfit."""
    if not 1 <= int(stars) <= 5:
        raise ValueError("Stars rating must be an integer from 1 to 5.")
    target = db_path or DB_PATH
    init_db(target)
    now_str = datetime.now().isoformat(timespec="seconds")
    with get_connection(target) as conn:
        cursor = conn.execute(
            "INSERT INTO ratings (outfit_id, stars, created_at) VALUES (?, ?, ?)",
            (outfit_id, int(stars), now_str),
        )
        rating_id = int(cursor.lastrowid)

    get_logger().info("RATE outfit_id=%s stars=%s", outfit_id, stars)
    return rating_id


def get_ratings_with_outfits(user_id: int = 1, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return rated outfits with parsed item_ids for preference scoring."""
    target = db_path or DB_PATH
    init_db(target)
    with get_connection(target) as conn:
        rows = conn.execute(
            """
            SELECT o.outfit_id, o.date, o.item_ids, o.score, r.stars
            FROM ratings r
            JOIN outfits o ON o.outfit_id = r.outfit_id
            WHERE o.user_id = ?
            ORDER BY r.rating_id DESC
            """,
            (user_id,),
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["item_ids"] = json.loads(item["item_ids"])
        results.append(item)
    return results
