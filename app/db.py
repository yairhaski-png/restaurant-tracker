"""SQLite persistence: table registry and the full event history."""

from __future__ import annotations

import json
import sqlite3
EventType_SEATED = "table_seated"
EventType_VACATED = "table_vacated"
import threading
from pathlib import Path
from typing import List, Optional

from .config import Config
from .engine import Event

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "tracker.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS registry (
    table_id TEXT PRIMARY KEY,
    x REAL,
    y REAL,
    seats INTEGER NOT NULL DEFAULT 0,
    samples INTEGER NOT NULL DEFAULT 1,
    pinned INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS slots (
    camera_id TEXT NOT NULL,
    slot_id INTEGER NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    sightings INTEGER NOT NULL DEFAULT 1,
    table_id TEXT,
    ignored INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (camera_id, slot_id)
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    business_date TEXT NOT NULL,
    type TEXT NOT NULL,
    table_id TEXT,
    payload TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_events_table ON events (table_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_date ON events (business_date, type);
"""


class Database:
    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = str(path or DEFAULT_DB_PATH)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate_registry()
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def _migrate_registry(self) -> None:
        """Upgrade a registry table written by an older version in place."""
        columns = {
            row["name"]: row
            for row in self._conn.execute("PRAGMA table_info(registry)").fetchall()
        }
        if not columns or ("pinned" in columns and not columns["x"]["notnull"]):
            return
        self._conn.executescript(
            """
            ALTER TABLE registry RENAME TO registry_old;
            CREATE TABLE registry (
                table_id TEXT PRIMARY KEY,
                x REAL,
                y REAL,
                seats INTEGER NOT NULL DEFAULT 0,
                samples INTEGER NOT NULL DEFAULT 1,
                pinned INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO registry (table_id, x, y, seats, samples)
                SELECT table_id, x, y, seats, samples FROM registry_old;
            DROP TABLE registry_old;
            """
        )
        self._conn.commit()

    # ---------- registry ----------

    def save_registry(self, rows: list) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT INTO registry (table_id, x, y, seats, samples, pinned) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(table_id) DO UPDATE SET "
                "x=excluded.x, y=excluded.y, seats=excluded.seats, "
                "samples=excluded.samples, pinned=excluded.pinned",
                rows,
            )
            self._conn.commit()

    def load_registry(self) -> list:
        with self._lock:
            cur = self._conn.execute(
                "SELECT table_id, x, y, seats, samples, pinned FROM registry"
            )
            return [tuple(row) for row in cur.fetchall()]

    def save_slots(self, rows: list) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM slots")
            self._conn.executemany(
                "INSERT INTO slots (camera_id, slot_id, x1, y1, x2, y2, sightings, table_id, ignored) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def load_slots(self) -> list:
        with self._lock:
            cur = self._conn.execute(
                "SELECT camera_id, slot_id, x1, y1, x2, y2, sightings, table_id, ignored FROM slots"
            )
            return [tuple(row) for row in cur.fetchall()]

    def delete_registry_row(self, table_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM registry WHERE table_id = ?", (table_id,))
            self._conn.commit()

    def rename_table_events(self, old_id: str, new_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE events SET table_id = ? WHERE table_id = ?", (new_id, old_id))
            self._conn.commit()

    def delete_table_events(self, table_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM events WHERE table_id = ?", (table_id,))
            self._conn.commit()

    # ---------- events ----------

    def record(self, events: List[Event], config: Config) -> None:
        if not events:
            return
        rows = [
            (
                e.timestamp.isoformat(),
                config.business_date(e.timestamp).isoformat(),
                e.type,
                e.table_id,
                json.dumps(e.payload, default=str),
            )
            for e in events
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT INTO events (ts, business_date, type, table_id, payload) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def events_for_date(self, business_date: str) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT ts, type, table_id, payload FROM events "
                "WHERE business_date = ? ORDER BY ts, id",
                (business_date,),
            )
            return [self._row_to_event(row) for row in cur.fetchall()]

    def table_history(
        self, table_id: str, limit: int = 500, business_date: Optional[str] = None
    ) -> list[dict]:
        query = "SELECT ts, type, table_id, payload FROM events WHERE table_id = ?"
        params: list = [table_id]
        if business_date:
            query += " AND business_date = ?"
            params.append(business_date)
        query += " ORDER BY ts DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_event(row) for row in reversed(rows)]

    def dining_durations_recent(self, limit: int = 100) -> list[float]:
        """Seconds between each SEATED event and the next VACATED for the same table, newest first.

        Used by the dashboard to estimate how long a new party will wait for a table in THIS restaurant,
        instead of a fixed 45-minute guess. A table-by-table rolling window is kept.
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT ts, type, table_id FROM events WHERE type IN (?, ?) ORDER BY id DESC LIMIT ?",
                (EventType_SEATED, EventType_VACATED, limit * 4),
            )
            rows = list(cur.fetchall())
        # rows are newest first; walk in order to pair SEATED->VACATED per table
        open_seats: dict = {}
        durations: list[float] = []
        for row in reversed(rows):  # chronological order
            ts_s = row["ts"]
            # Accept either ISO string or epoch float
            try:
                ts = float(ts_s)
            except (TypeError, ValueError):
                from datetime import datetime
                ts = datetime.fromisoformat(ts_s).timestamp()
            tid = row["table_id"]
            if row["type"] == EventType_SEATED:
                open_seats[tid] = ts
            elif row["type"] == EventType_VACATED and tid in open_seats:
                d = ts - open_seats.pop(tid)
                if 180 < d < 4 * 3600:  # ignore tiny flickers and all-day outliers
                    durations.append(d)
        return durations[-limit:]

    def business_dates(self) -> list[str]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT DISTINCT business_date FROM events ORDER BY business_date"
            )
            return [row[0] for row in cur.fetchall()]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> dict:
        return {
            "timestamp": row["ts"],
            "type": row["type"],
            "table_id": row["table_id"],
            **json.loads(row["payload"]),
        }
