from datetime import datetime
from pathlib import Path
import sqlite3
import time
from typing import Optional
import uuid
from src.geometry import PostureMetrics


class TelemetryLogger:
    def __init__(self, db_path: str = "data/telemetry.db", mode: str = "hud"):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.session_id = uuid.uuid4().hex[:10]
        self.conn = sqlite3.connect(str(path))
        self._init_tables()

        now_iso = datetime.now().isoformat(timespec="seconds")
        self.conn.execute(
            "INSERT INTO sessions (session_id, started_at, mode) VALUES (?, ?, ?)",
            (self.session_id, now_iso, mode),
        )
        self.conn.commit()

        self._current_status: Optional[str] = None
        self._current_event_id: Optional[int] = None
        self._event_start_mono: float = time.monotonic()
        self._last_flush_mono: float = self._event_start_mono

    def _init_tables(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                mode TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS posture_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                status TEXT NOT NULL,
                start_ts TEXT NOT NULL,
                end_ts TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                vertical_ratio REAL,
                shoulder_tilt_deg REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );
            """
        )
        self.conn.commit()

    def _finalize_current_event(self, now_iso: str, now_mono: float) -> None:
        if self._current_event_id is None:
            return
        duration = round(max(0.0, now_mono - self._event_start_mono), 2)
        self.conn.execute(
            "UPDATE posture_events SET end_ts = ?, duration_sec = ? WHERE id = ?",
            (now_iso, duration, self._current_event_id),
        )

    def record(self, status: str, metrics: Optional[PostureMetrics]) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        now_mono = time.monotonic()

        if status != self._current_status:
            # Close out the previous posture span and start a fresh one
            self._finalize_current_event(now_iso, now_mono)

            v_ratio = round(metrics.vertical_ratio, 4) if metrics else None
            tilt = round(metrics.shoulder_tilt_deg, 2) if metrics else None

            cursor = self.conn.execute(
                """
                INSERT INTO posture_events
                (session_id, status, start_ts, end_ts, duration_sec, vertical_ratio, shoulder_tilt_deg)
                VALUES (?, ?, ?, ?, 0.0, ?, ?)
                """,
                (self.session_id, status, now_iso, now_iso, v_ratio, tilt),
            )
            self.conn.commit()

            self._current_status = status
            self._current_event_id = cursor.lastrowid
            self._event_start_mono = now_mono
            self._last_flush_mono = now_mono

        elif now_mono - self._last_flush_mono >= 5.0:
            # Checkpoint ongoing span every 5s so unexpected exits don't lose duration
            self._finalize_current_event(now_iso, now_mono)
            self.conn.commit()
            self._last_flush_mono = now_mono

    def close(self) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        now_mono = time.monotonic()
        self._finalize_current_event(now_iso, now_mono)
        self.conn.execute(
            "UPDATE sessions SET ended_at = ? WHERE session_id = ?",
            (now_iso, self.session_id),
        )
        self.conn.commit()
        self.conn.close()