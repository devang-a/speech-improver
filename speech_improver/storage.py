"""SQLite persistence for verified utterances, chunk audit trail, and habit focus."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
import re
from typing import Any, Iterator
from zoneinfo import ZoneInfo

from speech_improver.dedup import PreclaimedWindow

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_iso_date(val: str) -> str:
    s = str(val).strip()
    if not _ISO_DATE_RE.match(s):
        raise ValueError(f"Invalid local_date {val!r}; expected YYYY-MM-DD.")
    date.fromisoformat(s)
    return s

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS chunks_audit (
    chunk_key TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    source TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    duration_sec REAL NOT NULL,
    snr_db REAL NOT NULL,
    status TEXT NOT NULL,            -- kept | kept_partial | dropped_overlap | dropped_same_device_dup | rejected_other_speaker | rejected_no_speech | failed
    superseded_by TEXT,
    active_intervals_json TEXT NOT NULL DEFAULT '[]',
    max_speaker_sim REAL,
    utterances_created INTEGER NOT NULL DEFAULT 0,
    audio_deleted INTEGER NOT NULL DEFAULT 0,
    processed_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_start ON chunks_audit(start_ms);
CREATE INDEX IF NOT EXISTS idx_chunks_end ON chunks_audit(end_ms);

CREATE TABLE IF NOT EXISTS utterances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_key TEXT NOT NULL,
    source TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    local_date TEXT NOT NULL,        -- YYYY-MM-DD in user's configured timezone
    duration_sec REAL NOT NULL,
    speech_sec REAL NOT NULL,
    speaker_similarity REAL NOT NULL,
    language TEXT NOT NULL,
    text TEXT NOT NULL,              -- Exact raw verbatim text (fillers preserved)
    words_json TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    wpm REAL NOT NULL,
    pause_count INTEGER NOT NULL,
    long_pause_count INTEGER NOT NULL,
    avg_pause_sec REAL NOT NULL,
    filler_count INTEGER NOT NULL,
    fillers_per_min REAL NOT NULL,
    filler_breakdown_json TEXT NOT NULL,
    hedge_count INTEGER NOT NULL,
    hedges_per_min REAL NOT NULL,
    hedge_breakdown_json TEXT NOT NULL,
    repetition_count INTEGER NOT NULL,
    avg_sentence_words REAL NOT NULL,
    snr_db REAL NOT NULL,
    energy_dropoff_ratio REAL NOT NULL,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY(chunk_key) REFERENCES chunks_audit(chunk_key)
);

CREATE INDEX IF NOT EXISTS idx_utterances_date ON utterances(local_date);
CREATE INDEX IF NOT EXISTS idx_utterances_start ON utterances(start_ms);

CREATE TABLE IF NOT EXISTS focus_habits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    habit_key TEXT NOT NULL,          -- e.g. fillers_per_min | hedges_per_min | wpm | trailing_off | custom
    title TEXT NOT NULL,
    target_description TEXT NOT NULL,
    started_date TEXT NOT NULL,
    ended_date TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS practice_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_key TEXT UNIQUE NOT NULL,
    local_date TEXT NOT NULL,
    started_at_ms INTEGER NOT NULL,
    ended_at_ms INTEGER NOT NULL,
    duration_sec REAL NOT NULL,
    speech_sec REAL NOT NULL,
    topic_title TEXT NOT NULL,
    topic_goal TEXT NOT NULL,
    target_minutes REAL NOT NULL,
    watchlist_json TEXT NOT NULL,
    text TEXT NOT NULL,               -- Exact raw verbatim transcript (fillers preserved)
    words_json TEXT NOT NULL,
    annotations_json TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    wpm REAL NOT NULL,
    pause_count INTEGER NOT NULL,
    deliberate_pause_count INTEGER NOT NULL,
    long_pause_count INTEGER NOT NULL,
    avg_pause_sec REAL NOT NULL,
    filler_count INTEGER NOT NULL,
    fillers_per_min REAL NOT NULL,
    filler_breakdown_json TEXT NOT NULL,
    hedge_count INTEGER NOT NULL,
    hedges_per_min REAL NOT NULL,
    hedge_breakdown_json TEXT NOT NULL,
    watchlist_hits_json TEXT NOT NULL,
    repetition_count INTEGER NOT NULL,
    avg_sentence_words REAL NOT NULL,
    snr_db REAL NOT NULL,
    energy_dropoff_ratio REAL NOT NULL,
    coaching_json TEXT NOT NULL,
    ai_coaching_json TEXT,
    audio_path TEXT,
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_practice_date ON practice_sessions(local_date);
CREATE INDEX IF NOT EXISTS idx_practice_started ON practice_sessions(started_at_ms);

CREATE TABLE IF NOT EXISTS ai_drills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drill_key TEXT NOT NULL,
    category TEXT NOT NULL,
    focus_key TEXT NOT NULL,
    title TEXT NOT NULL,
    goal TEXT NOT NULL,
    target_minutes REAL NOT NULL,
    watchlist_json TEXT NOT NULL,
    cues_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    source_model TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ai_drills_active ON ai_drills(active, id);

CREATE TABLE IF NOT EXISTS daily_ai_reviews (
    local_date TEXT PRIMARY KEY,
    utterance_count INTEGER NOT NULL,
    word_count INTEGER NOT NULL,
    ai_coaching_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
"""


@dataclass
class PracticeSessionRecord:
    session_key: str
    local_date: str
    started_at_ms: int
    ended_at_ms: int
    duration_sec: float
    speech_sec: float
    topic_title: str
    topic_goal: str
    target_minutes: float
    watchlist_json: str
    text: str
    words_json: str
    annotations_json: str
    word_count: int
    wpm: float
    pause_count: int
    deliberate_pause_count: int
    long_pause_count: int
    avg_pause_sec: float
    filler_count: int
    fillers_per_min: float
    filler_breakdown_json: str
    hedge_count: int
    hedges_per_min: float
    hedge_breakdown_json: str
    watchlist_hits_json: str
    repetition_count: int
    avg_sentence_words: float
    snr_db: float
    energy_dropoff_ratio: float
    coaching_json: str
    audio_path: str | None = None


@dataclass
class UtteranceRecord:
    chunk_key: str
    source: str
    start_ms: int
    end_ms: int
    local_date: str
    duration_sec: float
    speech_sec: float
    speaker_similarity: float
    language: str
    text: str
    words_json: str
    word_count: int
    wpm: float
    pause_count: int
    long_pause_count: int
    avg_pause_sec: float
    filler_count: int
    fillers_per_min: float
    filler_breakdown_json: str
    hedge_count: int
    hedges_per_min: float
    hedge_breakdown_json: str
    repetition_count: int
    avg_sentence_words: float
    snr_db: float
    energy_dropoff_ratio: float


def local_date_from_epoch_ms(epoch_ms: int, tz_name: str = "Asia/Kolkata") -> str:
    dt = datetime.fromtimestamp(epoch_ms / 1000.0, tz=timezone.utc).astimezone(ZoneInfo(tz_name))
    return dt.strftime("%Y-%m-%d")


class SpeechStore:
    """Thin transactional wrapper over SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe migration for existing DBs created before active_intervals_json existed
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(chunks_audit)").fetchall()
            }
            if "active_intervals_json" not in cols:
                conn.execute(
                    "ALTER TABLE chunks_audit ADD COLUMN active_intervals_json TEXT NOT NULL DEFAULT '[]'"
                )
            pcols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(practice_sessions)").fetchall()
            }
            if "ai_coaching_json" not in pcols:
                conn.execute("ALTER TABLE practice_sessions ADD COLUMN ai_coaching_json TEXT")

    def has_chunk(self, chunk_key: str) -> bool:
        """Return True only if chunk_key was already processed cleanly (excludes 'failed' so retries work)."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM chunks_audit WHERE chunk_key = ? AND status != 'failed'",
                (chunk_key,),
            ).fetchone()
            return row is not None

    def get_committed_windows(
        self,
        min_start_ms: int,
        max_end_ms: int,
    ) -> list[PreclaimedWindow]:
        """Return already-committed UTC windows overlapping [min_start_ms, max_end_ms].

        Seeds cross-batch deduplication so phone chunks synced after Mac chunks were
        already processed are still deduplicated against Mac's kept windows.
        """
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT chunk_key, source, start_ms, end_ms, active_intervals_json
                FROM chunks_audit
                WHERE status IN ('kept', 'kept_partial')
                  AND end_ms >= ?
                  AND start_ms <= ?
                ORDER BY start_ms ASC
                """,
                (int(min_start_ms), int(max_end_ms)),
            ).fetchall()

        windows: list[PreclaimedWindow] = []
        for r in rows:
            raw_ivs = r["active_intervals_json"] or "[]"
            try:
                parsed = json.loads(raw_ivs)
            except Exception:
                parsed = []
            if isinstance(parsed, list) and parsed:
                for iv in parsed:
                    if isinstance(iv, list) and len(iv) == 2:
                        s, e = int(iv[0]), int(iv[1])
                        if e > s:
                            windows.append(
                                PreclaimedWindow(
                                    start_ms=s,
                                    end_ms=e,
                                    source=str(r["source"]),
                                    chunk_key=str(r["chunk_key"]),
                                )
                            )
            else:
                s, e = int(r["start_ms"]), int(r["end_ms"])
                if e > s:
                    windows.append(
                        PreclaimedWindow(
                            start_ms=s,
                            end_ms=e,
                            source=str(r["source"]),
                            chunk_key=str(r["chunk_key"]),
                        )
                    )
        return windows

    def record_chunk_and_utterances(
        self,
        *,
        chunk_key: str,
        filename: str,
        source: str,
        start_ms: int,
        end_ms: int,
        duration_sec: float,
        snr_db: float,
        status: str,
        superseded_by: str | None,
        max_speaker_sim: float | None,
        utterances: list[UtteranceRecord],
        active_intervals: list[tuple[int, int]] | None = None,
        audio_deleted: bool = False,
    ) -> None:
        """Atomically persist chunk audit row + all extracted utterances (FK-safe upsert)."""
        now = datetime.now(timezone.utc).isoformat()
        intervals_json = json.dumps([[int(s), int(e)] for s, e in (active_intervals or [])])
        with self._connection() as conn:
            # In-place UPSERT avoids deleting parent row (which would violate FK on utterances)
            conn.execute(
                """
                INSERT INTO chunks_audit (
                    chunk_key, filename, source, start_ms, end_ms, duration_sec,
                    snr_db, status, superseded_by, active_intervals_json, max_speaker_sim,
                    utterances_created, audio_deleted, processed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_key) DO UPDATE SET
                    filename = excluded.filename,
                    source = excluded.source,
                    start_ms = excluded.start_ms,
                    end_ms = excluded.end_ms,
                    duration_sec = excluded.duration_sec,
                    snr_db = excluded.snr_db,
                    status = excluded.status,
                    superseded_by = excluded.superseded_by,
                    active_intervals_json = excluded.active_intervals_json,
                    max_speaker_sim = excluded.max_speaker_sim,
                    utterances_created = excluded.utterances_created,
                    audio_deleted = excluded.audio_deleted,
                    processed_at_utc = excluded.processed_at_utc
                """,
                (
                    chunk_key,
                    filename,
                    source,
                    int(start_ms),
                    int(end_ms),
                    float(duration_sec),
                    float(snr_db),
                    status,
                    superseded_by,
                    intervals_json,
                    max_speaker_sim,
                    len(utterances),
                    1 if audio_deleted else 0,
                    now,
                ),
            )
            # Clear prior utterances on re-process of same chunk_key to stay idempotent
            conn.execute("DELETE FROM utterances WHERE chunk_key = ?", (chunk_key,))
            for u in utterances:
                conn.execute(
                    """
                    INSERT INTO utterances (
                        chunk_key, source, start_ms, end_ms, local_date,
                        duration_sec, speech_sec, speaker_similarity, language,
                        text, words_json, word_count, wpm, pause_count,
                        long_pause_count, avg_pause_sec, filler_count,
                        fillers_per_min, filler_breakdown_json, hedge_count,
                        hedges_per_min, hedge_breakdown_json, repetition_count,
                        avg_sentence_words, snr_db, energy_dropoff_ratio,
                        created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        u.chunk_key,
                        u.source,
                        int(u.start_ms),
                        int(u.end_ms),
                        u.local_date,
                        float(u.duration_sec),
                        float(u.speech_sec),
                        float(u.speaker_similarity),
                        u.language,
                        u.text,
                        u.words_json,
                        int(u.word_count),
                        float(u.wpm),
                        int(u.pause_count),
                        int(u.long_pause_count),
                        float(u.avg_pause_sec),
                        int(u.filler_count),
                        float(u.fillers_per_min),
                        u.filler_breakdown_json,
                        int(u.hedge_count),
                        float(u.hedges_per_min),
                        u.hedge_breakdown_json,
                        int(u.repetition_count),
                        float(u.avg_sentence_words),
                        float(u.snr_db),
                        float(u.energy_dropoff_ratio),
                        now,
                    ),
                )

    def mark_audio_deleted(self, chunk_key: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE chunks_audit SET audio_deleted = 1 WHERE chunk_key = ?",
                (chunk_key,),
            )

    def mark_chunk_status(self, chunk_key: str, status: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE chunks_audit SET status = ? WHERE chunk_key = ?",
                (status, chunk_key),
            )

    def get_utterances(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int | None = None,
        newest_first: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if start_date:
            clauses.append("local_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("local_date <= ?")
            params.append(end_date)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "DESC" if newest_first else "ASC"
        lim = f"LIMIT {int(limit)}" if limit is not None else ""
        sql = f"SELECT * FROM utterances {where} ORDER BY start_ms {order} {lim}"
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["filler_breakdown"] = json.loads(item["filler_breakdown_json"])
            item["hedge_breakdown"] = json.loads(item["hedge_breakdown_json"])
            out.append(item)
        return out

    def get_daily_summary(self, days: int = 30) -> list[dict[str, Any]]:
        # Exclude word_count = 0 (--audio-only clips) from WPM / sentence / filler / hedge rates
        sql = """
        SELECT
            local_date,
            COUNT(*) AS utterance_count,
            SUM(word_count) AS total_words,
            ROUND(SUM(duration_sec) / 60.0, 2) AS total_minutes,
            ROUND(SUM(speech_sec) / 60.0, 2) AS speech_minutes,
            ROUND(COALESCE(AVG(CASE WHEN word_count > 0 AND wpm > 0 THEN wpm END), 0.0), 1) AS avg_wpm,
            SUM(filler_count) AS total_fillers,
            ROUND(
                CASE WHEN SUM(CASE WHEN word_count > 0 THEN duration_sec ELSE 0 END) > 0
                THEN SUM(filler_count) / (SUM(CASE WHEN word_count > 0 THEN duration_sec ELSE 0 END) / 60.0)
                ELSE 0 END, 2
            ) AS fillers_per_min,
            SUM(hedge_count) AS total_hedges,
            ROUND(
                CASE WHEN SUM(CASE WHEN word_count > 0 THEN duration_sec ELSE 0 END) > 0
                THEN SUM(hedge_count) / (SUM(CASE WHEN word_count > 0 THEN duration_sec ELSE 0 END) / 60.0)
                ELSE 0 END, 2
            ) AS hedges_per_min,
            SUM(repetition_count) AS total_repetitions,
            ROUND(COALESCE(AVG(CASE WHEN word_count > 0 THEN avg_sentence_words END), 0.0), 1) AS avg_sentence_words,
            ROUND(AVG(energy_dropoff_ratio), 3) AS avg_dropoff,
            SUM(CASE WHEN source = 'mac' THEN 1 ELSE 0 END) AS mac_utterances,
            SUM(CASE WHEN source = 'phone' THEN 1 ELSE 0 END) AS phone_utterances,
            ROUND(SUM(CASE WHEN source = 'mac' THEN duration_sec ELSE 0 END) / 60.0, 2) AS mac_minutes,
            ROUND(SUM(CASE WHEN source = 'phone' THEN duration_sec ELSE 0 END) / 60.0, 2) AS phone_minutes
        FROM utterances
        GROUP BY local_date
        ORDER BY local_date DESC
        LIMIT ?
        """
        with self._connection() as conn:
            rows = conn.execute(sql, (int(days),)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_audit_counts(self) -> dict[str, int]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM chunks_audit GROUP BY status"
            ).fetchall()
        return {str(r["status"]): int(r["cnt"]) for r in rows}

    def set_focus_habit(self, habit_key: str, title: str, target_description: str, started_date: str) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            conn.execute(
                "UPDATE focus_habits SET active = 0, ended_date = ? WHERE active = 1",
                (started_date,),
            )
            cur = conn.execute(
                """
                INSERT INTO focus_habits (habit_key, title, target_description, started_date, active, created_at_utc)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (habit_key, title, target_description, started_date, now),
            )
            return int(cur.lastrowid or 0)

    def get_active_focus(self) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM focus_habits WHERE active = 1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def record_practice_session(self, rec: PracticeSessionRecord) -> int:
        """Atomically insert or update a focused practice session record."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO practice_sessions (
                    session_key, local_date, started_at_ms, ended_at_ms,
                    duration_sec, speech_sec, topic_title, topic_goal, target_minutes,
                    watchlist_json, text, words_json, annotations_json,
                    word_count, wpm, pause_count, deliberate_pause_count,
                    long_pause_count, avg_pause_sec, filler_count, fillers_per_min,
                    filler_breakdown_json, hedge_count, hedges_per_min,
                    hedge_breakdown_json, watchlist_hits_json, repetition_count,
                    avg_sentence_words, snr_db, energy_dropoff_ratio,
                    coaching_json, audio_path, created_at_utc
                ) VALUES (
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?
                )
                ON CONFLICT(session_key) DO UPDATE SET
                    local_date = excluded.local_date,
                    started_at_ms = excluded.started_at_ms,
                    ended_at_ms = excluded.ended_at_ms,
                    duration_sec = excluded.duration_sec,
                    speech_sec = excluded.speech_sec,
                    topic_title = excluded.topic_title,
                    topic_goal = excluded.topic_goal,
                    target_minutes = excluded.target_minutes,
                    watchlist_json = excluded.watchlist_json,
                    text = excluded.text,
                    words_json = excluded.words_json,
                    annotations_json = excluded.annotations_json,
                    word_count = excluded.word_count,
                    wpm = excluded.wpm,
                    pause_count = excluded.pause_count,
                    deliberate_pause_count = excluded.deliberate_pause_count,
                    long_pause_count = excluded.long_pause_count,
                    avg_pause_sec = excluded.avg_pause_sec,
                    filler_count = excluded.filler_count,
                    fillers_per_min = excluded.fillers_per_min,
                    filler_breakdown_json = excluded.filler_breakdown_json,
                    hedge_count = excluded.hedge_count,
                    hedges_per_min = excluded.hedges_per_min,
                    hedge_breakdown_json = excluded.hedge_breakdown_json,
                    watchlist_hits_json = excluded.watchlist_hits_json,
                    repetition_count = excluded.repetition_count,
                    avg_sentence_words = excluded.avg_sentence_words,
                    snr_db = excluded.snr_db,
                    energy_dropoff_ratio = excluded.energy_dropoff_ratio,
                    coaching_json = excluded.coaching_json,
                    audio_path = excluded.audio_path,
                    created_at_utc = excluded.created_at_utc
                """,
                (
                    rec.session_key,
                    rec.local_date,
                    int(rec.started_at_ms),
                    int(rec.ended_at_ms),
                    float(rec.duration_sec),
                    float(rec.speech_sec),
                    rec.topic_title,
                    rec.topic_goal,
                    float(rec.target_minutes),
                    rec.watchlist_json,
                    rec.text,
                    rec.words_json,
                    rec.annotations_json,
                    int(rec.word_count),
                    float(rec.wpm),
                    int(rec.pause_count),
                    int(rec.deliberate_pause_count),
                    int(rec.long_pause_count),
                    float(rec.avg_pause_sec),
                    int(rec.filler_count),
                    float(rec.fillers_per_min),
                    rec.filler_breakdown_json,
                    int(rec.hedge_count),
                    float(rec.hedges_per_min),
                    rec.hedge_breakdown_json,
                    rec.watchlist_hits_json,
                    int(rec.repetition_count),
                    float(rec.avg_sentence_words),
                    float(rec.snr_db),
                    float(rec.energy_dropoff_ratio),
                    rec.coaching_json,
                    rec.audio_path,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM practice_sessions WHERE session_key = ?",
                (rec.session_key,),
            ).fetchone()
            return int(row["id"]) if row else 0

    @staticmethod
    def _hydrate_practice_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for json_col, out_key, default in (
            ("watchlist_json", "watchlist", []),
            ("annotations_json", "annotations", []),
            ("filler_breakdown_json", "filler_breakdown", {}),
            ("hedge_breakdown_json", "hedge_breakdown", {}),
            ("watchlist_hits_json", "watchlist_hits", {}),
            ("coaching_json", "coaching", {}),
        ):
            try:
                item[out_key] = json.loads(item.get(json_col) or json.dumps(default))
            except Exception:
                item[out_key] = default
        raw_ai = item.get("ai_coaching_json")
        if raw_ai:
            try:
                item["ai_coaching"] = json.loads(raw_ai)
            except Exception:
                item["ai_coaching"] = None
        else:
            item["ai_coaching"] = None
        return item

    def get_practice_sessions(
        self,
        *,
        limit: int = 20,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if start_date:
            clauses.append("local_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("local_date <= ?")
            params.append(end_date)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM practice_sessions {where} ORDER BY started_at_ms DESC LIMIT ?"
        params.append(int(limit))
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._hydrate_practice_row(r) for r in rows]

    def get_practice_session(self, session_id: int) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM practice_sessions WHERE id = ?",
                (int(session_id),),
            ).fetchone()
        return self._hydrate_practice_row(row) if row else None

    def delete_practice_session(self, session_id: int) -> bool:
        with self._connection() as conn:
            cur = conn.execute(
                "DELETE FROM practice_sessions WHERE id = ?",
                (int(session_id),),
            )
            return cur.rowcount > 0

    def update_practice_ai_coaching(self, session_id: int, ai_coaching: dict[str, Any]) -> bool:
        """Persist Gemini 4 Neon / AI coaching output onto an existing practice session."""
        payload = json.dumps(ai_coaching, ensure_ascii=False, allow_nan=False)
        with self._connection() as conn:
            cur = conn.execute(
                "UPDATE practice_sessions SET ai_coaching_json = ? WHERE id = ?",
                (payload, int(session_id)),
            )
            return cur.rowcount > 0

    def save_ai_drills(self, drills: list[dict[str, Any]], source_model: str) -> int:
        """Replace active AI-tailored speaking drills atomically."""
        import math

        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            conn.execute("UPDATE ai_drills SET active = 0 WHERE active = 1")
            count = 0
            for idx, d in enumerate(drills):
                if not isinstance(d, dict):
                    raise ValueError("Each drill must be a JSON object.")
                raw_mins = float(d.get("target_minutes") or 6.0)
                if not math.isfinite(raw_mins):
                    raw_mins = 6.0
                raw_mins = max(1.0, min(30.0, raw_mins))
                wl = d.get("watchlist")
                watchlist_clean = [str(x).strip() for x in wl if str(x).strip()] if isinstance(wl, list) else []
                cues_raw = d.get("cues")
                cues_clean = [str(x).strip() for x in cues_raw if str(x).strip()] if isinstance(cues_raw, list) else []
                conn.execute(
                    """
                    INSERT INTO ai_drills (
                        drill_key, category, focus_key, title, goal,
                        target_minutes, watchlist_json, cues_json, reason,
                        source_model, active, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        str(d.get("id") or f"ai_drill_{idx + 1}"),
                        str(d.get("category") or "AI Tailored"),
                        str(d.get("focus_key") or "ai_custom"),
                        str(d.get("title") or "").strip(),
                        str(d.get("goal") or "").strip(),
                        raw_mins,
                        json.dumps(watchlist_clean, allow_nan=False),
                        json.dumps(cues_clean, allow_nan=False),
                        str(d.get("reason") or "Tailored by Gemini 4 Neon from your speech history."),
                        source_model,
                        now,
                    ),
                )
                count += 1
            return count

    def get_active_ai_drills(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM ai_drills WHERE active = 1 ORDER BY id ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                watchlist = json.loads(r["watchlist_json"] or "[]")
            except Exception:
                watchlist = []
            try:
                cues = json.loads(r["cues_json"] or "[]")
            except Exception:
                cues = []
            out.append(
                {
                    "id": str(r["drill_key"]),
                    "category": str(r["category"]),
                    "focus_key": str(r["focus_key"]),
                    "title": str(r["title"]),
                    "goal": str(r["goal"]),
                    "target_minutes": float(r["target_minutes"]),
                    "watchlist": [str(x) for x in watchlist],
                    "cues": [str(x) for x in cues],
                    "reason": str(r["reason"]),
                    "source_model": str(r["source_model"]),
                    "created_at_utc": str(r["created_at_utc"]),
                }
            )
        return out

    def save_daily_ai_review(
        self,
        local_date: str,
        utterance_count: int,
        word_count: int,
        ai_coaching: dict[str, Any],
    ) -> None:
        """Upsert validated Gemini 4 Neon daily coaching brief for a local YYYY-MM-DD date."""
        clean_date = _validate_iso_date(local_date)
        if not isinstance(ai_coaching, dict) or not str(ai_coaching.get("executive_summary") or "").strip():
            raise ValueError("ai_coaching must be a JSON object with a non-empty 'executive_summary'.")
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(ai_coaching, ensure_ascii=False, allow_nan=False)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO daily_ai_reviews (
                    local_date, utterance_count, word_count, ai_coaching_json, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(local_date) DO UPDATE SET
                    utterance_count = excluded.utterance_count,
                    word_count = excluded.word_count,
                    ai_coaching_json = excluded.ai_coaching_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (clean_date, max(0, int(utterance_count)), max(0, int(word_count)), payload, now),
            )

    def get_daily_ai_review(self, local_date: str | None = None) -> dict[str, Any] | None:
        """Fetch a validated daily AI review by date, or the most recent review when local_date is None."""
        with self._connection() as conn:
            if local_date is not None:
                clean_date = _validate_iso_date(local_date)
                row = conn.execute(
                    "SELECT * FROM daily_ai_reviews WHERE local_date = ?",
                    (clean_date,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM daily_ai_reviews ORDER BY local_date DESC LIMIT 1"
                ).fetchone()
        if row is None:
            return None
        try:
            ai_obj = json.loads(row["ai_coaching_json"] or "{}")
            u_cnt = int(row["utterance_count"])
            w_cnt = int(row["word_count"])
            updated = str(row["updated_at_utc"] or "")
        except Exception:
            return None
        if not isinstance(ai_obj, dict) or not str(ai_obj.get("executive_summary") or "").strip():
            return None
        return {
            "local_date": str(row["local_date"]),
            "utterance_count": max(0, u_cnt),
            "word_count": max(0, w_cnt),
            "ai_coaching": ai_obj,
            "updated_at_utc": updated,
        }
