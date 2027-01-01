"""SQLite store for readings, scores, events, alerts, data-quality and meta.

Design notes
------------
* One DB file (config: ``data.db_path``, default ``data/energy.db``), gitignored.
* Timestamps are naive UTC ISO strings ``YYYY-MM-DD HH:MM:SS`` so lexicographic order
  equals chronological order.
* Ingestion is idempotent (``INSERT OR IGNORE`` / primary key on ts), so re-running or
  resuming after a crash never duplicates rows.
* Integrity rules live in the schema:
    - at most ONE open (PENDING/ACTIVE) event at a time (partial unique index);
    - at most ONE alert row per event (UNIQUE event_id) -> a restarted pipeline cannot
      send a second alert for the same event.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from energy_anomaly.config import load_config, resolve_path

SCHEMA_VERSION = 3  # v3: alerts.kind + UNIQUE(event_id, kind) (activation / resolution notices)

ALERTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    kind TEXT NOT NULL DEFAULT 'activation' CHECK (kind IN ('activation', 'resolution')),
    created_at TEXT NOT NULL,
    channel TEXT NOT NULL,
    ok INTEGER NOT NULL DEFAULT 0 CHECK (ok IN (0, 1)),
    error TEXT,
    payload TEXT NOT NULL,
    UNIQUE(event_id, kind)
);
"""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS readings (
    ts TEXT PRIMARY KEY,
    power_kw REAL NOT NULL,
    interpolated INTEGER NOT NULL DEFAULT 0 CHECK (interpolated IN (0, 1))
);

CREATE TABLE IF NOT EXISTS scores (
    ts TEXT PRIMARY KEY,
    actual_kw REAL NOT NULL,
    expected_kw REAL NOT NULL,
    spread_kw REAL NOT NULL,
    score REAL NOT NULL,
    model_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    onset_ts TEXT NOT NULL,
    resolved_ts TEXT,
    state TEXT NOT NULL CHECK (state IN ('PENDING', 'ACTIVE', 'RESOLVED')),
    hits INTEGER NOT NULL DEFAULT 0,
    peak_ts TEXT,
    peak_kw REAL,
    expected_kw REAL,
    score REAL,
    multiplier REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- at most one open (PENDING or ACTIVE) event at any time
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_one_open
    ON events((1)) WHERE state IN ('PENDING', 'ACTIVE');

""" + ALERTS_TABLE_SQL + """

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dq_summary (
    home INTEGER PRIMARY KEY,
    captured_at TEXT NOT NULL,
    rows_1min INTEGER,
    valid_minutes INTEGER,
    missing_minutes INTEGER,
    coverage_pct REAL,
    interpolated_minutes INTEGER,
    longest_gap_minutes INTEGER,
    payload TEXT NOT NULL
);
"""

TABLES = ("readings", "scores", "events", "alerts", "meta", "dq_summary")


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string with seconds precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ts_to_str(ts: Any) -> str:
    """Normalise a timestamp-like value to a naive UTC ``YYYY-MM-DD HH:MM:SS`` string."""
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.strftime("%Y-%m-%d %H:%M:%S")


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with the project's pragmas (FK on, WAL, row factory)."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db(db_path: str | Path) -> Path:
    """Create the schema if missing and record the schema version. Idempotent."""
    path = Path(db_path)
    conn = connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
        with conn:
            # lightweight migration for DBs created before events.hits existed
            event_cols = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
            if "hits" not in event_cols:
                conn.execute("ALTER TABLE events ADD COLUMN hits INTEGER NOT NULL DEFAULT 0")

        # v3 migration: alerts gets kind + UNIQUE(event_id, kind) instead of UNIQUE(event_id).
        # SQLite cannot alter constraints in place, so rebuild the table preserving rows.
        alert_cols = {row[1] for row in conn.execute("PRAGMA table_info(alerts)")}
        if alert_cols and "kind" not in alert_cols:
            conn.execute("PRAGMA foreign_keys = OFF")
            try:
                with conn:
                    conn.execute("ALTER TABLE alerts RENAME TO alerts_v2")
                    conn.execute(ALERTS_TABLE_SQL)
                    conn.execute(
                        "INSERT INTO alerts(id, event_id, kind, created_at, channel, ok, error, payload) "
                        "SELECT id, event_id, 'activation', created_at, channel, ok, error, payload FROM alerts_v2"
                    )
                    conn.execute("DROP TABLE alerts_v2")
            finally:
                conn.execute("PRAGMA foreign_keys = ON")

        with conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(SCHEMA_VERSION),),
            )
    finally:
        conn.close()
    return path


# --------------------------------------------------------------------------- meta


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    """Upsert a JSON-encoded meta value."""
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, json.dumps(value, default=str)),
    )


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    """Read a JSON-encoded meta value, or ``default`` if absent."""
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    return json.loads(row["value"])


# ------------------------------------------------------------------------- ingest


def insert_readings(conn: sqlite3.Connection, rows: Iterable[tuple[str, float, int]]) -> int:
    """Insert (ts, power_kw, interpolated) rows, ignoring existing timestamps.

    Returns the number of newly inserted rows.
    """
    before = conn.total_changes
    conn.executemany(
        "INSERT OR IGNORE INTO readings(ts, power_kw, interpolated) VALUES(?, ?, ?)",
        rows,
    )
    return conn.total_changes - before


def ingest_parquet(
    conn: sqlite3.Connection,
    parquet_path: str | Path,
    limit: int | None = None,
    batch_size: int = 50_000,
) -> dict[str, int]:
    """Ingest the aggregate readings from a tracked 1-min REFIT parquet file.

    Rows with NaN ``aggregate_kw`` (long gaps) are skipped. Safe to re-run and to
    resume after an interruption: only missing timestamps are inserted.
    """
    df = pd.read_parquet(parquet_path, columns=["aggregate_kw", "interpolated"])
    if limit is not None:
        df = df.iloc[:limit]
    valid = df[df["aggregate_kw"].notna()]
    idx = pd.DatetimeIndex(valid.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    ts = idx.strftime("%Y-%m-%d %H:%M:%S")
    power = valid["aggregate_kw"].astype(float).to_numpy()
    interp = valid["interpolated"].fillna(0).astype(int).to_numpy()

    inserted = 0
    with conn:
        for start in range(0, len(valid), batch_size):
            stop = min(start + batch_size, len(valid))
            batch = zip(ts[start:stop].tolist(), power[start:stop].tolist(), interp[start:stop].tolist())
            inserted += insert_readings(conn, batch)
    return {
        "rows_in_file": int(len(df)),
        "valid_rows": int(len(valid)),
        "inserted": int(inserted),
        "already_present": int(len(valid) - inserted),
    }


def upsert_scores(conn: sqlite3.Connection, scores: pd.DataFrame, model_version: str) -> int:
    """Write score rows (index = ts; columns actual_kw, expected_kw, spread_kw, score).

    Upsert by timestamp: re-scoring the same minute replaces the previous row. Rows with
    any missing value are skipped. Returns the number of rows written.
    """
    required = {"actual_kw", "expected_kw", "spread_kw", "score"}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"scores frame is missing columns: {sorted(missing)}")
    df = scores.dropna(subset=list(required))
    if df.empty:
        return 0
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    ts = idx.strftime("%Y-%m-%d %H:%M:%S").tolist()
    rows = [
        (t, float(a), float(e), float(s), float(sc), model_version)
        for t, a, e, s, sc in zip(
            ts,
            df["actual_kw"].to_numpy(),
            df["expected_kw"].to_numpy(),
            df["spread_kw"].to_numpy(),
            df["score"].to_numpy(),
        )
    ]
    with conn:
        conn.executemany(
            """
            INSERT INTO scores(ts, actual_kw, expected_kw, spread_kw, score, model_version)
            VALUES(?, ?, ?, ?, ?, ?)
            ON CONFLICT(ts) DO UPDATE SET
                actual_kw = excluded.actual_kw,
                expected_kw = excluded.expected_kw,
                spread_kw = excluded.spread_kw,
                score = excluded.score,
                model_version = excluded.model_version
            """,
            rows,
        )
    return len(rows)


def ingest_dq_json(conn: sqlite3.Connection, dq_path: str | Path) -> None:
    """Store the data-quality summary for a home (upsert by home number)."""
    stats = json.loads(Path(dq_path).read_text(encoding="utf-8"))
    home = int(stats.get("home", 0))
    with conn:
        conn.execute(
            """
            INSERT INTO dq_summary(home, captured_at, rows_1min, valid_minutes, missing_minutes,
                                   coverage_pct, interpolated_minutes, longest_gap_minutes, payload)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(home) DO UPDATE SET
                captured_at = excluded.captured_at,
                rows_1min = excluded.rows_1min,
                valid_minutes = excluded.valid_minutes,
                missing_minutes = excluded.missing_minutes,
                coverage_pct = excluded.coverage_pct,
                interpolated_minutes = excluded.interpolated_minutes,
                longest_gap_minutes = excluded.longest_gap_minutes,
                payload = excluded.payload
            """,
            (
                home,
                utc_now_iso(),
                stats.get("rows_1min"),
                stats.get("valid_minutes"),
                stats.get("missing_minutes"),
                stats.get("coverage_pct"),
                stats.get("interpolated_minutes"),
                stats.get("longest_gap_minutes"),
                json.dumps(stats),
            ),
        )


def ingest_from_config(
    cfg: Mapping[str, Any] | None = None,
    home: int | None = None,
    db_path: str | Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Init DB, ingest the primary home's tracked parquet + DQ json, record meta."""
    cfg = cfg or load_config()
    home = int(home if home is not None else cfg["data"]["primary_home"])
    db = Path(db_path) if db_path else resolve_path(cfg["data"]["db_path"])
    data_dir = resolve_path(cfg["data"]["tracked_1min_dir"])
    parquet_path = data_dir / f"house{home}_1min.parquet"
    dq_path = data_dir / f"house{home}_dq.json"

    init_db(db)
    conn = connect(db)
    try:
        stats = ingest_parquet(conn, parquet_path, limit=limit)
        if dq_path.exists():
            ingest_dq_json(conn, dq_path)
        with conn:
            set_meta(conn, "primary_home", home)
            set_meta(conn, "data_source", parquet_path.name)
            last = get_meta(conn, "last_ingest", {}) or {}
            set_meta(
                conn,
                "last_ingest",
                {
                    "at": utc_now_iso(),
                    "home": home,
                    "inserted": stats["inserted"],
                    "valid_rows": stats["valid_rows"],
                    "total_runs": int(last.get("total_runs", 0)) + 1,
                },
            )
    finally:
        conn.close()
    return {"db_path": str(db), "home": home, "parquet": str(parquet_path), **stats}


# -------------------------------------------------------------------------- query


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Row counts for every table (useful for CLI output and tests)."""
    return {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in TABLES}


def get_reading(conn: sqlite3.Connection, ts: Any) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM readings WHERE ts = ?", (ts_to_str(ts),)).fetchone()


def latest_reading_ts(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT MAX(ts) AS ts FROM readings").fetchone()
    return row["ts"] if row and row["ts"] else None
