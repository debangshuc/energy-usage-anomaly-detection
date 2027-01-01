"""Tests for the SQLite store (M3 gates): schema, idempotent ingest, resume, integrity."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.config import REPO_ROOT
from energy_anomaly.store import (
    TABLES,
    connect,
    get_meta,
    get_reading,
    ingest_dq_json,
    ingest_parquet,
    init_db,
    insert_readings,
    latest_reading_ts,
    set_meta,
    table_counts,
    ts_to_str,
)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test.db"


@pytest.fixture()
def conn(db_path: Path):
    init_db(db_path)
    c = connect(db_path)
    yield c
    c.close()


def _write_parquet(path: Path, n_valid: int = 30, gaps: int = 5) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01 00:00:00", periods=n_valid + gaps, freq="1min", name="ts")
    agg = np.linspace(0.5, 1.0, n_valid + gaps).astype("float32")
    if gaps > 0:
        agg[-gaps:] = np.nan  # trailing long gap -> must be skipped
    df = pd.DataFrame(
        {
            "aggregate_kw": agg,
            "appliance1_kw": np.zeros(n_valid + gaps, dtype="float32"),
            "interpolated": np.zeros(n_valid + gaps, dtype="int8"),
        },
        index=idx,
    )
    df.loc[idx[3], "interpolated"] = 1
    df.to_parquet(path, engine="pyarrow")
    return df


def test_schema_tables_created(conn):
    from energy_anomaly.store import SCHEMA_VERSION

    names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert set(TABLES).issubset(names)
    assert get_meta(conn, "schema_version") == SCHEMA_VERSION
    # idempotent init
    init_db(conn.execute("PRAGMA database_list").fetchone()["file"])
    assert table_counts(conn)["readings"] == 0
    # v2 migration applied: events has the hits column
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(events)")}
    assert "hits" in cols


def test_init_db_migrates_old_events_table(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    raw = sqlite3.connect(db)
    raw.executescript(
        """
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            onset_ts TEXT NOT NULL,
            resolved_ts TEXT,
            state TEXT NOT NULL,
            peak_ts TEXT, peak_kw REAL, expected_kw REAL, score REAL, multiplier REAL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta(key, value) VALUES('schema_version', '1');
        """
    )
    raw.commit()
    raw.close()
    init_db(db)
    conn = connect(db)
    try:
        from energy_anomaly.store import SCHEMA_VERSION

        cols = {r["name"] for r in conn.execute("PRAGMA table_info(events)")}
        assert "hits" in cols
        assert get_meta(conn, "schema_version") == SCHEMA_VERSION
    finally:
        conn.close()


def test_init_db_migrates_old_alerts_table_to_kinds(tmp_path):
    import sqlite3

    from energy_anomaly.store import SCHEMA_VERSION

    db = tmp_path / "old_v2.db"
    raw = sqlite3.connect(db)
    raw.executescript(
        """
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            onset_ts TEXT NOT NULL, resolved_ts TEXT,
            state TEXT NOT NULL CHECK (state IN ('PENDING','ACTIVE','RESOLVED')),
            hits INTEGER NOT NULL DEFAULT 0,
            peak_ts TEXT, peak_kw REAL, expected_kw REAL, score REAL, multiplier REAL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL UNIQUE REFERENCES events(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL, channel TEXT NOT NULL,
            ok INTEGER NOT NULL DEFAULT 0 CHECK (ok IN (0,1)),
            error TEXT, payload TEXT
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta(key, value) VALUES('schema_version', '2');
        INSERT INTO events(id, onset_ts, resolved_ts, state, hits, created_at, updated_at)
            VALUES(1, '2024-01-01 00:00:00', '2024-01-01 00:05:00', 'RESOLVED', 2, 'x', 'x');
        INSERT INTO alerts(id, event_id, created_at, channel, ok, error, payload)
            VALUES(4, 1, '2024-01-01T00:01:00Z', 'telegram', 1, NULL, '{"text": "old alert"}');
        """
    )
    raw.commit()
    raw.close()

    init_db(db)
    conn = connect(db)
    try:
        cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(alerts)")}
        assert "kind" in cols and cols["kind"]["dflt_value"] is not None
        assert get_meta(conn, "schema_version") == SCHEMA_VERSION
        old = dict(conn.execute("SELECT * FROM alerts WHERE id = 4").fetchone())
        assert old["kind"] == "activation" and old["ok"] == 1
        assert json.loads(old["payload"])["text"] == "old alert"
        assert old["event_id"] == 1

        # both kinds allowed per event; duplicate activation still rejected
        with conn:
            cur = conn.execute(
                "INSERT INTO alerts(event_id, kind, created_at, channel, ok, payload) "
                "VALUES(1, 'resolution', 'x', 'telegram', 0, '{}')"
            )
            resolution_id = cur.lastrowid
        assert resolution_id == 5  # AUTOINCREMENT continues after the preserved id 4
        with pytest.raises(sqlite3.IntegrityError):
            with conn:
                conn.execute(
                    "INSERT INTO alerts(event_id, kind, created_at, channel, ok, payload) "
                    "VALUES(1, 'activation', 'x', 'telegram', 0, '{}')"
                )
        # FK cascade still works after the table rebuild
        with conn:
            conn.execute("DELETE FROM events WHERE id = 1")
        assert conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 0
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_insert_readings_is_idempotent(conn):
    rows = [("2024-01-01 00:00:00", 0.5, 0), ("2024-01-01 00:01:00", 0.7, 1)]
    assert insert_readings(conn, rows) == 2
    conn.commit()
    assert insert_readings(conn, rows) == 0
    conn.commit()
    assert table_counts(conn)["readings"] == 2
    row = get_reading(conn, "2024-01-01 00:01:00")
    assert row["power_kw"] == pytest.approx(0.7)
    assert row["interpolated"] == 1


def test_ingest_parquet_twice_no_duplicates(conn, tmp_path):
    pq = tmp_path / "house_1min.parquet"
    df = _write_parquet(pq, n_valid=30, gaps=5)
    first = ingest_parquet(conn, pq)
    assert first == {"rows_in_file": 35, "valid_rows": 30, "inserted": 30, "already_present": 0}
    second = ingest_parquet(conn, pq)
    assert second["inserted"] == 0
    assert second["already_present"] == 30
    assert table_counts(conn)["readings"] == 30
    # NaN rows are never stored
    assert conn.execute("SELECT COUNT(*) FROM readings WHERE power_kw IS NULL").fetchone()[0] == 0
    # timestamps are stored as exact naive-UTC strings
    assert latest_reading_ts(conn) == df.index[29].strftime("%Y-%m-%d %H:%M:%S")


def test_resume_after_interruption_picks_up_missing_rows(conn, tmp_path):
    pq = tmp_path / "house_1min.parquet"
    _write_parquet(pq, n_valid=40, gaps=0)
    # simulate a crash after the first 13 rows
    partial = ingest_parquet(conn, pq, limit=13)
    assert partial["inserted"] == 13
    resumed = ingest_parquet(conn, pq)
    assert resumed["inserted"] == 27
    assert resumed["already_present"] == 13
    assert table_counts(conn)["readings"] == 40
    # distinct timestamps, strictly ordered, no gaps in payload
    assert conn.execute("SELECT COUNT(DISTINCT ts) FROM readings").fetchone()[0] == 40


def test_ingest_does_not_store_second_alert_per_event(conn):
    now = "2026-01-01T00:00:00Z"
    with conn:
        cur = conn.execute(
            "INSERT INTO events(onset_ts, state, created_at, updated_at) VALUES(?, 'PENDING', ?, ?)",
            ("2024-01-01 00:05:00", now, now),
        )
        event_id = cur.lastrowid
        conn.execute(
            "INSERT INTO alerts(event_id, created_at, channel, ok, payload) VALUES(?, ?, 'telegram', 0, '{}')",
            (event_id, now),
        )
    with pytest.raises(sqlite3.IntegrityError):
        with conn:
            conn.execute(
                "INSERT INTO alerts(event_id, created_at, channel, ok, payload) VALUES(?, ?, 'telegram', 0, '{}')",
                (event_id, now),
            )
    assert table_counts(conn)["alerts"] == 1


def test_only_one_open_event_allowed(conn):
    now = "2026-01-01T00:00:00Z"
    with conn:
        conn.execute(
            "INSERT INTO events(onset_ts, state, created_at, updated_at) VALUES('2024-01-01 00:05:00', 'ACTIVE', ?, ?)",
            (now, now),
        )
    with pytest.raises(sqlite3.IntegrityError):
        with conn:
            conn.execute(
                "INSERT INTO events(onset_ts, state, created_at, updated_at) VALUES('2024-01-01 01:05:00', 'PENDING', ?, ?)",
                (now, now),
            )
    # resolving the first event frees the slot
    with conn:
        conn.execute("UPDATE events SET state = 'RESOLVED', resolved_ts = '2024-01-01 00:30:00' WHERE id = 1")
        conn.execute(
            "INSERT INTO events(onset_ts, state, created_at, updated_at) VALUES('2024-01-01 01:05:00', 'PENDING', ?, ?)",
            (now, now),
        )
    assert table_counts(conn)["events"] == 2


def test_meta_roundtrip(conn):
    assert get_meta(conn, "missing", default="x") == "x"
    with conn:
        set_meta(conn, "detector", {"alert_threshold": 5.5, "note": "naïve"})
    assert get_meta(conn, "detector") == {"alert_threshold": 5.5, "note": "naïve"}
    with conn:
        set_meta(conn, "detector", {"alert_threshold": 6.0})
    assert get_meta(conn, "detector") == {"alert_threshold": 6.0}


def test_upsert_scores_is_idempotent_and_updates_existing(conn):
    from energy_anomaly.store import upsert_scores

    idx = pd.date_range("2024-01-01 00:00", periods=3, freq="1min")
    frame = pd.DataFrame(
        {
            "actual_kw": [0.5, 0.6, np.nan],
            "expected_kw": [0.4, 0.4, 0.4],
            "spread_kw": [0.1, 0.1, 0.1],
            "score": [1.0, 2.0, np.nan],
        },
        index=idx,
    )
    assert upsert_scores(conn, frame, "seasonal-profile-v1") == 2
    assert table_counts(conn)["scores"] == 2
    frame2 = frame.copy()
    frame2.loc[idx[1], "score"] = 3.5
    assert upsert_scores(conn, frame2, "gbm-v1") == 2
    assert table_counts(conn)["scores"] == 2
    row = conn.execute("SELECT * FROM scores WHERE ts = '2024-01-01 00:01:00'").fetchone()
    assert row["score"] == pytest.approx(3.5)
    assert row["model_version"] == "gbm-v1"


def test_dq_summary_upsert(conn, tmp_path):
    dq = {
        "home": 1,
        "rows_1min": 920091,
        "valid_minutes": 804702,
        "missing_minutes": 115389,
        "coverage_pct": 87.46,
        "interpolated_minutes": 929,
        "longest_gap_minutes": 59906,
    }
    dq_path = tmp_path / "house1_dq.json"
    dq_path.write_text(json.dumps(dq), encoding="utf-8")
    ingest_dq_json(conn, dq_path)
    ingest_dq_json(conn, dq_path)  # upsert, not duplicate
    row = conn.execute("SELECT * FROM dq_summary WHERE home = 1").fetchone()
    assert row["coverage_pct"] == pytest.approx(87.46)
    assert json.loads(row["payload"])["home"] == 1
    assert table_counts(conn)["dq_summary"] == 1


def test_ts_to_str_normalises_timezones():
    assert ts_to_str("2024-01-01 00:05:00") == "2024-01-01 00:05:00"
    assert ts_to_str("2024-01-01T01:05:00+01:00") == "2024-01-01 00:05:00"
    assert ts_to_str(pd.Timestamp("2024-01-01 00:05:00", tz="UTC")) == "2024-01-01 00:05:00"


def test_real_house1_parquet_ingests_all_valid_rows(db_path):
    """Integration check against the tracked primary-home dataset (M3 signal)."""
    parquet = REPO_ROOT / "data" / "refit_1min" / "house1_1min.parquet"
    if not parquet.exists():
        pytest.skip("tracked REFIT parquet not present")
    init_db(db_path)
    conn = connect(db_path)
    try:
        first = ingest_parquet(conn, parquet)
        assert first["valid_rows"] == 804_702
        assert first["inserted"] == 804_702
        second = ingest_parquet(conn, parquet)
        assert second["inserted"] == 0
        assert table_counts(conn)["readings"] == 804_702
    finally:
        conn.close()
