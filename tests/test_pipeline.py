"""Tests for the minute pipeline, clocks, replay exactness and crash resume (M8 gates)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly import alerts as alerts_mod
from energy_anomaly.alerts import build_event_payload
from energy_anomaly.config import TelegramCredentials, load_config
from energy_anomaly.detector import EventEngine, compute_scores
from energy_anomaly.features import SeasonalProfile, fit_slice
from energy_anomaly.pipeline import (
    CURSOR_KEY,
    HISTORY_START_KEY,
    FixedClock,
    LiveClock,
    Pipeline,
    ReplayClock,
    run_once,
)
from energy_anomaly.store import (
    connect,
    get_meta,
    init_db,
    insert_readings,
    set_meta,
    table_counts,
    ts_to_str,
    upsert_scores,
)

BASE = pd.Timestamp("2024-01-01 00:00:00")
CREDS = TelegramCredentials(bot_token="123:TEST_TOKEN", chat_id="42")


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self._body = body or {}

    def json(self):
        return self._body


class FakeSession:
    """Auto-succeeds with unique message ids unless explicit responses are queued."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self.responses.pop(0) if self.responses else FakeResponse(
            200, {"ok": True, "result": {"message_id": 900 + len(self.calls)}}
        )
        if isinstance(item, Exception):
            raise item
        return item


class StubModel:
    model_version = "stub-v1"

    def __init__(self, expected=0.3, spread=0.1):
        self.expected = expected
        self.spread = spread

    def predict(self, index):
        return pd.DataFrame(
            {"expected_kw": self.expected, "spread_kw": self.spread}, index=pd.DatetimeIndex(index)
        )


def minute(n: int) -> pd.Timestamp:
    return BASE + pd.Timedelta(minutes=n)


def idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range(BASE, periods=n, freq="1min")


def _cfg(dry_run=True, cold_start_days=0):
    cfg = copy.deepcopy(load_config())
    cfg["min_history"]["cold_start_days"] = cold_start_days
    cfg["alerting"]["dry_run"] = dry_run
    return cfg


def _engine(conn, tmp_path, persistence=2, make_chart=True, **kwargs):
    return EventEngine(
        conn,
        10.0,
        5.0,
        persistence=persistence,
        dashboard_url="http://localhost:8501",
        chart_dir=tmp_path / "charts",
        chart_lookback_minutes=30,
        make_chart=make_chart,
        **kwargs,
    )


def _insert(conn, times, powers):
    with conn:
        insert_readings(conn, [(ts_to_str(t), float(p), 0) for t, p in zip(times, powers)])


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "pipeline.db"
    init_db(path)
    conn = connect(path)
    yield conn, path
    conn.close()


# ----------------------------------------------------------------- clocks


def test_clocks():
    clock = ReplayClock(BASE, BASE + pd.Timedelta(minutes=2))
    assert clock.now() == BASE and not clock.at_end()
    clock.advance()
    assert clock.now() == minute(1) and not clock.at_end()
    clock.advance()
    assert clock.now() == minute(2) and not clock.at_end()
    clock.advance()
    assert clock.at_end()

    live = LiveClock().now()
    assert live.tzinfo is None and live.second == 0
    fixed = FixedClock("2024-01-01 00:05:00")
    assert fixed.now() == minute(5)


# ------------------------------------------------------- minute processing


def test_run_once_scores_each_minute_and_is_idempotent(db, tmp_path, caplog):
    conn, _ = db
    n = 20
    times = idx(n)
    powers = np.full(n, 0.3)
    powers[8] = powers[9] = 1.3  # score 10.0 -> alert threshold
    powers[10] = 0.3  # score 0 < recovery -> resolve
    _insert(conn, times, powers)

    clock = ReplayClock(times[0], times[-1])
    pipe = Pipeline(
        conn, _cfg(), clock=clock, model=StubModel(), engine=_engine(conn, tmp_path),
        dry_run=True, sleep=lambda s: None,
    )

    actions = []
    for i in range(n):
        stats = pipe.run_once()
        assert stats["candidates"] == 1 and stats["processed"] == 1 and stats["scored"] == 1
        actions.append(stats["action_counts"])
        if i == 8:
            assert stats["alerts_created"] == 0  # PENDING only
        if i == 9:
            assert stats["alerts_created"] == 1
            assert stats["deliveries"][0]["status"] == "dry_run"
        else:
            assert stats["alerts_created"] == 0
        clock.advance()

    assert len(actions) == n
    assert table_counts(conn)["scores"] == n
    assert table_counts(conn)["events"] == 1 and table_counts(conn)["alerts"] == 1

    # scores are exactly the offline formula on each minute
    offline = compute_scores(pd.Series(powers, index=times), 0.3, 0.1)
    rows = conn.execute("SELECT ts, actual_kw, expected_kw, spread_kw, score, model_version FROM scores ORDER BY ts").fetchall()
    assert [r["ts"] for r in rows] == [ts_to_str(t) for t in times]
    assert np.array_equal(np.array([r["score"] for r in rows]), offline.to_numpy())
    assert np.array_equal(np.array([r["actual_kw"] for r in rows]), powers)
    assert {r["model_version"] for r in rows} == {"stub-v1"}

    ev = dict(conn.execute("SELECT * FROM events").fetchone())
    assert ev["state"] == "RESOLVED" and ev["hits"] == 2
    assert ev["onset_ts"] == ts_to_str(minute(8))
    assert ev["resolved_ts"] == ts_to_str(minute(10))

    alert = dict(conn.execute("SELECT * FROM alerts").fetchone())
    payload = json.loads(alert["payload"])
    assert alert["ok"] == 0 and alert["error"] == "dry_run (not sent)"
    assert payload["duration_min"] == 2
    assert payload["actual_kw"] == pytest.approx(1.3) and payload["expected_kw"] == pytest.approx(0.3)
    assert "1.30 kW vs 0.30 kW expected" in payload["text"]
    assert Path(payload["chart_path"]).exists()
    assert get_meta(conn, CURSOR_KEY) == ts_to_str(minute(19))

    # calling run_once again with no new minutes is a pure no-op (idempotent per timestamp)
    again = pipe.run_once()
    assert again["candidates"] == 0 and again["processed"] == 0
    assert again["pending_delivered"] == [] and again["deliveries"] == []
    assert table_counts(conn)["scores"] == n
    assert table_counts(conn)["events"] == 1 and table_counts(conn)["alerts"] == 1
    assert get_meta(conn, CURSOR_KEY) == ts_to_str(minute(19))


def test_module_level_run_once_wrapper_uses_explicit_now(db, tmp_path):
    conn, _ = db
    times = idx(5)
    _insert(conn, times, [0.3] * 5)
    stats = run_once(
        conn, _cfg(cold_start_days=0), clock=FixedClock(minute(2)), model=StubModel(),
        engine=_engine(conn, tmp_path), dry_run=True,
    )
    assert stats["processed"] == 3  # minutes 0,1,2 only
    assert stats["cursor_after"] == ts_to_str(minute(2))
    assert table_counts(conn)["scores"] == 3


# --------------------------------------------- offline exactness in replay


def test_replay_reproduces_offline_profile_scores_exactly(db, tmp_path):
    conn, _ = db
    rng = np.random.default_rng(3)
    full_idx = pd.date_range("2024-01-01 00:00", periods=10 * 1440, freq="1min")
    minutes = full_idx.hour * 60 + full_idx.minute
    base = 0.35 + 0.25 * ((minutes >= 6 * 60) & (minutes < 9 * 60)) + 0.9 * ((minutes >= 18 * 60) & (minutes < 22 * 60))
    baseline = pd.Series(np.clip(base + rng.normal(0, 0.04, len(full_idx)), 0.01, None), index=full_idx)
    profile = SeasonalProfile.fit(baseline, min_slot_samples=30)
    artifact = profile.save(tmp_path / "profile.json")
    loaded = SeasonalProfile.load(artifact)
    assert loaded.model_version == "seasonal-profile-v1"

    # replay window = last 30 minutes of the baseline, with a small bump at two minutes
    window = pd.Series(baseline.iloc[-30:].to_numpy(), index=baseline.index[-30:])
    window.iloc[10:12] += 1.2
    _insert(conn, window.index, window.to_numpy())

    cfg = _cfg(cold_start_days=7)
    with conn:
        set_meta(conn, HISTORY_START_KEY, ts_to_str(baseline.index[0]))

    # offline reference computed in one vectorised call
    pred = loaded.predict(window.index)
    offline = compute_scores(window, pred["expected_kw"], pred["spread_kw"])

    clock = ReplayClock(window.index[0], window.index[-1])
    pipe = Pipeline(conn, cfg, clock=clock, model=loaded, engine=_engine(conn, tmp_path, make_chart=False), dry_run=True)

    for _ in range(len(window)):
        stats = pipe.run_once()
        assert stats["candidates"] == 1 and stats["scored"] == 1
        clock.advance()

    rows = conn.execute(
        "SELECT ts, actual_kw, expected_kw, spread_kw, score, model_version FROM scores ORDER BY ts"
    ).fetchall()
    assert len(rows) == len(window)
    assert [r["ts"] for r in rows] == [ts_to_str(t) for t in window.index]
    # exact (bit-for-bit) equality with the offline computation
    assert np.array_equal(np.array([r["score"] for r in rows]), offline.to_numpy())
    assert np.array_equal(np.array([r["expected_kw"] for r in rows]), pred["expected_kw"].to_numpy())
    assert np.array_equal(np.array([r["spread_kw"] for r in rows]), pred["spread_kw"].to_numpy())
    assert {r["model_version"] for r in rows} == {"seasonal-profile-v1"}
    assert table_counts(conn)["events"] == 1 and table_counts(conn)["alerts"] == 1


# -------------------------------------- seeded surge -> real alert path


def test_seeded_surge_triggers_alert_through_live_delivery(db, tmp_path):
    conn, _ = db
    n = 12
    times = idx(n)
    powers = np.full(n, 0.3)
    powers[5:8] = 4.3  # +4 kW for 3 consecutive minutes -> score 40
    _insert(conn, times, powers)

    session = FakeSession()
    clock = ReplayClock(times[0], times[-1])
    cfg = _cfg(dry_run=False)
    pipe = Pipeline(
        conn, cfg, clock=clock, model=StubModel(), engine=_engine(conn, tmp_path),
        dry_run=False, credentials=CREDS, session=session, sleep=lambda s: None,
    )

    per_minute = []
    for _ in range(n):
        per_minute.append(pipe.run_once())
        clock.advance()

    assert per_minute[5]["action_counts"] == {"pending": 1}
    assert per_minute[6]["action_counts"] == {"activated": 1}
    assert per_minute[6]["alerts_created"] == 1
    delivery = per_minute[6]["deliveries"][0]
    assert delivery["status"] == "sent" and delivery["ok"] is True
    assert delivery["message_id"] == 901 and delivery["event_id"] == 1
    assert per_minute[7]["action_counts"] == {"active": 1}
    assert per_minute[8]["action_counts"] == {"resolved": 1}

    # exactly one Telegram call for the whole event, with chart photo + caption
    assert len(session.calls) == 1
    url, kwargs = session.calls[0]
    assert url.endswith("/sendPhoto")
    assert kwargs["data"]["chat_id"] == "42"
    caption = kwargs["data"]["caption"]
    assert "4.30 kW vs 0.30 kW expected" in caption
    assert "14.3× the usual for this hour" in caption
    assert "Ongoing: 2 min" in caption
    assert kwargs["files"]["photo"][0] == "event_1.png"

    alert = dict(conn.execute("SELECT * FROM alerts").fetchone())
    assert alert["ok"] == 1 and alert["error"] is None
    assert table_counts(conn)["events"] == 1 and table_counts(conn)["alerts"] == 1
    assert table_counts(conn)["scores"] == n


def test_pipeline_delivers_resolution_notice_when_enabled(db, tmp_path):
    conn, _ = db
    n = 12
    times = idx(n)
    powers = np.full(n, 0.3)
    powers[5:8] = 4.3
    _insert(conn, times, powers)
    session = FakeSession()
    clock = ReplayClock(times[0], times[-1])
    pipe = Pipeline(
        conn, _cfg(dry_run=False), clock=clock, model=StubModel(),
        engine=_engine(conn, tmp_path, make_chart=False, notify_resolution=True),
        dry_run=False, credentials=CREDS, session=session, sleep=lambda s: None,
    )
    per_minute = []
    for _ in range(n):
        per_minute.append(pipe.run_once())
        clock.advance()

    assert per_minute[5]["action_counts"] == {"pending": 1}
    assert per_minute[6]["action_counts"] == {"activated": 1} and per_minute[6]["alerts_created"] == 1
    assert per_minute[7]["action_counts"] == {"active": 1}
    assert per_minute[8]["action_counts"] == {"resolved": 1}
    assert per_minute[8]["alerts_created"] == 1  # the resolution notice
    assert per_minute[8]["deliveries"][0]["status"] == "sent"

    # two text-only Telegram calls: activation then resolution
    assert len(session.calls) == 2
    texts = [call[1]["data"]["text"] for call in session.calls]
    assert texts[0].startswith("Unusual electricity surge detected")
    assert texts[1].startswith("Surge ended")
    assert "Duration: 4 min" in texts[1]  # onset minute 5 -> resolved minute 8 inclusive

    rows = [dict(r) for r in conn.execute("SELECT kind, ok, error, payload FROM alerts ORDER BY id")]
    assert [(r["kind"], r["ok"], r["error"]) for r in rows] == [("activation", 1, None), ("resolution", 1, None)]
    assert json.loads(rows[1]["payload"])["kind"] == "resolution"
    assert table_counts(conn)["events"] == 1 and table_counts(conn)["alerts"] == 2
    # cooldown stays in effect after resolution: nothing unexpected happened at minutes 9..11
    assert per_minute[9]["alerts_created"] == 0 and per_minute[9]["action_counts"] == {"none": 1}


# -------------------------------------------------------------- cold start


def test_warmup_readings_are_not_scored_or_alerted(db, tmp_path):
    conn, _ = db
    t0 = BASE
    t_cut = t0 + pd.Timedelta(days=7)
    times = [t0, t_cut, t_cut + pd.Timedelta(minutes=1), t_cut + pd.Timedelta(minutes=2)]
    powers = [4.3, 4.3, 4.3, 0.3]
    _insert(conn, times, powers)
    cfg = _cfg(dry_run=True, cold_start_days=7)
    with conn:
        set_meta(conn, HISTORY_START_KEY, ts_to_str(t0))

    pipe = Pipeline(conn, cfg, clock=FixedClock(times[-1]), model=StubModel(),
                    engine=_engine(conn, tmp_path, make_chart=False), dry_run=True)
    stats = pipe.run_once()
    assert stats["candidates"] == 4 and stats["processed"] == 4
    assert stats["warmup_skipped"] == 1 and stats["scored"] == 3
    assert stats["alerts_created"] == 1  # confirmed on the second scorable reading
    assert stats["action_counts"] == {"pending": 1, "activated": 1, "resolved": 1}
    # warm-up reading has no score row; alerts only relate to the scorable readings
    assert conn.execute("SELECT COUNT(*) FROM scores WHERE ts = ?", (ts_to_str(t0),)).fetchone()[0] == 0
    assert table_counts(conn)["scores"] == 3
    assert get_meta(conn, CURSOR_KEY) == ts_to_str(times[-1])


def test_batch_limit_processes_in_safe_increments(db, tmp_path):
    conn, _ = db
    times = idx(5)
    _insert(conn, times, [0.3] * 5)
    cfg = _cfg(cold_start_days=0)
    cfg["pipeline"]["batch_limit"] = 2
    clock = FixedClock(times[-1])
    pipe = Pipeline(conn, cfg, clock=clock, model=StubModel(), engine=_engine(conn, tmp_path, make_chart=False), dry_run=True)

    first = pipe.run_once()
    assert first["processed"] == 2 and first["cursor_after"] == ts_to_str(times[1])
    second = pipe.run_once()
    assert second["processed"] == 2 and second["cursor_after"] == ts_to_str(times[3])
    third = pipe.run_once()
    assert third["processed"] == 1 and third["cursor_after"] == ts_to_str(times[4])
    fourth = pipe.run_once()
    assert fourth["processed"] == 0 and fourth["candidates"] == 0
    assert table_counts(conn)["scores"] == 5


# -------------------------------------------------- crash resume / delivery


def test_crash_after_alert_creation_resumes_without_duplicates_or_lost_alerts(db, tmp_path, monkeypatch):
    conn, path = db
    n = 12
    times = idx(n)
    powers = np.full(n, 0.3)
    powers[5:8] = 4.3
    _insert(conn, times, powers)
    cfg = _cfg(dry_run=False)

    real_deliver = alerts_mod.deliver_alert
    calls = {"n": 0}

    def crashing_deliver(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("simulated process death before delivery")

    # --- first process: dies right after EventEngine created the alert row ---
    monkeypatch.setattr(alerts_mod, "deliver_alert", crashing_deliver)
    clock1 = ReplayClock(times[0], times[-1])
    pipe1 = Pipeline(conn, cfg, clock=clock1, model=StubModel(), engine=_engine(conn, tmp_path),
                     dry_run=False, credentials=CREDS, session=FakeSession(), sleep=lambda s: None)
    crashed_at = None
    for i in range(n):
        try:
            pipe1.run_once()
        except RuntimeError as exc:
            assert "simulated process death" in str(exc)
            crashed_at = i
            break
        clock1.advance()
    assert crashed_at == 6 and calls["n"] == 1

    # state left behind by the crash
    assert get_meta(conn, CURSOR_KEY) == ts_to_str(times[5])  # not advanced past minute 6
    alert = dict(conn.execute("SELECT * FROM alerts").fetchone())
    assert alert["ok"] == 0 and alert["error"] is None and alert["event_id"] == 1
    assert table_counts(conn)["events"] == 1 and table_counts(conn)["scores"] == 7  # minutes 0..6 scored

    # --- restart: new pipeline, new clock, fresh fake Telegram session ---
    monkeypatch.setattr(alerts_mod, "deliver_alert", real_deliver)
    session = FakeSession()
    resume_from = pd.Timestamp(get_meta(conn, CURSOR_KEY)) + pd.Timedelta(minutes=1)
    assert resume_from == times[6]
    clock2 = ReplayClock(resume_from, times[-1])
    pipe2 = Pipeline(conn, cfg, clock=clock2, model=StubModel(), engine=_engine(conn, tmp_path),
                     dry_run=False, credentials=CREDS, session=session, sleep=lambda s: None)

    first = pipe2.run_once()
    # the never-attempted alert is delivered first (no lost alert)
    assert first["pending_delivered"][0]["status"] == "sent"
    assert first["pending_delivered"][0]["alert_id"] == 1
    # minute 6 is reprocessed safely: score upsert is idempotent, EventEngine says skipped
    assert first["processed"] == 1 and first["action_counts"] == {"skipped": 1}
    assert first["alerts_created"] == 0
    assert first["cursor_after"] == ts_to_str(times[6])

    for _ in range(n - 7):
        clock2.advance()
        stats = pipe2.run_once()
        if clock2.now() == times[7]:
            assert stats["action_counts"] == {"active": 1}
        if clock2.now() == times[8]:
            assert stats["action_counts"] == {"resolved": 1}

    # exactly one event, one alert, one Telegram send, all scores present once
    assert table_counts(conn)["events"] == 1
    assert table_counts(conn)["alerts"] == 1
    assert table_counts(conn)["scores"] == n
    alert = dict(conn.execute("SELECT * FROM alerts").fetchone())
    assert alert["ok"] == 1 and alert["error"] is None
    assert len(session.calls) == 1
    assert get_meta(conn, CURSOR_KEY) == ts_to_str(times[-1])


def test_pending_alert_without_new_readings_is_delivered_on_restart(db, tmp_path):
    conn, _ = db
    engine = _engine(conn, tmp_path, make_chart=False)
    # fabricate an ACTIVE event + never-attempted alert (as if the process died right after)
    payload = build_event_payload(
        event_id=1, onset_ts=minute(0), ts=minute(1), actual_kw=4.3, expected_kw=0.3,
        spread_kw=0.1, score=40.0, dashboard_url="http://localhost:8501", chart_path=None,
    )
    payload["text"] = alerts_mod.format_event_message(payload)
    with conn:
        conn.execute(
            "INSERT INTO events(onset_ts, state, hits, created_at, updated_at) VALUES(?, 'ACTIVE', 2, 'x', 'x')",
            (ts_to_str(minute(0)),),
        )
        conn.execute(
            "INSERT INTO alerts(event_id, created_at, channel, ok, payload) VALUES(1, 'x', 'telegram', 0, ?)",
            (json.dumps(payload),),
        )

    session = FakeSession()
    # dry-run first: handled, marked, never re-handled
    dry_pipe = Pipeline(conn, _cfg(dry_run=True), clock=FixedClock(minute(3)), model=StubModel(),
                        engine=engine, dry_run=True)
    s1 = dry_pipe.run_once()
    assert s1["pending_delivered"][0]["status"] == "dry_run"
    assert conn.execute("SELECT error FROM alerts WHERE id = 1").fetchone()["error"] == "dry_run (not sent)"
    s2 = dry_pipe.run_once()
    assert s2["pending_delivered"] == []

    # reset to "never attempted" and run live without any new readings
    with conn:
        conn.execute("UPDATE alerts SET ok = 0, error = NULL WHERE id = 1")
    live_pipe = Pipeline(conn, _cfg(dry_run=False), clock=FixedClock(minute(4)), model=StubModel(),
                         engine=engine, dry_run=False, credentials=CREDS, session=session)
    s3 = live_pipe.run_once()
    assert s3["pending_delivered"][0]["status"] == "sent" and s3["processed"] == 0
    assert len(session.calls) == 1
    assert conn.execute("SELECT ok, error FROM alerts WHERE id = 1").fetchone()["ok"] == 1
    s4 = live_pipe.run_once()
    assert s4["pending_delivered"] == [] and len(session.calls) == 1


# ------------------------------------------------------------ config glue


def test_pipeline_loads_model_and_thresholds_from_config(db, tmp_path):
    conn, _ = db
    # tiny profile artifact on disk + thresholds in meta -> no explicit model/engine passed
    full_idx = pd.date_range("2024-01-01 00:00", periods=3 * 1440, freq="1min")
    base = pd.Series(0.4, index=full_idx)
    profile = SeasonalProfile.fit(base, min_slot_samples=30)
    artifact = profile.save(tmp_path / "profile_artifact.json")

    cfg = _cfg(dry_run=True, cold_start_days=0)
    cfg["pipeline"]["model"] = "seasonal_profile"
    cfg["profile"]["artifact_path"] = str(artifact)
    with conn:
        set_meta(conn, "detector.alert_threshold", 10.0)
        set_meta(conn, "detector.recovery_threshold", 5.0)
        set_meta(conn, HISTORY_START_KEY, ts_to_str(full_idx[0]))

    _insert(conn, [BASE, minute(1)], [0.4, 0.4])
    pipe = Pipeline(conn, cfg, clock=FixedClock(minute(5)), dry_run=True)
    assert pipe.model.model_version == "seasonal-profile-v1"
    assert pipe.engine.alert_threshold == 10.0 and pipe.engine.recovery_threshold == 5.0
    stats = pipe.run_once()
    assert stats["processed"] == 2 and stats["scored"] == 2
    rows = conn.execute("SELECT model_version, score FROM scores").fetchall()
    assert {r["model_version"] for r in rows} == {"seasonal-profile-v1"}
    assert all(abs(r["score"]) < 1e-9 for r in rows)
