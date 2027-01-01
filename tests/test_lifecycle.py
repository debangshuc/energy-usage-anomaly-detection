"""Tests for the event lifecycle state machine and alert payload (M6 gates)."""

from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.alerts import (
    build_event_payload,
    duration_minutes,
    format_event_message,
    multiplier_of,
)
from energy_anomaly.config import load_config
from energy_anomaly.detector import EventEngine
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

BASE = pd.Timestamp("2024-01-01 03:00:00")  # a Monday


def minute(n: int) -> pd.Timestamp:
    return BASE + pd.Timedelta(minutes=n)


@pytest.fixture()
def env(tmp_path: Path):
    db = tmp_path / "lifecycle.db"
    init_db(db)
    conn = connect(db)

    def _engine(**kwargs):
        params = dict(
            alert_threshold=10.0,
            recovery_threshold=5.0,
            persistence=2,
            dashboard_url="http://localhost:8501",
            chart_dir=tmp_path / "charts",
            chart_lookback_minutes=30,
            make_chart=True,
        )
        params.update(kwargs)
        return EventEngine(conn, **params)

    def _feed(engine, ts, score, actual=None, expected=0.3, spread=0.1):
        ts = pd.Timestamp(ts)
        if score is not None and np.isfinite(score):
            if actual is None:
                actual = expected + score * spread
            insert_readings(conn, [(ts_to_str(ts), float(actual), 0)])
            conn.commit()
            frame = pd.DataFrame(
                {"actual_kw": [actual], "expected_kw": [expected], "spread_kw": [spread], "score": [score]},
                index=pd.DatetimeIndex([ts]),
            )
            upsert_scores(conn, frame, "test-model")
        else:
            actual = float("nan")
        return engine.process(ts, actual, expected, spread, score)

    yield conn, _engine, _feed, tmp_path
    conn.close()


def _alerts(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM alerts ORDER BY id").fetchall()]


def _events(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM events ORDER BY id").fetchall()]


def test_single_anomalous_reading_is_suppressed(env):
    conn, _engine, feed, _ = env
    engine = _engine()

    r0 = feed(engine, minute(0), 20.0)
    assert r0["action"] == "pending" and r0["state"] == "PENDING"
    ev = engine.open_event()
    assert ev["state"] == "PENDING" and ev["hits"] == 1
    assert table_counts(conn)["alerts"] == 0
    assert table_counts(conn)["events"] == 1

    r1 = feed(engine, minute(1), 1.0)  # back to normal -> cancel PENDING silently
    assert r1["action"] == "cancelled_pending" and r1["state"] is None
    assert engine.open_event() is None
    assert table_counts(conn)["events"] == 0  # PENDING row removed
    assert table_counts(conn)["alerts"] == 0

    # a reading between recovery and alert thresholds also cancels a PENDING event
    r2 = feed(engine, minute(2), 20.0)
    assert r2["action"] == "pending"
    r3 = feed(engine, minute(3), 7.0)  # 5 <= 7 < 10
    assert r3["action"] == "cancelled_pending"
    assert table_counts(conn)["alerts"] == 0


def test_two_consecutive_readings_activate_and_create_one_alert(env):
    conn, _engine, feed, tmp_path = env
    engine = _engine()

    r0 = feed(engine, minute(0), 20.0)
    assert r0["action"] == "pending"
    r1 = feed(engine, minute(1), 20.0)
    assert r1["action"] == "activated" and r1["state"] == "ACTIVE"
    assert r1["alert_id"] is not None

    ev = engine.open_event()
    assert ev["state"] == "ACTIVE" and ev["id"] == r1["event_id"] and ev["hits"] == 2
    assert ts_to_str(ev["onset_ts"]) == ts_to_str(minute(0))

    alerts = _alerts(conn)
    assert len(alerts) == 1
    a = alerts[0]
    assert a["event_id"] == ev["id"] and a["ok"] == 0 and a["channel"] == "telegram"
    assert a["error"] is None

    payload = json.loads(a["payload"])
    assert payload["event_id"] == ev["id"]
    assert payload["onset_ts"] == ts_to_str(minute(0))
    assert payload["ts"] == ts_to_str(minute(1))
    assert payload["time_label"] == "Mon 03:01 UTC"
    assert payload["actual_kw"] == pytest.approx(2.3, abs=0.01)  # 0.3 + 20*0.1
    assert payload["expected_kw"] == pytest.approx(0.3)
    assert payload["spread_kw"] == pytest.approx(0.1)
    assert payload["score"] == pytest.approx(20.0)
    assert payload["multiplier"] == pytest.approx(2.3 / 0.3, abs=0.01)
    assert payload["duration_min"] == 2
    assert payload["advice"].startswith("Check whether high-power equipment")
    assert payload["dashboard_url"] == "http://localhost:8501"

    chart = Path(payload["chart_path"])
    assert chart.exists() and chart.stat().st_size > 2000
    assert chart.name == f"event_{ev['id']}.png"
    assert chart.parent == tmp_path / "charts"

    text = payload["text"]
    assert "Unusual electricity surge detected" in text
    assert "Time: Mon 03:01 UTC" in text
    assert "2.30 kW vs 0.30 kW expected" in text
    assert "× the usual for this hour" in text
    assert "Ongoing: 2 min" in text
    assert "Check whether high-power equipment" in text
    assert f"Event #{ev['id']} | Dashboard: http://localhost:8501" in text


def test_continued_anomaly_no_resend_hysteresis_and_rearm(env):
    conn, _engine, feed, _ = env
    engine = _engine()

    assert feed(engine, minute(0), 20.0)["action"] == "pending"
    assert feed(engine, minute(1), 25.0)["action"] == "activated"
    assert len(_alerts(conn)) == 1
    ev1 = engine.open_event()["id"]

    # continued anomaly: no new alert, peak updated
    r = feed(engine, minute(2), 30.0)
    assert r["action"] == "active" and r["alert_id"] is None
    assert len(_alerts(conn)) == 1
    ev = engine.open_event()
    assert ev["peak_ts"] == ts_to_str(minute(2))
    assert ev["score"] == pytest.approx(30.0)
    assert ev["peak_kw"] == pytest.approx(0.3 + 30.0 * 0.1, abs=1e-6)

    # hysteresis: score 7 is below alert threshold (10) but above recovery threshold (5)
    # -> still ACTIVE, no new alert, not resolved
    r = feed(engine, minute(3), 7.0)
    assert r["action"] == "active" and r["state"] == "ACTIVE"
    assert engine.open_event()["id"] == ev1
    assert len(_alerts(conn)) == 1

    # score below recovery threshold resolves the event and re-arms
    r = feed(engine, minute(4), 4.9)
    assert r["action"] == "resolved" and r["state"] is None
    assert engine.open_event() is None
    resolved = [e for e in _events(conn) if e["id"] == ev1][0]
    assert resolved["state"] == "RESOLVED"
    assert resolved["resolved_ts"] == ts_to_str(minute(4))

    # a later surge (after the default 10-min cooldown from resolved_ts=minute 4) creates a
    # new event + a second alert
    assert feed(engine, minute(20), 20.0)["action"] == "pending"
    r = feed(engine, minute(21), 20.0)
    assert r["action"] == "activated" and r["event_id"] != ev1
    assert len(_alerts(conn)) == 2
    assert len(_events(conn)) == 2


def test_missing_reading_cancels_pending_but_keeps_active_open(env):
    conn, _engine, feed, _ = env
    engine = _engine()

    # missing reading breaks a PENDING run
    assert feed(engine, minute(0), 20.0)["action"] == "pending"
    r = feed(engine, minute(1), float("nan"))
    assert r["action"] == "cancelled_pending"
    assert table_counts(conn)["events"] == 0 and table_counts(conn)["alerts"] == 0

    # missing reading while ACTIVE does not resolve or duplicate
    assert feed(engine, minute(2), 20.0)["action"] == "pending"
    assert feed(engine, minute(3), 25.0)["action"] == "activated"
    r = feed(engine, minute(4), float("nan"))
    assert r["action"] == "active" and r["state"] == "ACTIVE"
    assert len(_alerts(conn)) == 1
    assert engine.open_event()["resolved_ts"] is None

    # the first valid low reading after the gap resolves the event
    r = feed(engine, minute(5), 1.0)
    assert r["action"] == "resolved"


def test_restart_persistence_and_resume(env, tmp_path):
    conn, _engine, feed, _ = env

    engine1 = _engine()
    assert feed(engine1, minute(0), 20.0)["action"] == "pending"
    conn.close()

    # "restart": new connection + new engine on the same DB
    db = tmp_path / "lifecycle.db"
    conn2 = connect(db)
    try:
        engine2 = EventEngine(
            conn2, 10.0, 5.0, persistence=2, dashboard_url="http://localhost:8501",
            chart_dir=tmp_path / "charts", make_chart=True,
        )
        # PENDING survived the restart; the 2nd high reading confirms it
        assert engine2.open_event()["state"] == "PENDING"
        r = engine2.process(minute(1), 0.3 + 25.0 * 0.1, 0.3, 0.1, 25.0)
        assert r["action"] == "activated"
        assert table_counts(conn2)["alerts"] == 1
        assert engine2.open_event()["state"] == "ACTIVE"
    finally:
        conn2.close()

    # second restart: ACTIVE survives, re-processing the same minute is skipped,
    # further high readings do not duplicate the alert, recovery resolves
    conn3 = connect(db)
    try:
        engine3 = EventEngine(conn3, 10.0, 5.0, persistence=2, chart_dir=tmp_path / "charts", make_chart=False)
        assert engine3.open_event()["state"] == "ACTIVE"
        dup = engine3.process(minute(1), 0.3 + 25.0 * 0.1, 0.3, 0.1, 25.0)
        assert dup["action"] == "skipped"
        assert table_counts(conn3)["alerts"] == 1
        r = engine3.process(minute(2), 0.3 + 30.0 * 0.1, 0.3, 0.1, 30.0)
        assert r["action"] == "active"
        assert table_counts(conn3)["alerts"] == 1
        r = engine3.process(minute(3), 0.3 + 1.0 * 0.1, 0.3, 0.1, 1.0)
        assert r["action"] == "resolved"
        assert table_counts(conn3)["events"] == 1 and table_counts(conn3)["alerts"] == 1
    finally:
        conn3.close()


def test_reprocessing_same_timestamp_is_skipped(env):
    conn, _engine, feed, _ = env
    engine = _engine()
    assert feed(engine, minute(0), 20.0)["action"] == "pending"
    again = feed(engine, minute(0), 20.0)
    assert again["action"] == "skipped"
    ev = engine.open_event()
    assert ev["hits"] == 1 and table_counts(conn)["events"] == 1

    assert feed(engine, minute(1), 20.0)["action"] == "activated"
    assert feed(engine, minute(1), 20.0)["action"] == "skipped"
    assert table_counts(conn)["alerts"] == 1

    # older timestamps are also ignored (never rewinds state)
    assert feed(engine, minute(0), 20.0)["action"] == "skipped"
    assert table_counts(conn)["alerts"] == 1


def test_persistence_three_needs_three_hits(env):
    conn, _engine, feed, _ = env
    engine = _engine(persistence=3)
    assert feed(engine, minute(0), 20.0)["action"] == "pending"
    assert engine.open_event()["hits"] == 1
    r = feed(engine, minute(1), 25.0)
    assert r["action"] == "pending_hit" and engine.open_event()["hits"] == 2
    assert table_counts(conn)["alerts"] == 0
    r = feed(engine, minute(2), 30.0)
    assert r["action"] == "activated"
    assert table_counts(conn)["alerts"] == 1
    payload = json.loads(_alerts(conn)[0]["payload"])
    assert payload["duration_min"] == 3
    assert payload["onset_ts"] == ts_to_str(minute(0))


def test_invalid_thresholds_rejected(tmp_path):
    db = tmp_path / "x.db"
    init_db(db)
    conn = connect(db)
    try:
        with pytest.raises(ValueError):
            EventEngine(conn, 5.0, 5.0)
        with pytest.raises(ValueError):
            EventEngine(conn, 5.0, 6.0)
        with pytest.raises(ValueError):
            EventEngine(conn, 0.0, 0.1)
        with pytest.raises(ValueError):
            EventEngine(conn, 10.0, 5.0, persistence=0)
    finally:
        conn.close()


def test_from_config_reads_thresholds_from_meta(tmp_path):
    db = tmp_path / "cfg.db"
    init_db(db)
    conn = connect(db)
    try:
        cfg = load_config()
        with pytest.raises(RuntimeError):
            EventEngine.from_config(conn, cfg)  # no thresholds in meta / config yet
        with conn:
            set_meta(conn, "detector.alert_threshold", 12.5)
            set_meta(conn, "detector.recovery_threshold", 6.25)
        engine = EventEngine.from_config(conn, cfg)
        assert engine.alert_threshold == 12.5
        assert engine.recovery_threshold == 6.25
        assert engine.persistence == int(cfg["detector"]["persistence_readings"])
        assert engine.cooldown_minutes == float(cfg["detector"]["cooldown_minutes"]) == 10.0
        assert engine.notify_resolution is False
        assert engine.dashboard_url == cfg["alerting"]["dashboard_url"]
        assert engine.channel == cfg["alerting"]["channel"]
        # processing uses thresholds read from meta: 12 (>= 12.5? no) stays idle
        r = engine.process(minute(0), 1.5, 0.3, 0.1, 12.4)
        assert r["action"] == "none"

        # M18 config keys flow through from_config
        cfg2 = copy.deepcopy(cfg)
        cfg2["detector"]["cooldown_minutes"] = 0
        cfg2["alerting"]["notify_resolution"] = True
        cfg2["alerting"]["dashboard_url"] = "http://localhost:8502"
        engine2 = EventEngine.from_config(conn, cfg2)
        assert engine2.cooldown_minutes == 0.0
        assert engine2.notify_resolution is True
        assert engine2.dashboard_url == "http://localhost:8502"
    finally:
        conn.close()


def test_cooldown_suppresses_new_events_then_rearms_after_window(tmp_path):
    db = tmp_path / "cooldown.db"
    init_db(db)
    conn = connect(db)
    try:
        engine = EventEngine(conn, 10.0, 5.0, cooldown_minutes=10.0, make_chart=False,
                             chart_dir=tmp_path / "charts")

        def fire(n, score):
            return engine.process(minute(n), 0.3 + score * 0.1, 0.3, 0.1, score)

        assert fire(0, 20.0)["action"] == "pending"
        assert fire(1, 25.0)["action"] == "activated"
        r = fire(2, 1.0)
        assert r["action"] == "resolved" and r["alert_id"] is None
        assert table_counts(conn)["events"] == 1 and table_counts(conn)["alerts"] == 1

        # within 10 min of resolved_ts (minute 2): suppressed, no PENDING row/alert created
        for n in (3, 11):  # minute 11 is 9 minutes after resolved_ts
            r = fire(n, 20.0)
            assert r["action"] == "cooldown_suppressed"
            assert r["state"] is None and r["event_id"] is None and r["alert_id"] is None
            assert table_counts(conn)["events"] == 1 and table_counts(conn)["alerts"] == 1

        # minute 12 = resolved_ts + 10 min: cooldown elapsed -> new event allowed
        assert fire(12, 20.0)["action"] == "pending"
        r = fire(13, 25.0)
        assert r["action"] == "activated" and r["event_id"] == 2
        assert table_counts(conn)["events"] == 2 and table_counts(conn)["alerts"] == 2
    finally:
        conn.close()


def test_cooldown_persists_across_restart_and_zero_disables(tmp_path):
    db = tmp_path / "restart.db"
    init_db(db)
    conn = connect(db)
    e1 = EventEngine(conn, 10.0, 5.0, cooldown_minutes=10.0, make_chart=False, chart_dir=tmp_path / "c")
    assert e1.process(minute(0), 2.3, 0.3, 0.1, 20.0)["action"] == "pending"
    assert e1.process(minute(1), 2.8, 0.3, 0.1, 25.0)["action"] == "activated"
    assert e1.process(minute(2), 0.4, 0.3, 0.1, 1.0)["action"] == "resolved"
    conn.close()

    conn2 = connect(db)
    try:
        e2 = EventEngine(conn2, 10.0, 5.0, cooldown_minutes=10.0, make_chart=False, chart_dir=tmp_path / "c")
        # 3 min after resolved -> cooldown state came from the events table (survives restart)
        r = e2.process(minute(5), 2.3, 0.3, 0.1, 20.0)
        assert r["action"] == "cooldown_suppressed" and table_counts(conn2)["events"] == 1
        assert e2.process(minute(12), 2.3, 0.3, 0.1, 20.0)["action"] == "pending"
        r = e2.process(minute(13), 2.8, 0.3, 0.1, 25.0)
        assert r["action"] == "activated" and r["event_id"] == 2
        assert table_counts(conn2)["events"] == 2 and table_counts(conn2)["alerts"] == 2
    finally:
        conn2.close()

    # cooldown 0 disables suppression entirely; negative values rejected
    db0 = tmp_path / "zero.db"
    init_db(db0)
    c0 = connect(db0)
    try:
        z = EventEngine(c0, 10.0, 5.0, cooldown_minutes=0, make_chart=False, chart_dir=tmp_path / "c")
        assert z.process(minute(0), 2.3, 0.3, 0.1, 20.0)["action"] == "pending"
        assert z.process(minute(1), 2.8, 0.3, 0.1, 25.0)["action"] == "activated"
        assert z.process(minute(2), 0.4, 0.3, 0.1, 1.0)["action"] == "resolved"
        assert z.process(minute(3), 2.3, 0.3, 0.1, 20.0)["action"] == "pending"
        with pytest.raises(ValueError):
            EventEngine(c0, 10.0, 5.0, cooldown_minutes=-1)
    finally:
        c0.close()


def test_resolution_notice_creates_one_second_alert_row(env):
    conn, _engine, feed, _ = env
    engine = _engine(notify_resolution=True, make_chart=False)

    assert feed(engine, minute(0), 20.0)["action"] == "pending"
    r1 = feed(engine, minute(1), 25.0)
    assert r1["action"] == "activated" and r1["alert_id"] is not None
    activation_id = r1["alert_id"]

    r2 = feed(engine, minute(2), 1.0)
    assert r2["action"] == "resolved"
    assert r2["alert_id"] is not None and r2["alert_id"] != activation_id

    alerts = _alerts(conn)
    assert len(alerts) == 2
    assert [a["kind"] for a in alerts] == ["activation", "resolution"]
    res_row = [a for a in alerts if a["kind"] == "resolution"][0]
    assert res_row["ok"] == 0 and res_row["error"] is None and res_row["event_id"] == 1

    payload = json.loads(res_row["payload"])
    assert payload["kind"] == "resolution" and payload["event_id"] == 1
    assert payload["onset_ts"] == ts_to_str(minute(0))
    assert payload["resolved_ts"] == ts_to_str(minute(2))
    assert payload["duration_min"] == 3
    assert payload["peak_kw"] == pytest.approx(2.8, abs=0.01)  # 0.3 + 25 * 0.1
    assert payload["expected_kw"] == pytest.approx(0.3)
    assert payload["multiplier"] == pytest.approx(2.8 / 0.3, abs=0.01)
    assert payload["chart_path"] is None
    text = payload["text"]
    assert text.startswith("Surge ended")
    assert "Time: Mon 03:00 UTC → Mon 03:02 UTC" in text
    assert "Duration: 3 min" in text
    assert "Peak: 2.80 kW vs 0.30 kW expected (9.3× the usual for this hour)" in text
    assert "Event #1 | Dashboard: http://localhost:8501" in text

    # one resolution notice per event (schema UNIQUE(event_id, kind))
    with pytest.raises(sqlite3.IntegrityError):
        with conn:
            conn.execute(
                "INSERT INTO alerts(event_id, kind, created_at, channel, ok, payload) "
                "VALUES(1, 'resolution', 'x', 'telegram', 0, '{}')"
            )


def test_default_no_resolution_notice(tmp_path):
    db = tmp_path / "no_notice.db"
    init_db(db)
    conn = connect(db)
    try:
        engine = EventEngine(conn, 10.0, 5.0, notify_resolution=False, make_chart=False,
                             chart_dir=tmp_path / "c")
        engine.process(minute(0), 2.3, 0.3, 0.1, 20.0)
        r1 = engine.process(minute(1), 2.8, 0.3, 0.1, 25.0)
        assert r1["action"] == "activated" and r1["alert_id"] is not None
        r2 = engine.process(minute(2), 0.4, 0.3, 0.1, 1.0)
        assert r2["action"] == "resolved" and r2["alert_id"] is None
        assert table_counts(conn)["alerts"] == 1
    finally:
        conn.close()


def test_dashboard_url_from_config_flows_into_activation_and_resolution_messages(tmp_path):
    db = tmp_path / "urls.db"
    init_db(db)
    conn = connect(db)
    try:
        with conn:
            set_meta(conn, "detector.alert_threshold", 10.0)
            set_meta(conn, "detector.recovery_threshold", 5.0)
        cfg = copy.deepcopy(load_config())
        cfg["alerting"]["dashboard_url"] = "http://localhost:8502"
        cfg["alerting"]["notify_resolution"] = True
        cfg["detector"]["cooldown_minutes"] = 0
        engine = EventEngine.from_config(conn, cfg)
        engine.make_chart = False  # keep the test free of chart files / DB readings
        assert engine.dashboard_url == "http://localhost:8502"
        assert engine.process(minute(0), 2.3, 0.3, 0.1, 20.0)["action"] == "pending"
        assert engine.process(minute(1), 2.8, 0.3, 0.1, 25.0)["action"] == "activated"
        assert engine.process(minute(2), 0.4, 0.3, 0.1, 1.0)["action"] == "resolved"
        alerts = _alerts(conn)
        texts = {a["kind"]: json.loads(a["payload"])["text"] for a in alerts}
        assert "Event #1 | Dashboard: http://localhost:8502" in texts["activation"]
        assert "Event #1 | Dashboard: http://localhost:8502" in texts["resolution"]
        assert "Event #1 | Dashboard: http://localhost:8501" not in texts["resolution"]
    finally:
        conn.close()


# ------------------------------------------------------------- payload helpers


def test_payload_helpers_handle_zero_expected_and_duration():
    assert multiplier_of(1.2, 0.3) == pytest.approx(4.0)
    assert multiplier_of(1.2, 0.0) is None
    assert multiplier_of(1.2, None) is None
    assert duration_minutes(minute(0), minute(0)) == 1
    assert duration_minutes(minute(0), minute(4)) == 5

    payload = build_event_payload(
        event_id=7,
        onset_ts=minute(0),
        ts=minute(2),
        actual_kw=2.5,
        expected_kw=0.0,
        spread_kw=0.05,
        score=50.0,
        advice_line="Custom advice",
        dashboard_url="http://dash",
        chart_path=None,
    )
    assert payload["multiplier"] is None
    assert payload["duration_min"] == 3
    msg = format_event_message(payload)
    assert "expected usage was near zero" in msg
    assert "Custom advice" in msg
    assert "Event #7 | Dashboard: http://dash" in msg
