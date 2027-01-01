"""Tests for the read-only dashboard data layer, figure and style rules (M9 gates)."""

from __future__ import annotations

import json
import sqlite3
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly import dashboard
from energy_anomaly.alerts import DRY_RUN_ERROR, build_event_payload, format_event_message
from energy_anomaly.config import REPO_ROOT, load_config
from energy_anomaly.detector import EventEngine
from energy_anomaly.store import (
    connect,
    init_db,
    insert_readings,
    set_meta,
    ts_to_str,
    upsert_scores,
)


def _build_demo_db(path: Path, status: str = "ACTIVE", with_gap: bool = True) -> Path:
    init_db(path)
    conn = connect(path)
    idx = pd.date_range("2024-01-01 00:00", periods=120, freq="1min")
    rng = np.random.default_rng(1)
    powers = 0.4 + rng.normal(0, 0.15, len(idx))  # expected 1.0 in the stub below
    powers = np.clip(powers, 0.1, None)
    powers[60:63] = 5.4  # surge at minutes 60,61,62
    if with_gap:
        powers = powers.copy()
        readings = [(ts_to_str(t), float(p), 0) for t, p in zip(idx, powers) if not (90 <= idx.get_loc(t) < 96)]
    else:
        readings = [(ts_to_str(t), float(p), 0) for t, p in zip(idx, powers)]
    with conn:
        insert_readings(conn, readings)
        set_meta(conn, "primary_home", 1)
        set_meta(conn, "detector.alert_threshold", 10.0)
        set_meta(conn, "detector.recovery_threshold", 5.0)
        set_meta(conn, "pipeline.cursor_ts", ts_to_str(idx[-1]))

    engine = EventEngine(
        conn, 10.0, 5.0, persistence=2, dashboard_url="http://localhost:8501",
        chart_dir=path.parent / "charts", make_chart=False,
    )
    for t, p in zip(idx, powers):
        expected, spread = 0.4, 0.15
        score = (p - expected) / spread
        upsert_scores(
            conn,
            pd.DataFrame({"actual_kw": [p], "expected_kw": [expected], "spread_kw": [spread], "score": [score]},
                         index=pd.DatetimeIndex([t])),
            "stub-v1",
        )
        if t <= idx[62]:  # stop while ACTIVE, or continue to resolve below
            engine.process(t, p, expected, spread, score)
    if status == "RESOLVED":
        for t, p in zip(idx[63:], powers[63:]):
            score = (p - 0.4) / 0.15
            engine.process(t, p, 0.4, 0.15, score)

    # emulate how the pipeline records the alert: dry-run while ACTIVE, sent once RESOLVED
    with conn:
        if status == "RESOLVED":
            conn.execute("UPDATE alerts SET ok = 1, error = NULL")
        else:
            conn.execute("UPDATE alerts SET ok = 0, error = ?", (DRY_RUN_ERROR,))

    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO dq_summary(home, captured_at, rows_1min, valid_minutes, missing_minutes, "
            "coverage_pct, interpolated_minutes, longest_gap_minutes, payload) VALUES(1, '2026-01-01T00:00:00Z', 920091, 804702, 115389, 87.46, 929, 59906, ?)",
            (json.dumps({"home": 1, "start": "2013-10-09 13:06:00", "end": "2015-07-10 11:56:00"}),),
        )
    conn.close()
    return path


def _cfg(tmp_path):
    cfg = load_config()
    cfg = json.loads(json.dumps(cfg))  # deep copy
    cfg["dashboard"]["chart_hours"] = 4
    return cfg


# --------------------------------------------------------------- read-only


def test_dashboard_connection_is_read_only(tmp_path):
    db = _build_demo_db(tmp_path / "demo.db")
    conn = dashboard.open_readonly(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0] > 0
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO readings(ts, power_kw) VALUES('2030-01-01 00:00:00', 1.0)")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM alerts")
    finally:
        conn.close()
    with pytest.raises(FileNotFoundError):
        dashboard.open_readonly(tmp_path / "missing.db")


def test_dashboard_module_contains_no_sending_or_tuning_logic():
    src = Path(dashboard.__file__).read_text(encoding="utf-8")
    forbidden = ["send_telegram_alert", "deliver_alert", "sendPhoto", "sendMessage", "tune_threshold", "EventEngine("]
    for token in forbidden:
        assert token not in src, f"dashboard module must not reference {token!r}"


# ------------------------------------------------------------- data loading


def test_empty_and_missing_databases_are_handled(tmp_path):
    missing = dashboard.load_dashboard_data(tmp_path / "nope.db", _cfg(tmp_path))
    assert missing["has_data"] is False and "No database found" in missing["message"]

    empty_path = tmp_path / "empty.db"
    init_db(empty_path)
    empty = dashboard.load_dashboard_data(empty_path, _cfg(tmp_path))
    assert empty["has_data"] is False and "No data yet" in empty["message"]

    # a file that is not even a SQLite DB is reported cleanly, never crashes the dashboard
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database")
    data = dashboard.load_dashboard_data(bad, _cfg(tmp_path))
    assert data["has_data"] is False and "Unreadable database" in data["message"]


def test_active_event_state_chart_gaps_and_markers(tmp_path):
    db = _build_demo_db(tmp_path / "demo.db", status="ACTIVE", with_gap=True)
    data = dashboard.load_dashboard_data(db, _cfg(tmp_path))

    assert data["has_data"] is True
    assert data["status"] == "active"
    assert data["active_event"]["event_id"] == 1
    assert data["active_event"]["onset_label"] == "Mon 01:00"  # minute 60 of 2024-01-01
    assert data["thresholds"] == {"alert": 10.0, "recovery": 5.0}
    assert data["freshness"] == "2024-01-01 01:59:00"

    chart = data["chart"]
    assert len(chart["index"]) == 120  # strict 1-min grid over the window
    assert len(chart["gaps"]) == 1
    g0, g1 = chart["gaps"][0]
    assert g0 == pd.Timestamp("2024-01-01 01:30:00") and g1 == pd.Timestamp("2024-01-01 01:35:00")
    # expected/spread/score are aligned on the grid, actual has NaN inside the gap
    assert chart["expected"].notna().all()
    assert chart["actual"].isna().sum() == 6
    assert len(chart["events"]) == 1 and int(chart["events"][0]["id"]) == 1

    events = data["events_table"]
    assert list(events.columns) == [
        "Event", "Onset (UTC)", "Resolved (UTC)", "Duration (min)", "Peak kW",
        "Expected kW", "× usual", "Score", "State", "Alert",
    ]
    row = events.iloc[0]
    assert row["Event"] == 1 and row["State"] == "ACTIVE"
    assert row["Onset (UTC)"] == "2024-01-01 01:00" and row["Resolved (UTC)"] == "—"
    assert row["Peak kW"] == pytest.approx(5.4, abs=0.01)
    assert row["× usual"] == pytest.approx(5.4 / 0.4, abs=0.1)
    assert row["Alert"] == "Dry-run"

    dq = data["data_quality"]
    assert dq["coverage_pct"] == pytest.approx(87.46)
    assert dq["longest_gap_minutes"] == 59906
    assert dq["start"] == "2013-10-09 13:06:00"


def test_resolved_event_shows_ok_status_and_sent_alert(tmp_path):
    db = _build_demo_db(tmp_path / "demo.db", status="RESOLVED", with_gap=False)
    data = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    assert data["status"] == "ok"
    ev = data["events_table"].iloc[0]
    assert ev["State"] == "RESOLVED" and ev["Alert"] == "Sent"
    assert ev["Resolved (UTC)"] == "2024-01-01 01:03"
    assert data["chart"]["gaps"] == []


def test_refresh_reflects_new_rows_without_restart(tmp_path):
    db = _build_demo_db(tmp_path / "demo.db", status="ACTIVE", with_gap=False)
    first = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    assert first["freshness"] == "2024-01-01 01:59:00"

    # append a newer reading + score + resolve the event, as the pipeline would
    conn = connect(db)
    with conn:
        insert_readings(conn, [("2024-01-01 02:00:00", 0.4, 0)])
        upsert_scores(
            conn,
            pd.DataFrame({"actual_kw": [0.4], "expected_kw": [0.4], "spread_kw": [0.15], "score": [0.0]},
                         index=pd.DatetimeIndex(["2024-01-01 02:00:00"])),
            "stub-v1",
        )
        engine = EventEngine(conn, 10.0, 5.0, persistence=2, make_chart=False,
                             chart_dir=tmp_path / "charts")
        engine.process(pd.Timestamp("2024-01-01 02:00:00"), 0.4, 0.4, 0.15, 0.0)
    conn.close()

    second = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    assert second["freshness"] == "2024-01-01 02:00:00"
    assert second["last_scored"] == "2024-01-01 02:00:00"
    assert second["status"] == "ok"
    assert second["events_table"].iloc[0]["State"] == "RESOLVED"


def test_alert_label_mapping():
    assert dashboard._alert_label(1, None) == "Sent"
    assert dashboard._alert_label(0, DRY_RUN_ERROR) == "Dry-run"
    assert dashboard._alert_label(0, "Telegram API error: HTTP 400") == "Failed"
    assert dashboard._alert_label(0, None) == "Not sent"


# ---------------------------------------------------------------- figure


def test_figure_has_band_actual_markers_and_gap_shapes(tmp_path):
    db = _build_demo_db(tmp_path / "demo.db", status="ACTIVE", with_gap=True)
    data = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    fig = dashboard.build_usage_figure(data["chart"])

    names = [tr.name for tr in fig.data]
    assert "Actual" in names and "Expected" in names and "Expected ± spread" in names
    assert "Flagged surge" in names
    marker = [tr for tr in fig.data if tr.name == "Flagged surge"][0]
    assert list(marker.y) == [pytest.approx(5.4, abs=0.01)]
    assert marker.marker.color == dashboard.PALETTE["anomaly"]

    layout = fig.layout
    assert layout.paper_bgcolor == "#FFFFFF" and layout.plot_bgcolor == "#FFFFFF"
    assert layout.font.color == "#1F2328"
    assert len(layout.shapes) == 1  # the missing-minutes gap band
    assert layout.shapes[0].type == "rect"

    # actual trace must not connect across the gap (NaN breaks the line)
    actual_trace = [tr for tr in fig.data if tr.name == "Actual"][0]
    y = np.asarray(actual_trace.y, dtype="float64")
    assert np.isnan(y).sum() == 6


def test_figure_score_panel_thresholds_and_confirmation_markers(tmp_path):
    db = _build_demo_db(tmp_path / "demo.db", status="ACTIVE", with_gap=True)
    data = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    chart = data["chart"]
    # demo DB: scores are ~33.3 at minutes 60,61,62 (threshold 10, persistence 2) -> trigger at 01:01
    assert [str(t) for t in chart["triggers"]] == ["2024-01-01 01:01:00"]
    fig = dashboard.build_usage_figure(chart)
    by_name = {tr.name: tr for tr in fig.data if tr.name}
    for name in ("Residual score", "Alert threshold 10.0", "Recovery threshold 5.0", "Confirmation"):
        assert name in by_name, name
    np.testing.assert_allclose(
        np.asarray(by_name["Residual score"].y, dtype="float64"), chart["score"].to_numpy(), equal_nan=True
    )
    assert list(by_name["Alert threshold 10.0"].y) == [10.0, 10.0]
    assert list(by_name["Recovery threshold 5.0"].y) == [5.0, 5.0]
    assert list(by_name["Confirmation"].x) == [pd.Timestamp("2024-01-01 01:01:00")]
    assert float(by_name["Confirmation"].y[0]) == pytest.approx(33.333, abs=0.01)

    assert fig.layout.yaxis.title.text == "Power (kW)"
    assert fig.layout.yaxis2.title.text == "Score"
    assert fig.layout.height == 450
    ann = [str(a.text) for a in fig.layout.annotations]
    assert any("Alert 10.0" in t for t in ann) and any("Recovery 5.0" in t for t in ann)


def test_expected_band_clipped_at_zero_no_score_and_single_point(tmp_path):
    idx = pd.date_range("2024-01-01", periods=3, freq="1min")
    chart = {
        "index": idx,
        "actual": pd.Series([0.1, 0.2, 0.1], index=idx),
        "expected": pd.Series([0.2, 0.2, 0.2], index=idx),
        "spread": pd.Series([0.5, 0.5, 0.5], index=idx),
        "score": pd.Series(dtype="float64"),
        "triggers": [], "gaps": [], "events": [],
        "alert_threshold": None, "recovery_threshold": None,
        "window_start": "x", "window_end": "y",
    }
    fig = dashboard.build_usage_figure(chart)
    lower = [tr for tr in fig.data if tr.name == "Expected ± spread (lower)"][0]
    assert list(lower.y) == [0.0, 0.0, 0.0]  # 0.2 - 0.5 clipped at 0, not negative
    upper = [tr for tr in fig.data if tr.name == "Expected ± spread"][0]
    np.testing.assert_allclose(np.asarray(upper.y, dtype="float64"), [0.7, 0.7, 0.7])
    names = [tr.name for tr in fig.data]
    assert "Residual score" not in names and "Alert threshold 10.0" not in names
    assert any("No score data" in str(a.text) for a in fig.layout.annotations)

    # single-point window does not crash
    idx1 = pd.date_range("2024-01-01", periods=1, freq="1min")
    one = dict(chart)
    one.update({
        "index": idx1,
        "actual": pd.Series([0.1], index=idx1),
        "expected": pd.Series([0.2], index=idx1),
        "spread": pd.Series([0.05], index=idx1),
    })
    fig1 = dashboard.build_usage_figure(one)
    assert "Actual" in [tr.name for tr in fig1.data]


def test_staleness_detection(tmp_path):
    db = _build_demo_db(tmp_path / "demo.db", status="RESOLVED", with_gap=False)
    fresh = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    assert fresh["stale"]["stale"] is False
    assert fresh["stale"]["stale_after_minutes"] == 60.0
    assert fresh["stale"]["lag_minutes"] == pytest.approx(0.0)

    conn = connect(db)
    with conn:
        set_meta(conn, "pipeline.cursor_ts", "2024-01-01 04:00:00")  # last score is 01:59 -> 121 min behind
    conn.close()
    stale = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    assert stale["stale"]["stale"] is True
    assert stale["stale"]["lag_minutes"] == pytest.approx(121.0)
    assert "behind the pipeline cursor" in stale["stale"]["reason"]
    relaxed = dashboard.load_dashboard_data(db, _cfg(tmp_path), stale_after_minutes=180)
    assert relaxed["stale"]["stale"] is False

    # processed readings but no scores at all -> stale with an explicit reason
    db2 = tmp_path / "unscored.db"
    init_db(db2)
    conn2 = connect(db2)
    with conn2:
        insert_readings(conn2, [("2024-01-01 00:00:00", 0.3, 0), ("2024-01-01 00:01:00", 0.3, 0)])
        set_meta(conn2, "pipeline.cursor_ts", "2024-01-01 00:01:00")
    conn2.close()
    d2 = dashboard.load_dashboard_data(db2, _cfg(tmp_path))
    assert d2["last_scored"] is None
    assert d2["stale"]["stale"] is True and "no scores" in d2["stale"]["reason"]


def test_streamlit_app_renders_with_refresh_button(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db = _build_demo_db(tmp_path / "app.db", status="ACTIVE", with_gap=False)
    monkeypatch.setenv("ENERGY_ANOMALY_DB", str(db))
    at = AppTest.from_file(str(REPO_ROOT / "src" / "energy_anomaly" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert any(b.label == "Refresh" for b in at.button)
    assert any("Surge active" in m.value for m in at.markdown)
    # clicking Refresh re-reads the DB without error
    if at.button:
        at.button[0].click().run()
        assert not at.exception


def test_figure_works_with_actual_only(tmp_path):
    db = tmp_path / "raw.db"
    init_db(db)
    conn = connect(db)
    with conn:
        insert_readings(conn, [(ts_to_str(pd.Timestamp("2024-01-01 00:00") + pd.Timedelta(minutes=i)), 0.5, 0) for i in range(10)])
    conn.close()
    data = dashboard.load_dashboard_data(db, _cfg(tmp_path))
    assert data["has_data"] is True and data["last_scored"] is None
    assert data["status"] == "ok"
    fig = dashboard.build_usage_figure(data["chart"])
    assert [tr.name for tr in fig.data] == ["Actual"]


# ---------------------------------------------------------- style checks


def test_streamlit_theme_is_light_and_minimal():
    cfg_path = REPO_ROOT / ".streamlit" / "config.toml"
    theme = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    t = theme["theme"]
    assert t["base"] == "light"
    assert t["primaryColor"].upper() == "#2F6F4E"
    assert t["backgroundColor"].upper() == "#FFFFFF"
    assert t["secondaryBackgroundColor"].upper() == "#F7F7F5"
    assert t["textColor"].upper() == "#1F2328"
    assert t["font"] == "sans serif"
    assert theme["client"]["toolbarMode"] == "minimal"
    assert theme["browser"]["gatherUsageStats"] is False

    # restrained palette: only the documented light/neutral/accent/anomaly colours
    allowed = {"#FFFFFF", "#F7F7F5", "#1F2328", "#6B7280", "#E5E7EB", "#2F6F4E", "#B42318", "#9CA3AF"}
    assert set(dashboard.PALETTE.values()) == allowed
    # no neon-looking hex colours or CSS gradients/glows in the dashboard source
    src = Path(dashboard.__file__).read_text(encoding="utf-8").lower()
    for token in ("linear-gradient", "radial-gradient", "text-shadow", "box-shadow", "unsafe_allow_html"):
        assert token not in src
