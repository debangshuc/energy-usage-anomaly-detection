"""Tests for Telegram delivery, dry-run and failure handling (M7 gates)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import requests

from energy_anomaly.alerts import (
    build_event_payload,
    deliver_alert,
    format_event_message,
    send_telegram_alert,
)
from energy_anomaly.config import TelegramCredentials
from energy_anomaly.store import connect, init_db, utc_now_iso

TOKEN = "123456:TEST_SECRET_TOKEN"
CREDS = TelegramCredentials(bot_token=TOKEN, chat_id="4242")


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self._body = body or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok(message_id: int = 777):
    return FakeResponse(200, {"ok": True, "result": {"message_id": message_id}})


def _payload(chart_path=None, text=None):
    p = build_event_payload(
        event_id=3,
        onset_ts="2024-03-05 14:25:00",
        ts="2024-03-05 14:28:00",
        actual_kw=6.4,
        expected_kw=1.1,
        spread_kw=0.35,
        score=15.14,
        advice_line="Check equipment.",
        dashboard_url="http://localhost:8501",
        chart_path=str(chart_path) if chart_path else None,
    )
    p["text"] = text or format_event_message(p)
    return p


def _cfg(dry_run=False, max_retries=0, backoff=0.0):
    return {
        "alerting": {
            "dry_run": dry_run,
            "telegram": {
                "api_base": "https://api.telegram.org",
                "timeout_seconds": 5,
                "max_retries": max_retries,
                "retry_backoff_seconds": backoff,
            },
        }
    }


@pytest.fixture()
def alert_db(tmp_path: Path):
    """Fresh DB with one event + one alert row carrying a real payload."""
    db = tmp_path / "alerts.db"
    init_db(db)
    conn = connect(db)
    now = utc_now_iso()
    with conn:
        conn.execute(
            "INSERT INTO events(onset_ts, state, hits, created_at, updated_at) VALUES('2024-03-05 14:25:00', 'ACTIVE', 2, ?, ?)",
            (now, now),
        )
        cur = conn.execute(
            "INSERT INTO alerts(event_id, created_at, channel, ok, payload) VALUES(1, ?, 'telegram', 0, ?)",
            (now, json.dumps(_payload())),
        )
        alert_id = int(cur.lastrowid)
    yield conn, alert_id
    conn.close()


# --------------------------------------------------------------- sender


def test_send_photo_with_caption_and_chart(tmp_path):
    chart = tmp_path / "event_3.png"
    chart.write_bytes(b"\x89PNG fake image bytes")
    payload = _payload(chart)
    session = FakeSession([_ok(777)])
    res = send_telegram_alert(payload, CREDS, chart, session=session, sleep=lambda s: None)

    assert res == {
        "ok": True, "status": "sent", "error": None, "attempts": 1, "message_id": 777, "method": "sendPhoto",
    }
    assert len(session.calls) == 1
    url, kwargs = session.calls[0]
    assert url == f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    assert kwargs["data"]["chat_id"] == "4242"
    assert kwargs["data"]["caption"] == payload["text"]
    assert kwargs["files"]["photo"][0] == "event_3.png"
    assert kwargs["files"]["photo"][2] == "image/png"
    assert kwargs["timeout"] == 15.0


def test_send_falls_back_to_text_when_chart_missing():
    payload = _payload(None)
    session = FakeSession([_ok(101)])
    res = send_telegram_alert(payload, CREDS, "does/not/exist.png", session=session, sleep=lambda s: None)
    assert res["ok"] is True and res["method"] == "sendMessage"
    url, kwargs = session.calls[0]
    assert url.endswith("/sendMessage") and "/sendMessage" in url
    assert kwargs["data"]["text"] == payload["text"]
    assert "files" not in kwargs


def test_missing_credentials_returns_status_without_network():
    session = FakeSession([])  # would fail if called
    res = send_telegram_alert(_payload(), TelegramCredentials(None, None), session=session)
    assert res["ok"] is False and res["status"] == "missing_credentials"
    assert res["attempts"] == 0 and session.calls == []


def test_retries_then_succeeds_on_transient_error(monkeypatch):
    slept = []
    session = FakeSession([requests.Timeout("timed out"), _ok(55)])
    res = send_telegram_alert(
        _payload(), CREDS, session=session, max_retries=2, backoff_seconds=0.25, sleep=slept.append
    )
    assert res["ok"] is True and res["status"] == "sent"
    assert res["attempts"] == 2 and res["message_id"] == 55
    assert slept == [0.25]
    assert len(session.calls) == 2


def test_api_error_is_reported_and_retried_up_to_limit():
    session = FakeSession(
        [
            FakeResponse(400, {"ok": False, "description": "Bad Request: chat not found"}),
            FakeResponse(500, {"ok": False, "description": "Internal Server Error"}),
        ]
    )
    res = send_telegram_alert(_payload(), CREDS, session=session, max_retries=1, sleep=lambda s: None)
    assert res["ok"] is False and res["status"] == "failed"
    assert res["attempts"] == 2
    assert "HTTP 500" in res["error"] and "Internal Server Error" in res["error"]


def test_network_error_message_has_token_redacted():
    leaky = requests.ConnectionError(
        f"HTTPSConnectionPool: failed posting to https://api.telegram.org/bot{TOKEN}/sendMessage"
    )
    session = FakeSession([leaky, leaky])
    res = send_telegram_alert(_payload(), CREDS, session=session, max_retries=1, sleep=lambda s: None)
    assert res["ok"] is False and res["status"] == "failed"
    assert TOKEN not in res["error"]
    assert "<redacted>" in res["error"]


def test_long_caption_is_truncated_to_telegram_limit(tmp_path):
    chart = tmp_path / "event_3.png"
    chart.write_bytes(b"png")
    long_text = "x" * 1500
    session = FakeSession([_ok(9)])
    res = send_telegram_alert(_payload(None, text=long_text), CREDS, chart, session=session)
    assert res["ok"] is True
    caption = session.calls[0][1]["data"]["caption"]
    assert len(caption) == 1024 and caption.endswith("…")


# ------------------------------------------------------------ delivery


def test_dry_run_logs_payload_without_sending(alert_db, caplog, monkeypatch):
    conn, alert_id = alert_db

    def _boom(*args, **kwargs):
        raise AssertionError("network must not be called in dry-run")

    monkeypatch.setattr(requests, "post", _boom)
    with caplog.at_level(logging.INFO, logger="energy_anomaly.alerts"):
        res = deliver_alert(conn, alert_id, _cfg(dry_run=True), credentials=CREDS)

    assert res["status"] == "dry_run" and res["ok"] is False
    assert res["attempts"] == 0
    assert "Unusual electricity surge detected" in caplog.text
    assert "6.40 kW vs 1.10 kW expected" in caplog.text
    row = conn.execute("SELECT ok, error FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    # handled in dry-run: not sent, and marked so restarts don't re-handle it
    assert row["ok"] == 0 and row["error"] == "dry_run (not sent)"


def test_deliver_success_updates_alert_row(alert_db):
    conn, alert_id = alert_db
    session = FakeSession([_ok(888)])
    res = deliver_alert(conn, alert_id, _cfg(), credentials=CREDS, session=session, sleep=lambda s: None)
    assert res["ok"] is True and res["status"] == "sent" and res["alert_id"] == alert_id
    assert res["event_id"] == 1 and res["message_id"] == 888
    row = conn.execute("SELECT ok, error FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    assert row["ok"] == 1 and row["error"] is None


def test_deliver_failure_is_logged_and_does_not_raise(alert_db):
    conn, alert_id = alert_db
    leaky = requests.ConnectionError(f".../bot{TOKEN}/sendMessage unreachable")
    session = FakeSession([leaky])
    res = deliver_alert(conn, alert_id, _cfg(), credentials=CREDS, session=session, sleep=lambda s: None)
    assert res["ok"] is False and res["status"] == "failed"
    row = conn.execute("SELECT ok, error FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    assert row["ok"] == 0
    assert row["error"] and TOKEN not in row["error"] and "<redacted>" in row["error"]


def test_deliver_missing_credentials_logs_error_and_does_not_raise(alert_db):
    conn, alert_id = alert_db
    session = FakeSession([])
    res = deliver_alert(
        conn, alert_id, _cfg(), credentials=TelegramCredentials(None, None), session=session
    )
    assert res["ok"] is False and res["status"] == "missing_credentials"
    assert session.calls == []
    row = conn.execute("SELECT ok, error FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    assert row["ok"] == 0 and "not configured" in row["error"]


def test_already_sent_alert_is_not_sent_again(alert_db):
    conn, alert_id = alert_db
    with conn:
        conn.execute("UPDATE alerts SET ok = 1 WHERE id = ?", (alert_id,))
    session = FakeSession([])  # no responses; any call would IndexError
    res = deliver_alert(conn, alert_id, _cfg(), credentials=CREDS, session=session)
    assert res["ok"] is True and res["status"] == "already_sent"
    assert session.calls == []


def test_deliver_unknown_alert_returns_not_found(alert_db):
    conn, _ = alert_db
    res = deliver_alert(conn, 9999, _cfg(), credentials=CREDS)
    assert res["status"] == "not_found" and res["ok"] is False


def test_deliver_uses_config_defaults_when_dry_run_not_passed(alert_db):
    """_cfg(dry_run=True) -> deliver_alert must respect cfg.alerting.dry_run."""
    conn, alert_id = alert_db
    res = deliver_alert(conn, alert_id, _cfg(dry_run=True), credentials=CREDS)
    assert res["status"] == "dry_run"
    # explicit override wins
    session = FakeSession([_ok(1)])
    res2 = deliver_alert(conn, alert_id, _cfg(dry_run=True), credentials=CREDS, dry_run=False, session=session)
    assert res2["status"] == "sent"
