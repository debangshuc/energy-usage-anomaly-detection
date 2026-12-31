"""Send one sample alert through the real delivery path to verify Telegram (M7).

By default the script only exercises dry-run (logs the payload, sends nothing). Pass
``--live`` to actually call the Telegram Bot API using the credentials in ``.env``.

The sample alert is stored in a throwaway SQLite DB and delivered with ``deliver_alert``
(the same function the pipeline uses), including the DB ok/error update.

Usage:
    python scripts/send_test_alert.py            # dry-run
    python scripts/send_test_alert.py --live     # real Telegram message
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import logging  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energy_anomaly.alerts import (  # noqa: E402
    build_event_payload,
    deliver_alert,
    format_event_message,
    render_chart_snapshot,
)
from energy_anomaly.config import load_config, resolve_path  # noqa: E402
from energy_anomaly.store import connect, init_db, insert_readings, ts_to_str  # noqa: E402


def _sample_chart(chart_dir: Path) -> tuple[Path, pd.Timestamp]:
    """Synthetic 30-minute series with a clear surge at the end; returns (path, alert_ts)."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-03-05 14:00", periods=30, freq="1min")
    actual = np.clip(1.1 + rng.normal(0, 0.06, len(idx)), 0.4, None)
    actual[-5:] = [1.4, 1.6, 4.9, 6.4, 6.1]
    expected = np.full(len(idx), 1.1)
    spread = np.full(len(idx), 0.35)
    alert_ts = idx[-2]  # 14:28 -> actual 6.4 kW
    out = chart_dir / "test_alert.png"
    payload_stub = {"event_id": "TEST", "ts": ts_to_str(alert_ts), "actual_kw": 6.4, "time_label": "Tue 14:28 UTC"}
    frame = pd.DataFrame({"actual_kw": actual, "expected_kw": expected, "spread_kw": spread}, index=idx)
    render_chart_snapshot(frame, payload_stub, out)
    return out, alert_ts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="actually send via Telegram (overrides alerting.dry_run)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    a = cfg["alerting"]
    chart_dir = resolve_path(a.get("chart_dir", "artifacts/charts"))
    chart_dir.mkdir(parents=True, exist_ok=True)
    chart_path, alert_ts = _sample_chart(chart_dir)
    onset = alert_ts - pd.Timedelta(minutes=3)

    payload = build_event_payload(
        event_id=0,
        onset_ts=onset,
        ts=alert_ts,
        actual_kw=6.4,
        expected_kw=1.1,
        spread_kw=0.35,
        score=15.14,
        advice_line=a.get("advice_line"),
        dashboard_url=a.get("dashboard_url", "http://localhost:8501"),
        chart_path=str(chart_path),
    )
    payload["text"] = "[TEST] " + format_event_message(payload)

    # throwaway DB so the real alerts table is not polluted by a test event
    tmp = Path(tempfile.mkdtemp(prefix="energy_test_alert_"))
    db = tmp / "test.db"
    init_db(db)
    conn = connect(db)
    try:
        with conn:
            conn.execute(
                "INSERT INTO events(onset_ts, state, hits, created_at, updated_at) "
                "VALUES(?, 'RESOLVED', 2, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                (ts_to_str(onset),),
            )
            cur = conn.execute(
                "INSERT INTO alerts(event_id, created_at, channel, ok, payload) VALUES(1, '2026-01-01T00:00:00Z', 'telegram', 0, ?)",
                (json.dumps(payload),),
            )
            alert_id = int(cur.lastrowid)
        result = deliver_alert(
            conn,
            alert_id,
            cfg,
            dry_run=not args.live,
        )
        row = conn.execute("SELECT ok, error FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    finally:
        conn.close()

    summary = {
        "mode": "live" if args.live else "dry_run",
        "status": result.get("status"),
        "ok": result.get("ok"),
        "message_id": result.get("message_id"),
        "method": result.get("method"),
        "attempts": result.get("attempts"),
        "error": result.get("error"),
        "db_ok": row["ok"] if row else None,
        "db_error": row["error"] if row else None,
    }
    print(json.dumps(summary, indent=2))
    return 0 if (result.get("ok") or result.get("status") == "dry_run") else 1


if __name__ == "__main__":
    raise SystemExit(main())
