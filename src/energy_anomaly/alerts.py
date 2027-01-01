"""Alert payload building, message formatting and chart snapshots (M6).

This module has no side effects on delivery: it builds the explanatory payload, renders the
chart PNG and formats the human message. Telegram delivery / dry-run is added in M7, which
reads the payload stored in the `alerts` table.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd
import requests

from energy_anomaly.config import load_config, load_telegram_credentials

logger = logging.getLogger(__name__)

DEFAULT_ADVICE = (
    "Check whether high-power equipment is running unexpectedly "
    "(heater, water heater, pumps, etc.)."
)
TELEGRAM_CAPTION_LIMIT = 1024
DEFAULT_API_BASE = "https://api.telegram.org"
DRY_RUN_ERROR = "dry_run (not sent)"  # alerts.error value for dry-run-handled rows


def _naive_ts(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def ts_label(value: Any) -> str:
    """Human label like 'Tue 03:12 UTC'."""
    return _naive_ts(value).strftime("%a %H:%M UTC")


def multiplier_of(actual_kw: float, expected_kw: float | None) -> float | None:
    """How many times the usual (expected) usage the actual reading is, or None."""
    if expected_kw is None or expected_kw <= 0:
        return None
    return float(actual_kw) / float(expected_kw)


def duration_minutes(onset_ts: Any, ts: Any) -> int:
    """Inclusive duration in whole minutes from onset to the current reading (min 1)."""
    delta = (_naive_ts(ts) - _naive_ts(onset_ts)).total_seconds() / 60.0
    return int(round(delta)) + 1


def build_event_payload(
    *,
    event_id: int,
    onset_ts: Any,
    ts: Any,
    actual_kw: float,
    expected_kw: float,
    spread_kw: float,
    score: float,
    advice_line: str | None = None,
    dashboard_url: str = "http://localhost:8501",
    chart_path: str | None = None,
) -> dict[str, Any]:
    """Explanatory payload for one confirmed surge event."""
    onset = _naive_ts(onset_ts)
    t = _naive_ts(ts)
    mult = multiplier_of(actual_kw, expected_kw)
    return {
        "event_id": int(event_id),
        "onset_ts": onset.strftime("%Y-%m-%d %H:%M:%S"),
        "ts": t.strftime("%Y-%m-%d %H:%M:%S"),
        "time_label": ts_label(t),
        "actual_kw": round(float(actual_kw), 3),
        "expected_kw": round(float(expected_kw), 3),
        "spread_kw": round(float(spread_kw), 3),
        "score": round(float(score), 2),
        "multiplier": None if mult is None else round(mult, 2),
        "duration_min": duration_minutes(onset, t),
        "advice": advice_line or DEFAULT_ADVICE,
        "dashboard_url": dashboard_url,
        "chart_path": chart_path,
    }


def format_event_message(payload: Mapping[str, Any]) -> str:
    """Plain, readable alert text (used as the Telegram message body in M7)."""
    mult = payload.get("multiplier")
    if mult is not None:
        usual = f"({mult:.1f}× the usual for this hour)"
    else:
        usual = "(expected usage was near zero)"
    lines = [
        "Unusual electricity surge detected",
        f"Time: {payload['time_label']}",
        (
            f"Usage: {payload['actual_kw']:.2f} kW vs {payload['expected_kw']:.2f} kW expected "
            f"{usual}"
        ),
        f"Ongoing: {payload['duration_min']} min",
        str(payload["advice"]),
        f"Event #{payload['event_id']} | Dashboard: {payload['dashboard_url']}",
    ]
    return "\n".join(lines)


def build_resolution_payload(
    *,
    event_id: int,
    onset_ts: Any,
    resolved_ts: Any,
    peak_kw: float | None = None,
    peak_ts: Any | None = None,
    expected_kw: float | None = None,
    score: float | None = None,
    multiplier: float | None = None,
    dashboard_url: str = "http://localhost:8501",
) -> dict[str, Any]:
    """Payload for the optional short 'surge ended' notice (alerts.kind = resolution)."""
    onset = _naive_ts(onset_ts)
    resolved = _naive_ts(resolved_ts)
    mult = multiplier
    if mult is None and peak_kw is not None and expected_kw is not None:
        mult = multiplier_of(peak_kw, expected_kw)
    return {
        "kind": "resolution",
        "event_id": int(event_id),
        "onset_ts": onset.strftime("%Y-%m-%d %H:%M:%S"),
        "resolved_ts": resolved.strftime("%Y-%m-%d %H:%M:%S"),
        "time_label": ts_label(resolved),
        "duration_min": duration_minutes(onset, resolved),
        "peak_kw": None if peak_kw is None else round(float(peak_kw), 3),
        "peak_ts": None if peak_ts is None else _naive_ts(peak_ts).strftime("%Y-%m-%d %H:%M:%S"),
        "expected_kw": None if expected_kw is None else round(float(expected_kw), 3),
        "score": None if score is None else round(float(score), 2),
        "multiplier": None if mult is None else round(float(mult), 2),
        "dashboard_url": dashboard_url,
        "chart_path": None,
    }


def format_resolution_message(payload: Mapping[str, Any]) -> str:
    """Short 'surge ended' text (no chart attachment)."""
    started = _naive_ts(payload["onset_ts"]).strftime("%a %H:%M UTC")
    ended = _naive_ts(payload["resolved_ts"]).strftime("%a %H:%M UTC")
    lines = [
        "Surge ended",
        f"Time: {started} → {ended}",
        f"Duration: {payload['duration_min']} min",
    ]
    if payload.get("peak_kw") is not None and payload.get("expected_kw") is not None:
        mult = payload.get("multiplier")
        mult_txt = f" ({mult:.1f}× the usual for this hour)" if mult is not None else ""
        lines.append(f"Peak: {payload['peak_kw']:.2f} kW vs {payload['expected_kw']:.2f} kW expected{mult_txt}")
    lines.append(f"Event #{payload['event_id']} | Dashboard: {payload['dashboard_url']}")
    return "\n".join(lines)


def render_chart_snapshot(
    chart_df: pd.DataFrame,
    payload: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Render the event chart (actual vs expected ± spread, alert point) to a PNG.

    ``chart_df`` is indexed by naive-UTC timestamps with columns actual_kw, expected_kw
    and spread_kw. Minimal light palette, matching the dashboard guidelines.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    df = chart_df.copy()
    if "ts" in df.columns:
        df = df.set_index("ts")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=120)
    if "expected_kw" in df.columns and df["expected_kw"].notna().any():
        exp = df["expected_kw"].astype("float64")
        spr = df["spread_kw"].astype("float64") if "spread_kw" in df.columns else exp * 0.0
        ax.fill_between(
            df.index, exp - spr, exp + spr, color="#2F6F4E", alpha=0.14, linewidth=0,
            label="expected ± spread",
        )
        ax.plot(df.index, exp, color="#2F6F4E", linewidth=1.3, label="expected")
    if "actual_kw" in df.columns and df["actual_kw"].notna().any():
        ax.plot(df.index, df["actual_kw"].astype("float64"), color="#1F2328", linewidth=1.1, label="actual")

    alert_ts = _naive_ts(payload["ts"])
    alert_kw = float(payload["actual_kw"])
    ax.scatter([alert_ts], [alert_kw], color="#B42318", s=26, zorder=5, label="alert")
    ax.annotate(
        f"alert at {alert_ts.strftime('%H:%M')}",
        xy=(alert_ts, alert_kw),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=7.5,
        color="#B42318",
    )

    ax.set_title(
        f"Surge — Event #{payload['event_id']} — {payload['time_label']}",
        fontsize=9.5,
        loc="left",
        color="#1F2328",
    )
    ax.set_ylabel("Power (kW)", fontsize=8.5, color="#1F2328")
    ax.tick_params(labelsize=7.5, colors="#374151")
    ax.grid(True, color="#E5E7EB", linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=4)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ------------------------------------------------------------- Telegram (M7)


def _truncate(text: str, limit: int = TELEGRAM_CAPTION_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _redact(text: str, token: str | None) -> str:
    """Never let the bot token leak into stored/logged error messages."""
    if token:
        text = text.replace(token, "<redacted>")
    return text


def send_telegram_alert(
    payload: Mapping[str, Any],
    credentials: Any,
    chart_path: str | Path | None = None,
    *,
    api_base: str = DEFAULT_API_BASE,
    timeout: float = 15.0,
    max_retries: int = 2,
    backoff_seconds: float = 1.0,
    session: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send one alert (chart photo + caption, or text fallback) via the Telegram Bot API.

    Returns a result dict ``{ok, status, error, attempts, message_id, method}`` and never
    raises for network/API problems. ``status`` is one of ``sent``, ``missing_credentials``
    or ``failed``. Tokens are redacted from error strings.
    """
    token = getattr(credentials, "bot_token", None)
    chat_id = getattr(credentials, "chat_id", None)
    if not token or not chat_id:
        return {
            "ok": False,
            "status": "missing_credentials",
            "error": "Telegram credentials are not configured",
            "attempts": 0,
            "message_id": None,
            "method": None,
        }

    text = str(payload.get("text") or format_event_message(payload))
    candidate = chart_path if chart_path is not None else payload.get("chart_path")
    chart: Path | None = Path(candidate) if candidate else None
    use_photo = bool(chart is not None and chart.exists())
    method = "sendPhoto" if use_photo else "sendMessage"
    post = session.post if session is not None else requests.post
    base = api_base.rstrip("/")
    attempts = 0
    last_error: str | None = None
    retries = max(0, int(max_retries))

    for attempt in range(retries + 1):
        attempts += 1
        try:
            if use_photo:
                url = f"{base}/bot{token}/sendPhoto"
                with open(chart, "rb") as fh:
                    resp = post(
                        url,
                        data={"chat_id": str(chat_id), "caption": _truncate(text)},
                        files={"photo": (chart.name, fh, "image/png")},
                        timeout=timeout,
                    )
            else:
                url = f"{base}/bot{token}/sendMessage"
                resp = post(
                    url,
                    data={"chat_id": str(chat_id), "text": text},
                    timeout=timeout,
                )
            status = getattr(resp, "status_code", None)
            try:
                body = resp.json()
            except Exception:
                body = None
            if status == 200 and isinstance(body, dict) and body.get("ok"):
                result = body.get("result") or {}
                return {
                    "ok": True,
                    "status": "sent",
                    "error": None,
                    "attempts": attempts,
                    "message_id": result.get("message_id"),
                    "method": method,
                }
            description = body.get("description") if isinstance(body, dict) else None
            last_error = f"Telegram API error: HTTP {status}" + (f" - {description}" if description else "")
        except Exception as exc:  # network errors, timeouts, bad responses
            last_error = f"{type(exc).__name__}: {exc}"
        last_error = _redact(last_error or "", token)
        if attempt < retries and backoff_seconds > 0:
            sleep(float(backoff_seconds))

    return {
        "ok": False,
        "status": "failed",
        "error": last_error,
        "attempts": attempts,
        "message_id": None,
        "method": method,
    }


def deliver_alert(
    conn: sqlite3.Connection,
    alert_id: int,
    cfg: Mapping[str, Any] | None = None,
    *,
    credentials: Any = None,
    dry_run: bool | None = None,
    session: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Deliver one stored alert row and record the outcome in ``alerts.ok/error``.

    * ``alerting.dry_run: true`` (default) logs the exact payload + chart path and sends
      nothing; the row is marked ``ok = 0`` with ``error = 'dry_run (not sent)'`` so later
      restarts do not re-handle it and a later live run does not send stale alerts.
    * Missing/failed Telegram credentials or API errors never raise: the row is marked
      ``ok = 0`` with a sanitised error and the pipeline keeps going.
    * An alert that is already ``ok = 1`` is not sent again (status ``already_sent``).
    """
    cfg = cfg or load_config()
    a = cfg.get("alerting", {}) or {}
    dry = bool(a.get("dry_run", True)) if dry_run is None else bool(dry_run)

    row = conn.execute(
        "SELECT id, event_id, channel, ok, error, payload FROM alerts WHERE id = ?",
        (int(alert_id),),
    ).fetchone()
    if row is None:
        return {
            "ok": False,
            "status": "not_found",
            "alert_id": int(alert_id),
            "event_id": None,
            "error": "alert row not found",
            "attempts": 0,
            "message_id": None,
            "method": None,
        }

    payload = json.loads(row["payload"])
    text = str(payload.get("text") or format_event_message(payload))
    base_result = {"alert_id": int(alert_id), "event_id": int(row["event_id"])}

    if int(row["ok"]) == 1:
        return {
            **base_result,
            "ok": True,
            "status": "already_sent",
            "error": None,
            "attempts": 0,
            "message_id": None,
            "method": None,
        }

    if dry:
        logger.info(
            "[dry-run] alert %s (event %s) not sent:\n%s\nchart=%s",
            alert_id,
            row["event_id"],
            text,
            payload.get("chart_path"),
        )
        # Record that this alert was handled in dry-run so restarts do not log it again
        # and a later live run does not unexpectedly send old dry-run alerts.
        with conn:
            conn.execute(
                "UPDATE alerts SET ok = 0, error = ? WHERE id = ?",
                (DRY_RUN_ERROR, int(alert_id)),
            )
        return {
            **base_result,
            "ok": False,
            "status": "dry_run",
            "error": None,
            "attempts": 0,
            "message_id": None,
            "method": None,
        }

    if credentials is None:
        credentials = load_telegram_credentials()
    tcfg = a.get("telegram", {}) or {}
    result = send_telegram_alert(
        payload,
        credentials,
        payload.get("chart_path"),
        api_base=str(tcfg.get("api_base", DEFAULT_API_BASE)),
        timeout=float(tcfg.get("timeout_seconds", 15.0)),
        max_retries=int(tcfg.get("max_retries", 2)),
        backoff_seconds=float(tcfg.get("retry_backoff_seconds", 1.0)),
        session=session,
        sleep=sleep,
    )

    with conn:
        if result["ok"]:
            conn.execute("UPDATE alerts SET ok = 1, error = NULL WHERE id = ?", (int(alert_id),))
        else:
            conn.execute(
                "UPDATE alerts SET ok = 0, error = ? WHERE id = ?",
                (result.get("error") or result["status"], int(alert_id)),
            )

    if result["ok"]:
        logger.info(
            "alert %s sent to Telegram (message_id=%s, method=%s, attempts=%s)",
            alert_id,
            result.get("message_id"),
            result.get("method"),
            result.get("attempts"),
        )
    else:
        logger.warning("alert %s delivery failed: %s", alert_id, result.get("error") or result["status"])
    return {**base_result, **result}


def retry_failed_alerts(
    conn: sqlite3.Connection,
    cfg: Mapping[str, Any] | None = None,
    *,
    alert_ids: list[int] | None = None,
    credentials: Any = None,
    dry_run: bool | None = None,
    session: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Retry alerts that previously failed delivery (``ok=0`` with a real error).

    * dry-run-handled rows (``error == 'dry_run (not sent)'``) are never retried;
    * respects ``alerting.dry_run`` (or an explicit ``dry_run`` override): when true, no
      network call is made and rows are left untouched (status ``skipped_dry_run``);
    * each attempt goes through ``deliver_alert`` so ``alerts.ok/error`` are updated and
      errors stay sanitised; failures never raise.
    """
    cfg = cfg or load_config()
    a = cfg.get("alerting", {}) or {}
    dry = bool(a.get("dry_run", True)) if dry_run is None else bool(dry_run)

    sql = "SELECT id FROM alerts WHERE ok = 0 AND error IS NOT NULL AND error != ?"
    params: list[Any] = [DRY_RUN_ERROR]
    if alert_ids:
        ids = [int(i) for i in alert_ids]
        sql += f" AND id IN ({','.join('?' for _ in ids)})"
        params.extend(ids)
    sql += " ORDER BY id"
    selected = [int(r["id"]) for r in conn.execute(sql, params).fetchall()]

    summary: dict[str, Any] = {
        "status": "ok",
        "candidates": selected,
        "attempted": 0,
        "sent": 0,
        "failed": 0,
        "results": [],
    }
    if not selected:
        summary["status"] = "nothing_to_retry"
        return summary
    if dry:
        logger.info(
            "[dry-run] retry-alerts: %d failed alert(s) would be retried, but alerting.dry_run is true: %s",
            len(selected), selected,
        )
        summary["status"] = "skipped_dry_run"
        return summary

    for alert_id in selected:
        res = deliver_alert(
            conn, alert_id, cfg, credentials=credentials, dry_run=False, session=session, sleep=sleep
        )
        summary["attempted"] += 1
        if res.get("ok"):
            summary["sent"] += 1
        else:
            summary["failed"] += 1
        summary["results"].append(
            {k: res.get(k) for k in ("alert_id", "event_id", "status", "ok", "message_id", "error")}
        )
    summary["status"] = "ok" if summary["failed"] == 0 else "partial_failure"
    return summary
