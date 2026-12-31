"""Alert payload building, message formatting and chart snapshots (M6).

This module has no side effects on delivery: it builds the explanatory payload, renders the
chart PNG and formats the human message. Telegram delivery / dry-run is added in M7, which
reads the payload stored in the `alerts` table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

DEFAULT_ADVICE = (
    "Check whether high-power equipment is running unexpectedly "
    "(heater, water heater, pumps, etc.)."
)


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
