"""Read-only Streamlit dashboard for the energy surge monitor (M9).

Run:
    streamlit run src/energy_anomaly/dashboard.py

By default it reads ``data.db_path`` from config.yaml. Set the environment variable
``ENERGY_ANOMALY_DB`` to view another database (e.g. ``data/replay.db`` for the demo).

Design rules (docs/spec.md §9):
* Read-only: the SQLite connection is opened with ``mode=ro`` and the dashboard never
  calls any alert-sending or model-tuning code.
* Minimal light theme: white/neutral panels, dark grey text, one muted green accent,
  restrained red for anomalies, grey gap bands, system sans-serif, no neon/gradients.
* One page, single column: status header, usage chart, events & alerts table, DQ summary.
* Auto-refresh every ``dashboard.refresh_seconds`` via ``st.fragment(run_every=...)``;
  data is read fresh from SQLite on every refresh (no caching), so new rows appear.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from energy_anomaly.alerts import DRY_RUN_ERROR
from energy_anomaly.config import load_config, resolve_path
from energy_anomaly.store import ts_to_str

# Restrained, light palette — keep in sync with .streamlit/config.toml.
PALETTE: dict[str, str] = {
    "background": "#FFFFFF",
    "panel": "#F7F7F5",
    "text": "#1F2328",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "accent": "#2F6F4E",
    "anomaly": "#B42318",
    "gap": "#9CA3AF",
}
FONT_FAMILY = "-apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
BAND_FILL = "rgba(47, 111, 78, 0.14)"


# ------------------------------------------------------------------ connection


def resolve_db_path(cfg: Mapping[str, Any] | None = None) -> Path:
    """DB shown by the dashboard: ENERGY_ANOMALY_DB env override, else config data.db_path."""
    cfg = cfg or load_config()
    env = os.environ.get("ENERGY_ANOMALY_DB")
    if env:
        return Path(env)
    return resolve_path(cfg["data"]["db_path"])


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only (mode=ro); raises FileNotFoundError if missing."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path}")
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


# --------------------------------------------------------------- data loading


def _naive(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    except sqlite3.OperationalError:
        return default
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except (TypeError, ValueError):
        return row["value"]


def _alert_label(ok: int | None, error: str | None) -> str:
    if ok == 1:
        return "Sent"
    if error == DRY_RUN_ERROR:
        return "Dry-run"
    if error:
        return "Failed"
    return "Not sent"


def _format_events_table(events: list[dict[str, Any]], anchor: pd.Timestamp | None) -> pd.DataFrame:
    """Plain display table for events + alert status (most recent first)."""
    columns = [
        "Event", "Onset (UTC)", "Resolved (UTC)", "Duration (min)",
        "Peak kW", "Expected kW", "× usual", "Score", "State", "Alert",
    ]
    rows = []
    for ev in events:
        onset = _naive(ev["onset_ts"])
        resolved = _naive(ev["resolved_ts"]) if ev.get("resolved_ts") else None
        reference = resolved if resolved is not None else (anchor if anchor is not None else _naive(ev.get("peak_ts") or ev["onset_ts"]))
        duration = max(0, int(round((reference - onset).total_seconds() / 60.0)) + 1)
        mult = ev.get("multiplier")
        rows.append(
            {
                "Event": int(ev["id"]),
                "Onset (UTC)": onset.strftime("%Y-%m-%d %H:%M"),
                "Resolved (UTC)": resolved.strftime("%Y-%m-%d %H:%M") if resolved is not None else "—",
                "Duration (min)": duration,
                "Peak kW": None if ev.get("peak_kw") is None else round(float(ev["peak_kw"]), 2),
                "Expected kW": None if ev.get("expected_kw") is None else round(float(ev["expected_kw"]), 2),
                "× usual": None if mult is None else round(float(mult), 1),
                "Score": None if ev.get("score") is None else round(float(ev["score"]), 1),
                "State": str(ev["state"]),
                "Alert": _alert_label(ev.get("alert_ok"), ev.get("alert_error")),
            }
        )
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        df = df.sort_values("Event", ascending=False).reset_index(drop=True)
    return df


def _gap_runs(present: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive runs of False (missing minutes) as (start, end) timestamp pairs."""
    missing = ~present.astype(bool)
    runs: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if not missing.any():
        return runs
    start = None
    prev = None
    for ts, is_missing in missing.items():
        if is_missing and start is None:
            start = ts
        elif not is_missing and start is not None:
            runs.append((start, prev))
            start = None
        prev = ts
    if start is not None:
        runs.append((start, prev))
    return runs


def load_dashboard_data(
    db_path: str | Path,
    cfg: Mapping[str, Any] | None = None,
    chart_hours: float | None = None,
) -> dict[str, Any]:
    """Read everything the dashboard needs from SQLite (read-only, fresh each call)."""
    cfg = cfg or load_config()
    dcfg = cfg.get("dashboard") or {}
    hours = float(chart_hours if chart_hours is not None else dcfg.get("chart_hours", 24))
    label = str((cfg.get("project") or {}).get("building_label", "Building"))

    result: dict[str, Any] = {
        "db_path": str(db_path),
        "building_label": label,
        "has_data": False,
        "message": "No data yet.",
        "chart_hours": hours,
        "status": "ok",
        "freshness": None,
        "last_scored": None,
        "thresholds": {},
    }

    path = Path(db_path)
    if not path.exists():
        result["message"] = f"No database found at {path}. Run the pipeline first."
        return result

    conn = open_readonly(path)
    try:
        try:
            tables = _table_names(conn)
        except sqlite3.DatabaseError:
            result["message"] = f"Unreadable database at {path} (not a valid SQLite file)."
            return result
        if "readings" not in tables:
            result["message"] = "No data yet — the database has no readings table."
            return result

        readings_count = int(conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0]) if "readings" in tables else 0
        scores_count = int(conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0]) if "scores" in tables else 0
        if readings_count == 0:
            result["message"] = "No data yet — run ingest/replay to populate readings."
            return result
        result["has_data"] = True

        max_reading = conn.execute("SELECT MAX(ts) AS ts FROM readings").fetchone()["ts"]
        max_score = (
            conn.execute("SELECT MAX(ts) AS ts FROM scores").fetchone()["ts"]
            if "scores" in tables and scores_count > 0
            else None
        )
        anchor = _naive(max_score or max_reading)
        result["freshness"] = str(max_reading)
        result["last_scored"] = str(max_score) if max_score else None
        result["cursor"] = _meta(conn, "pipeline.cursor_ts")

        alert_threshold = _meta(conn, "detector.alert_threshold", (cfg.get("detector") or {}).get("alert_threshold"))
        recovery_threshold = _meta(conn, "detector.recovery_threshold", (cfg.get("detector") or {}).get("recovery_threshold"))
        result["thresholds"] = {
            "alert": None if alert_threshold is None else float(alert_threshold),
            "recovery": None if recovery_threshold is None else float(recovery_threshold),
        }

        # events joined with alert status
        events: list[dict[str, Any]] = []
        if "events" in tables:
            rows = conn.execute(
                """
                SELECT e.*, a.ok AS alert_ok, a.error AS alert_error
                FROM events e LEFT JOIN alerts a ON a.event_id = e.id
                ORDER BY e.id
                """
            ).fetchall()
            events = [dict(r) for r in rows]

        active = [e for e in events if e["state"] == "ACTIVE"]
        pending = [e for e in events if e["state"] == "PENDING"]
        if active:
            ev = active[-1]
            result["status"] = "active"
            result["active_event"] = {
                "event_id": int(ev["id"]),
                "onset_ts": ev["onset_ts"],
                "onset_label": _naive(ev["onset_ts"]).strftime("%a %H:%M"),
                "peak_kw": None if ev.get("peak_kw") is None else round(float(ev["peak_kw"]), 2),
                "expected_kw": None if ev.get("expected_kw") is None else round(float(ev["expected_kw"]), 2),
                "multiplier": None if ev.get("multiplier") is None else round(float(ev["multiplier"]), 1),
            }
        elif pending:
            result["status"] = "pending"
        else:
            result["status"] = "ok"

        result["events_table"] = _format_events_table(events, anchor)

        # ---- chart window: last `hours` of scored data (or raw readings if unscored)
        if max_score:
            min_score = conn.execute("SELECT MIN(ts) AS ts FROM scores").fetchone()["ts"]
            win_start = max(_naive(min_score), anchor - pd.Timedelta(hours=hours))
        else:
            win_start = anchor - pd.Timedelta(hours=hours)
        win_start = win_start.floor("min")
        win_start_s, anchor_s = ts_to_str(win_start), ts_to_str(anchor)

        rd = pd.read_sql_query(
            "SELECT ts, power_kw, interpolated FROM readings WHERE ts >= ? AND ts <= ? ORDER BY ts",
            conn, params=(win_start_s, anchor_s),
        )
        sc = pd.read_sql_query(
            "SELECT ts, actual_kw, expected_kw, spread_kw, score FROM scores WHERE ts >= ? AND ts <= ? ORDER BY ts",
            conn, params=(win_start_s, anchor_s),
        )
        grid = pd.date_range(win_start, anchor, freq="1min")
        if not rd.empty:
            rd = rd.assign(ts=pd.to_datetime(rd["ts"])).set_index("ts")
        if not sc.empty:
            sc = sc.assign(ts=pd.to_datetime(sc["ts"])).set_index("ts")
        actual = (
            pd.Series(pd.to_numeric(rd["power_kw"], errors="coerce").to_numpy(dtype="float64"), index=pd.DatetimeIndex(rd.index))
            if not rd.empty else pd.Series(dtype="float64")
        )
        actual = actual.reindex(grid)
        scores = sc.reindex(grid) if not sc.empty else pd.DataFrame(
            columns=["actual_kw", "expected_kw", "spread_kw", "score"], index=grid, dtype="float64"
        )
        present = pd.Series(actual.notna().to_numpy(), index=grid)
        gaps = _gap_runs(present)

        # events overlapping the chart window (for marker placement)
        win_events = [
            e for e in events
            if _naive(e["onset_ts"]) <= anchor and (e.get("resolved_ts") is None or _naive(e["resolved_ts"]) >= win_start)
        ]
        result["chart"] = {
            "index": grid,
            "actual": actual,
            "expected": scores["expected_kw"].astype("float64") if "expected_kw" in scores else pd.Series(dtype="float64"),
            "spread": scores["spread_kw"].astype("float64") if "spread_kw" in scores else pd.Series(dtype="float64"),
            "score": scores["score"].astype("float64") if "score" in scores else pd.Series(dtype="float64"),
            "gaps": gaps,
            "events": win_events,
            "window_start": str(win_start),
            "window_end": str(anchor),
            "alert_threshold": alert_threshold,
            "recovery_threshold": recovery_threshold,
        }

        # ---- data quality summary
        dq = None
        if "dq_summary" in tables:
            primary_home = int(_meta(conn, "primary_home", (cfg.get("data") or {}).get("primary_home", 0)) or 0)
            row = conn.execute("SELECT * FROM dq_summary WHERE home = ?", (primary_home,)).fetchone()
            if row is None:
                row = conn.execute("SELECT * FROM dq_summary ORDER BY home LIMIT 1").fetchone()
            if row is not None:
                payload = {}
                try:
                    payload = json.loads(row["payload"] or "{}")
                except ValueError:
                    payload = {}
                dq = {
                    "home": int(row["home"]),
                    "rows_1min": row["rows_1min"],
                    "valid_minutes": row["valid_minutes"],
                    "missing_minutes": row["missing_minutes"],
                    "coverage_pct": row["coverage_pct"],
                    "interpolated_minutes": row["interpolated_minutes"],
                    "longest_gap_minutes": row["longest_gap_minutes"],
                    "start": payload.get("start"),
                    "end": payload.get("end"),
                }
        result["data_quality"] = dq
        result["split"] = {k: (cfg.get("split") or {}).get(k) for k in ("fit_end", "tune_end")}
        return result
    finally:
        conn.close()


# ---------------------------------------------------------------- chart figure


def build_usage_figure(chart: Mapping[str, Any]):
    """Plotly figure: actual vs expected ± spread, gap bands, flagged event markers."""
    import plotly.graph_objects as go

    index: pd.DatetimeIndex = chart["index"]
    actual: pd.Series = chart["actual"]
    expected: pd.Series = chart["expected"]
    spread: pd.Series = chart["spread"]
    gaps = chart.get("gaps", [])
    events = chart.get("events", [])

    fig = go.Figure()

    # expected band (upper trace filled down to lower trace)
    if len(expected) and expected.notna().any():
        lower = expected - spread
        upper = expected + spread
        fig.add_trace(
            go.Scatter(
                x=index, y=lower, mode="lines", line=dict(width=0, color=PALETTE["accent"]),
                hoverinfo="skip", showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=index, y=upper, mode="lines", line=dict(width=0, color=PALETTE["accent"]),
                fill="tonexty", fillcolor=BAND_FILL, name="Expected ± spread", hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=index, y=expected, mode="lines", line=dict(color=PALETTE["accent"], width=1.8),
                name="Expected", hovertemplate="Expected %{y:.2f} kW<extra></extra>",
            )
        )

    # actual line (NaN breaks the line at missing minutes)
    if len(actual):
        fig.add_trace(
            go.Scatter(
                x=index, y=actual, mode="lines", connectgaps=False,
                line=dict(color=PALETTE["text"], width=1.1),
                name="Actual", hovertemplate="Actual %{y:.2f} kW<extra></extra>",
            )
        )

    # flagged event markers (restrained red), labelled with event id
    first = True
    for ev in events:
        peak_ts = _naive(ev.get("peak_ts") or ev["onset_ts"])
        peak_kw = ev.get("peak_kw")
        if peak_kw is None:
            continue
        mult = ev.get("multiplier")
        mult_txt = f" · {float(mult):.1f}× usual" if mult is not None else ""
        fig.add_trace(
            go.Scatter(
                x=[peak_ts], y=[float(peak_kw)], mode="markers+text",
                marker=dict(color=PALETTE["anomaly"], size=8, symbol="circle"),
                text=[f"Event #{int(ev['id'])}"], textposition="top center",
                textfont=dict(size=10, color=PALETTE["anomaly"]),
                name="Flagged surge", showlegend=first,
                hovertemplate=f"Event #{int(ev['id'])}<br>Peak %{{y:.2f}} kW{mult_txt}<extra></extra>",
            )
        )
        first = False

    # gap bands
    shapes = []
    for (g0, g1) in gaps:
        shapes.append(
            dict(
                type="rect", xref="x", yref="paper", x0=g0, x1=g1, y0=0, y1=1,
                fillcolor=PALETTE["gap"], opacity=0.16, line=dict(width=0), layer="below",
            )
        )

    fig.update_layout(
        height=340,
        margin=dict(l=8, r=8, t=34, b=8),
        paper_bgcolor=PALETTE["background"],
        plot_bgcolor=PALETTE["background"],
        font=dict(family=FONT_FAMILY, size=12, color=PALETTE["text"]),
        hovermode="x unified",
        shapes=shapes,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0,
                    font=dict(size=11, color=PALETTE["muted"]), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, tickformat="%d %b\n%H:%M", tickfont=dict(size=11, color=PALETTE["muted"]),
                   linecolor=PALETTE["grid"], zeroline=False),
        yaxis=dict(title=dict(text="Power (kW)", font=dict(size=11, color=PALETTE["muted"])),
                   gridcolor=PALETTE["grid"], zeroline=False, tickfont=dict(size=11, color=PALETTE["muted"])),
    )
    return fig


# ------------------------------------------------------------------ streamlit UI


def _render_streamlit() -> None:
    import streamlit as st

    cfg = load_config()
    db_path = resolve_db_path(cfg)
    dcfg = cfg.get("dashboard") or {}
    refresh = int(dcfg.get("refresh_seconds", 30))

    def render() -> None:
        data = load_dashboard_data(db_path, cfg)
        st.subheader("Energy surge monitor")
        st.caption(f"{data['building_label']} · {Path(data['db_path']).name}")
        if not data["has_data"]:
            st.info(data.get("message", "No data yet."))
            return

        if data["status"] == "active":
            ev = data["active_event"]
            mult = f" · {ev['multiplier']:.1f}× usual" if ev.get("multiplier") is not None else ""
            st.markdown(
                f"**Surge active** — started {ev['onset_label']} UTC, "
                f"peak {ev['peak_kw']:.2f} kW vs {ev['expected_kw']:.2f} kW expected{mult}"
            )
        elif data["status"] == "pending":
            st.markdown("**Possible surge** — waiting for the next reading to confirm.")
        else:
            st.markdown("**No active surge.**")

        th = data.get("thresholds") or {}
        bits = []
        if data.get("last_scored"):
            bits.append(f"data through {data['last_scored']} UTC")
        elif data.get("freshness"):
            bits.append(f"latest reading {data['freshness']} UTC · not scored yet")
        if th.get("alert") is not None:
            bits.append(f"alert threshold {th['alert']:.2f}")
        if th.get("recovery") is not None:
            bits.append(f"recovery {th['recovery']:.2f}")
        if bits:
            st.caption(" · ".join(bits))

        st.markdown("#### Usage — actual vs expected")
        fig = build_usage_figure(data["chart"])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        chart = data["chart"]
        gap_note = f" · {len(chart['gaps'])} gap band(s) shown in grey" if chart.get("gaps") else ""
        st.caption(f"Window: {chart['window_start'][:16]} → {chart['window_end'][:16]} UTC{gap_note}")

        st.markdown("#### Events & alerts")
        events_df = data["events_table"]
        if events_df is None or events_df.empty:
            st.caption("No surge events recorded yet.")
        else:
            st.dataframe(events_df, hide_index=True, width="stretch")

        st.markdown("#### Data quality")
        dq = data.get("data_quality")
        if not dq:
            st.caption("No data-quality summary in this database (run the ingest step).")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Coverage", f"{dq['coverage_pct']:.1f}%")
            c2.metric("Valid days", f"{dq['valid_minutes'] / 1440:.1f}")
            c3.metric("Interpolated min", f"{int(dq['interpolated_minutes'])}")
            c4.metric("Longest gap (min)", f"{int(dq['longest_gap_minutes'])}")
            split = data.get("split") or {}
            span = f"{dq['start'][:16]} → {dq['end'][:16]} UTC" if dq.get("start") and dq.get("end") else "unknown range"
            st.caption(
                f"REFIT House {dq['home']} · {span} · {int(dq['missing_minutes'])} missing minutes "
                f"· split: fit ≤ {split.get('fit_end')}, tune ≤ {split.get('tune_end')}, then holdout"
            )

    if refresh > 0:
        st.fragment(run_every=refresh)(render)()
    else:
        render()


def main() -> None:
    import streamlit as st

    # wide layout keeps the single-column content comfortable for the 10-column
    # events table and the usage chart on a normal laptop screen
    st.set_page_config(page_title="Energy surge monitor", layout="wide", initial_sidebar_state="collapsed")
    _render_streamlit()


if __name__ == "__main__":
    main()
