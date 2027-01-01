"""Normalised residual scoring, persistence triggering and threshold selection (M5).

Score
-----
    score[t] = (actual[t] - expected[t]) / spread[t]

* Negative scores can never trigger an alert (``detect_triggers`` requires score > 0).
* Missing readings (NaN actual) produce a NaN score, which breaks a run and never alerts.
* ``spread`` must be strictly positive wherever it is provided; a zero/negative spread is
  a configuration/fit error and raises ValueError (the profile guarantees a floor).

Triggers
--------
A *trigger* is the first timestamp at which ``persistence`` consecutive 1-minute readings
all have ``score >= threshold`` (and > 0). One sustained run of high scores produces
exactly one trigger, at the confirmation reading. A NaN reading breaks the run.
Inputs must sit on a strict 1-minute grid (the tracked REFIT grid already does).

Evaluation matching (used by threshold tuning here and by M11)
---------------------------------------------------------------
An injected event with window [onset, end] is *detected* if a trigger falls in
[onset, min(onset + detection_window, end)]. A trigger that overlaps no event window
(onset <= t <= end) is a *false alarm*.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from energy_anomaly import alerts as alerts_mod
from energy_anomaly.config import load_config, resolve_path
from energy_anomaly.store import get_meta, set_meta, ts_to_str, utc_now_iso

DEFAULT_PERSISTENCE = 2
DEFAULT_WINDOW_MINUTES = 5
LAST_PROCESSED_KEY = "events.last_processed_ts"


# ----------------------------------------------------------------------- scoring


def compute_scores(actual: pd.Series, expected: pd.Series, spread: pd.Series) -> pd.Series:
    """Return the normalised residual score series aligned to ``actual.index``."""
    if not isinstance(actual, pd.Series):
        raise TypeError("actual must be a pandas Series")
    idx = actual.index
    a = actual.astype("float64")
    e = pd.Series(expected, index=expected.index).reindex(idx).astype("float64") if isinstance(expected, pd.Series) else pd.Series(expected, index=idx, dtype="float64")
    s = pd.Series(spread, index=spread.index).reindex(idx).astype("float64") if isinstance(spread, pd.Series) else pd.Series(spread, index=idx, dtype="float64")

    if (s.notna() & (s <= 0)).any():
        bad = int((s.notna() & (s <= 0)).sum())
        raise ValueError(f"spread must be strictly positive ({bad} non-positive values)")

    out = (a - e) / s
    out = out.where(a.notna() & e.notna() & s.notna())
    out.name = "score"
    return out


def _check_grid(index: pd.DatetimeIndex) -> None:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        raise ValueError("scores index must be naive UTC")
    if not idx.is_monotonic_increasing:
        raise ValueError("scores index must be sorted ascending")
    if idx.has_duplicates:
        raise ValueError("scores index has duplicate timestamps")
    if len(idx) > 1:
        step = idx[1] - idx[0]
        if step != pd.Timedelta(minutes=1):
            raise ValueError("scores must be on a strict 1-minute grid")
        if not ((idx[1:] - idx[:-1]) == pd.Timedelta(minutes=1)).all():
            raise ValueError("scores must be on a strict 1-minute grid")


def detect_triggers(
    scores: pd.Series,
    threshold: float,
    persistence: int = DEFAULT_PERSISTENCE,
) -> pd.Series:
    """Boolean series, True at the confirmation reading of each high-score run.

    Only the first timestamp of each run (the ``persistence``-th consecutive reading above
    the threshold) is True, so one sustained run yields exactly one trigger.
    Scores <= 0 never count, even when ``threshold`` is zero or negative.
    """
    if persistence < 1:
        raise ValueError("persistence must be >= 1")
    _check_grid(pd.DatetimeIndex(scores.index))
    arr = scores.to_numpy(dtype="float64")
    n = arr.size
    above = np.isfinite(arr) & (arr > 0) & (arr >= float(threshold))

    confirmed = np.ones(n, dtype=bool)
    for k in range(persistence):
        shifted = np.zeros(n, dtype=bool)
        if k == 0:
            shifted = above
        elif k < n:
            shifted[k:] = above[:-k]
        confirmed &= shifted
    prev = np.zeros(n, dtype=bool)
    if n > 1:
        prev[1:] = confirmed[:-1]
    trig = confirmed & ~prev
    return pd.Series(trig, index=scores.index, name="trigger")


def trigger_times(
    scores: pd.Series,
    threshold: float,
    persistence: int = DEFAULT_PERSISTENCE,
) -> pd.DatetimeIndex:
    """Timestamps at which confirmed triggers fire."""
    mask = detect_triggers(scores, threshold, persistence)
    return pd.DatetimeIndex(mask.index[mask.to_numpy()])


# ---------------------------------------------------------------------- matching


def evaluate_triggers(
    triggers: pd.DatetimeIndex | Sequence[Any],
    events: pd.DataFrame,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
) -> dict[str, Any]:
    """Match triggers against injected event windows.

    ``events`` needs columns ``onset_ts`` and ``end_ts`` (inclusive minute of the event).
    Returns counts, recall, false alarms and detection delays (minutes from onset).
    """
    trig = pd.DatetimeIndex(pd.to_datetime(pd.Series(triggers, dtype="object"))).sort_values()
    trig = trig.unique()
    n_events = int(len(events))
    if n_events:
        onsets = pd.DatetimeIndex(pd.to_datetime(events["onset_ts"]))
        ends = pd.DatetimeIndex(pd.to_datetime(events["end_ts"]))
    else:
        onsets = pd.DatetimeIndex([])
        ends = pd.DatetimeIndex([])

    window = pd.Timedelta(minutes=int(window_minutes))
    delays: list[float] = []
    detected_flags: list[bool] = []
    for i in range(n_events):
        onset = onsets[i]
        end = ends[i]
        latest = min(onset + window, end)
        cand = trig[(trig >= onset) & (trig <= latest)]
        if len(cand):
            detected_flags.append(True)
            delays.append((cand[0] - onset).total_seconds() / 60.0)
        else:
            detected_flags.append(False)

    # false alarms: triggers overlapping no event window [onset, end]
    fa = 0
    if len(trig):
        if n_events == 0:
            fa = int(len(trig))
        else:
            for t in trig:
                overlaps = bool(np.any((onsets <= t) & (t <= ends)))
                if not overlaps:
                    fa += 1

    detected = int(sum(detected_flags))
    return {
        "n_events": n_events,
        "detected": detected,
        "recall": (detected / n_events) if n_events else None,
        "false_alarms": int(fa),
        "triggers_total": int(len(trig)),
        "delays_min": delays,
        "median_delay_min": float(np.median(delays)) if delays else None,
    }


# ---------------------------------------------------------------------- tuning


def default_candidate_thresholds(scores: pd.Series) -> np.ndarray:
    """Reasonable positive threshold grid built from the score distribution."""
    arr = scores.to_numpy(dtype="float64")
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return np.array([1.0, 5.0, 10.0], dtype="float64")
    qs = np.quantile(arr, np.linspace(0.50, 0.9995, 250))
    ints = np.arange(0.5, 30.01, 0.5)
    above_max = np.array([float(arr.max()) * 1.05, float(arr.max()) + 1.0])
    grid = np.concatenate([qs, ints, above_max])
    grid = np.round(grid.astype("float64"), 6)
    return np.unique(grid[grid > 0])


def tune_threshold(
    scores_with_events: pd.Series,
    events: pd.DataFrame,
    slice_days: float,
    target_false_alarms_per_day: float = 1.0,
    persistence: int = DEFAULT_PERSISTENCE,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
    candidates: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Grid-search the alert threshold on the tune slice.

    Selection rule: among thresholds whose false alarms/day <= target, maximise event
    recall; break ties by fewer false alarms, then by the higher (more conservative)
    threshold. If the budget is unreachable the closest point (lowest FA/day, then highest
    recall) is returned with ``budget_met=False``.

    ``slice_days`` is the number of calendar days in the evaluated slice.
    """
    if slice_days <= 0:
        raise ValueError("slice_days must be positive")
    cand = np.asarray(list(candidates) if candidates is not None else default_candidate_thresholds(scores_with_events), dtype="float64")
    cand = np.unique(cand)

    rows: list[dict[str, Any]] = []
    for t in cand:
        trig = trigger_times(scores_with_events, float(t), persistence=persistence)
        res = evaluate_triggers(trig, events, window_minutes=window_minutes)
        fa_per_day = res["false_alarms"] / float(slice_days)
        rows.append(
            {
                "threshold": float(t),
                "recall": res["recall"],
                "detected": res["detected"],
                "n_events": res["n_events"],
                "false_alarms": res["false_alarms"],
                "fa_per_day": float(fa_per_day),
                "triggers_total": res["triggers_total"],
                "median_delay_min": res["median_delay_min"],
            }
        )

    eps = 1e-9
    feasible = [r for r in rows if r["fa_per_day"] <= float(target_false_alarms_per_day) + eps]
    if feasible:
        selected = max(
            feasible,
            key=lambda r: (r["recall"] if r["recall"] is not None else -1.0, -r["fa_per_day"], r["threshold"]),
        )
        budget_met = True
    else:
        selected = min(
            rows,
            key=lambda r: (r["fa_per_day"], -(r["recall"] if r["recall"] is not None else -1.0)),
        )
        budget_met = False

    return {
        "selected": selected,
        "budget_met": budget_met,
        "target_false_alarms_per_day": float(target_false_alarms_per_day),
        "slice_days": float(slice_days),
        "persistence": int(persistence),
        "window_minutes": int(window_minutes),
        "candidates": rows,
    }


# ------------------------------------------------------ event state machine (M6)


def _finite(value: Any) -> bool:
    return value is not None and bool(np.isfinite(float(value)))


class EventEngine:
    """SQLite-backed surge event state machine.

        IDLE --score >= T_alert--> PENDING --next reading >= T_alert--> ACTIVE (one alert)
          ^                            |
          +------ reading < T_alert <--+   (silent: PENDING row deleted)
                                                                       |
        (new reading can start a new event) <-- RESOLVED <-- score < T_recover

    * PENDING counts consecutive alert-level readings in ``events.hits``; it is confirmed
      when ``hits >= persistence`` (default 2). Only ACTIVE creates an alert row.
    * While ACTIVE, no further alerts are created; the peak reading is tracked. A finite
      reading below ``recovery_threshold`` resolves the event and re-arms the machine.
    * A missing reading (NaN score) breaks a PENDING run (cancels it) and, while ACTIVE, is
      ignored (the event stays open until a valid low reading is seen).
    * Every state change is written in one SQLite transaction; a restarted process resumes
      from the open event row and ``meta['events.last_processed_ts']``. Reprocessing an
      already-processed timestamp (or anything older) is a no-op ("skipped").
    * Alert rows are inserted with ``ok = 0`` and the full payload + chart path; Telegram
      delivery (M7) updates ``ok``/``error`` later.
    * **Cooldown (M18):** after a RESOLVED event, new alert-level readings within
      ``cooldown_minutes`` of its ``resolved_ts`` are suppressed (action
      ``cooldown_suppressed``; no PENDING/ACTIVE event is created). Persisted implicitly by
      the RESOLVED row in ``events``, so it survives restarts. 0 disables.
    * **Resolution notice (M18):** when ``notify_resolution`` is true, resolving an event
      also inserts one ``alerts`` row with ``kind = 'resolution'`` and returns its id as
      ``alert_id`` (inserted once; UNIQUE(event_id, kind) guards duplicates).
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        alert_threshold: float,
        recovery_threshold: float,
        *,
        persistence: int = DEFAULT_PERSISTENCE,
        cooldown_minutes: float = 10.0,
        notify_resolution: bool = False,
        dashboard_url: str = "http://localhost:8501",
        advice_line: str | None = None,
        channel: str = "telegram",
        chart_dir: str | Path = "artifacts/charts",
        chart_lookback_minutes: int = 30,
        make_chart: bool = True,
    ) -> None:
        self.conn = conn
        self.alert_threshold = float(alert_threshold)
        self.recovery_threshold = float(recovery_threshold)
        if self.alert_threshold <= 0:
            raise ValueError("alert_threshold must be > 0")
        if self.recovery_threshold <= 0:
            raise ValueError("recovery_threshold must be > 0")
        if self.recovery_threshold >= self.alert_threshold:
            raise ValueError("recovery_threshold must be < alert_threshold (hysteresis)")
        if int(persistence) < 1:
            raise ValueError("persistence must be >= 1")
        if float(cooldown_minutes) < 0:
            raise ValueError("cooldown_minutes must be >= 0")
        self.persistence = int(persistence)
        self.cooldown_minutes = float(cooldown_minutes)
        self.notify_resolution = bool(notify_resolution)
        self.dashboard_url = dashboard_url
        self.advice_line = advice_line or alerts_mod.DEFAULT_ADVICE
        self.channel = channel
        self.chart_dir = Path(chart_dir)
        self.chart_lookback_minutes = int(chart_lookback_minutes)
        self.make_chart = bool(make_chart)

    @classmethod
    def from_config(cls, conn: sqlite3.Connection, cfg: Mapping[str, Any] | None = None) -> "EventEngine":
        cfg = cfg or load_config()
        alert = get_meta(conn, "detector.alert_threshold", cfg["detector"].get("alert_threshold"))
        recovery = get_meta(conn, "detector.recovery_threshold", cfg["detector"].get("recovery_threshold"))
        if alert is None or recovery is None:
            raise RuntimeError("detector thresholds missing: run scripts/tune_threshold.py first")
        a = cfg["alerting"]
        return cls(
            conn,
            float(alert),
            float(recovery),
            persistence=int(cfg["detector"]["persistence_readings"]),
            cooldown_minutes=float(cfg["detector"].get("cooldown_minutes", 10.0)),
            notify_resolution=bool(a.get("notify_resolution", False)),
            dashboard_url=str(a.get("dashboard_url", "http://localhost:8501")),
            advice_line=a.get("advice_line"),
            channel=str(a.get("channel", "telegram")),
            chart_dir=resolve_path(a.get("chart_dir", "artifacts/charts")),
            chart_lookback_minutes=int(a.get("chart_lookback_minutes", 30)),
        )

    # -- queries -------------------------------------------------------------
    def open_event(self) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM events WHERE state IN ('PENDING', 'ACTIVE') LIMIT 1"
        ).fetchone()

    # -- internals -----------------------------------------------------------
    def _insert_event(
        self,
        state: str,
        hits: int,
        onset: pd.Timestamp,
        reading_ts: pd.Timestamp,
        actual_kw: float,
        expected_kw: float,
        score: float,
        now: str,
    ) -> int:
        mult = alerts_mod.multiplier_of(actual_kw, expected_kw)
        cur = self.conn.execute(
            """
            INSERT INTO events(onset_ts, state, hits, peak_ts, peak_kw, expected_kw, score,
                               multiplier, created_at, updated_at)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_to_str(onset),
                state,
                int(hits),
                ts_to_str(reading_ts),
                float(actual_kw),
                float(expected_kw),
                float(score),
                mult,
                now,
                now,
            ),
        )
        return int(cur.lastrowid)

    def _update_peak(
        self,
        event_id: int,
        hits: int,
        reading_ts: pd.Timestamp,
        actual_kw: float,
        expected_kw: float,
        score: float,
        now: str,
        new_state: str | None = None,
    ) -> None:
        mult = alerts_mod.multiplier_of(actual_kw, expected_kw)
        if new_state is None:
            self.conn.execute(
                """
                UPDATE events SET hits = ?, peak_ts = ?, peak_kw = ?, expected_kw = ?,
                                  score = ?, multiplier = ?, updated_at = ?
                WHERE id = ?
                """,
                (int(hits), ts_to_str(reading_ts), float(actual_kw), float(expected_kw), float(score), mult, now, event_id),
            )
        else:
            self.conn.execute(
                """
                UPDATE events SET state = ?, hits = ?, peak_ts = ?, peak_kw = ?,
                                  expected_kw = ?, score = ?, multiplier = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_state, int(hits), ts_to_str(reading_ts), float(actual_kw), float(expected_kw), float(score), mult, now, event_id),
            )

    def _chart_frame(
        self,
        reading_ts: pd.Timestamp,
        actual_kw: float,
        expected_kw: float,
        spread_kw: float,
        score: float,
    ) -> pd.DataFrame:
        start = reading_ts - pd.Timedelta(minutes=self.chart_lookback_minutes)
        rows = self.conn.execute(
            """
            SELECT r.ts AS ts, r.power_kw AS actual_kw, s.expected_kw AS expected_kw,
                   s.spread_kw AS spread_kw, s.score AS score
            FROM readings r LEFT JOIN scores s ON s.ts = r.ts
            WHERE r.ts >= ? AND r.ts <= ?
            ORDER BY r.ts
            """,
            (ts_to_str(start), ts_to_str(reading_ts)),
        ).fetchall()
        df = pd.DataFrame([dict(r) for r in rows])
        if df.empty:
            df = pd.DataFrame(columns=["ts", "actual_kw", "expected_kw", "spread_kw", "score"])
        df["ts"] = pd.to_datetime(df["ts"])
        df = df.set_index("ts").sort_index()
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        # make sure the confirmation reading is present even if the caller has not yet
        # written it to the readings/scores tables
        df.loc[reading_ts, ["actual_kw", "expected_kw", "spread_kw", "score"]] = [
            float(actual_kw),
            float(expected_kw),
            float(spread_kw),
            float(score),
        ]
        return df

    def _create_alert(
        self,
        event_id: int,
        onset: pd.Timestamp,
        reading_ts: pd.Timestamp,
        actual_kw: float,
        expected_kw: float,
        spread_kw: float,
        score: float,
        now: str,
    ) -> tuple[int, dict[str, Any]]:
        payload = alerts_mod.build_event_payload(
            event_id=event_id,
            onset_ts=onset,
            ts=reading_ts,
            actual_kw=actual_kw,
            expected_kw=expected_kw,
            spread_kw=spread_kw,
            score=score,
            advice_line=self.advice_line,
            dashboard_url=self.dashboard_url,
            chart_path=None,
        )
        chart_path: str | None = None
        chart_error: str | None = None
        if self.make_chart:
            try:
                frame = self._chart_frame(reading_ts, actual_kw, expected_kw, spread_kw, score)
                out = self.chart_dir / f"event_{event_id}.png"
                chart_path = str(alerts_mod.render_chart_snapshot(frame, payload, out))
                payload["chart_path"] = chart_path
            except Exception as exc:  # a plotting failure must not lose the alert
                chart_error = f"{type(exc).__name__}: {exc}"
                payload["chart_error"] = chart_error
        payload["text"] = alerts_mod.format_event_message(payload)
        cur = self.conn.execute(
            "INSERT INTO alerts(event_id, kind, created_at, channel, ok, payload) VALUES(?, 'activation', ?, ?, 0, ?)",
            (event_id, now, self.channel, json.dumps(payload)),
        )
        return int(cur.lastrowid), payload

    def _create_resolution_notice(
        self,
        event_row: sqlite3.Row,
        resolved_ts: pd.Timestamp,
        now: str,
    ) -> int:
        """Insert the optional one-per-event 'surge ended' alert row (kind=resolution)."""
        payload = alerts_mod.build_resolution_payload(
            event_id=int(event_row["id"]),
            onset_ts=event_row["onset_ts"],
            resolved_ts=resolved_ts,
            peak_kw=event_row["peak_kw"],
            peak_ts=event_row["peak_ts"],
            expected_kw=event_row["expected_kw"],
            score=event_row["score"],
            multiplier=event_row["multiplier"],
            dashboard_url=self.dashboard_url,
        )
        payload["text"] = alerts_mod.format_resolution_message(payload)
        cur = self.conn.execute(
            "INSERT INTO alerts(event_id, kind, created_at, channel, ok, payload) VALUES(?, 'resolution', ?, ?, 0, ?)",
            (int(event_row["id"]), now, self.channel, json.dumps(payload)),
        )
        return int(cur.lastrowid)

    # -- main entry point ----------------------------------------------------
    def process(
        self,
        ts: Any,
        actual_kw: float,
        expected_kw: float,
        spread_kw: float,
        score: float,
    ) -> dict[str, Any]:
        """Advance the state machine by one 1-minute reading; returns what happened."""
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        ts_s = ts_to_str(t)
        score_f = float(score) if _finite(score) else float("nan")
        alert_hit = bool(_finite(score_f) and score_f > 0 and score_f >= self.alert_threshold)
        recovered = bool(_finite(score_f) and score_f < self.recovery_threshold)
        now = utc_now_iso()

        with self.conn:
            last = get_meta(self.conn, LAST_PROCESSED_KEY)
            open_ev = self.open_event()
            current_state = open_ev["state"] if open_ev is not None else None
            current_id = int(open_ev["id"]) if open_ev is not None else None

            if last is not None and ts_s <= str(last):
                return {
                    "ts": ts_s,
                    "action": "skipped",
                    "state": current_state,
                    "event_id": current_id,
                    "alert_id": None,
                }

            action: str
            event_id: int | None = current_id
            alert_id: int | None = None
            state_after: str | None = current_state

            if open_ev is None:
                suppressed = False
                if alert_hit and self.cooldown_minutes > 0:
                    last_res = self.conn.execute(
                        "SELECT resolved_ts FROM events WHERE state = 'RESOLVED' AND resolved_ts IS NOT NULL "
                        "ORDER BY resolved_ts DESC, id DESC LIMIT 1"
                    ).fetchone()
                    if last_res is not None:
                        try:
                            delta_min = (t - pd.Timestamp(last_res["resolved_ts"])).total_seconds() / 60.0
                        except (TypeError, ValueError):
                            delta_min = None
                        if delta_min is not None and 0 <= delta_min < self.cooldown_minutes:
                            suppressed = True
                if alert_hit and not suppressed:
                    if self.persistence <= 1:
                        event_id = self._insert_event("ACTIVE", 1, t, t, actual_kw, expected_kw, score_f, now)
                        alert_id, _ = self._create_alert(event_id, t, t, actual_kw, expected_kw, spread_kw, score_f, now)
                        action, state_after = "activated", "ACTIVE"
                    else:
                        event_id = self._insert_event("PENDING", 1, t, t, actual_kw, expected_kw, score_f, now)
                        action, state_after = "pending", "PENDING"
                elif suppressed:
                    action, state_after, event_id = "cooldown_suppressed", None, None
                else:
                    action, state_after = "none", None
            elif open_ev["state"] == "PENDING":
                eid = int(open_ev["id"])
                if alert_hit:
                    hits = int(open_ev["hits"]) + 1
                    if hits >= self.persistence:
                        if open_ev["score"] is None or score_f > float(open_ev["score"]):
                            self._update_peak(eid, hits, t, actual_kw, expected_kw, score_f, now, new_state="ACTIVE")
                        else:
                            self.conn.execute(
                                "UPDATE events SET state = 'ACTIVE', hits = ?, updated_at = ? WHERE id = ?",
                                (hits, now, eid),
                            )
                        alert_id, _ = self._create_alert(
                            eid, pd.Timestamp(open_ev["onset_ts"]), t, actual_kw, expected_kw, spread_kw, score_f, now
                        )
                        action, state_after, event_id = "activated", "ACTIVE", eid
                    else:
                        if open_ev["score"] is None or score_f > float(open_ev["score"]):
                            self._update_peak(eid, hits, t, actual_kw, expected_kw, score_f, now)
                        else:
                            self.conn.execute(
                                "UPDATE events SET hits = ?, updated_at = ? WHERE id = ?", (hits, now, eid)
                            )
                        action, state_after, event_id = "pending_hit", "PENDING", eid
                else:
                    self.conn.execute("DELETE FROM events WHERE id = ?", (eid,))
                    action, state_after, event_id = "cancelled_pending", None, None
            else:  # ACTIVE
                eid = int(open_ev["id"])
                if recovered:
                    self.conn.execute(
                        "UPDATE events SET state = 'RESOLVED', resolved_ts = ?, updated_at = ? WHERE id = ?",
                        (ts_s, now, eid),
                    )
                    action, state_after, event_id = "resolved", None, eid
                    if self.notify_resolution:
                        alert_id = self._create_resolution_notice(open_ev, t, now)
                else:
                    if _finite(score_f) and (open_ev["score"] is None or score_f > float(open_ev["score"])):
                        self._update_peak(eid, int(open_ev["hits"]), t, actual_kw, expected_kw, score_f, now)
                    else:
                        self.conn.execute("UPDATE events SET updated_at = ? WHERE id = ?", (now, eid))
                    action, state_after, event_id = "active", "ACTIVE", eid

            set_meta(self.conn, LAST_PROCESSED_KEY, ts_s)

        return {
            "ts": ts_s,
            "action": action,
            "state": state_after,
            "event_id": event_id,
            "alert_id": alert_id,
        }
