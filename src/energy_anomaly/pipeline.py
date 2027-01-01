"""Minute pipeline: score new readings, advance events, deliver alerts (M8).

The same ``Pipeline.run_once`` code path serves live operation and replay:

    readings (SQLite) --ts <= clock.now()--> expected model -> score
        -> EventEngine.process -> (if activated) deliver_alert -> advance cursor

State lives in SQLite:
    * ``meta['pipeline.cursor_ts']``       last processed reading timestamp
    * ``meta['pipeline.history_start']``   cold-start anchor (first reading of the series)
    * ``meta['events.last_processed_ts']`` event-machine replay guard (EventEngine)

Crash safety
------------
Per reading: score upsert -> EventEngine.process (event + alert row + last_processed_ts)
-> deliver_alert -> advance ``pipeline.cursor_ts``. If the process dies at any point, the
next ``run_once`` first re-handles alerts that exist with ``ok=0 AND error IS NULL``
(created but never attempted), then reprocesses from the cursor: score upserts are
idempotent, ``EventEngine.process`` returns ``skipped`` for the already-processed
timestamp, and the cursor moves on. Result: no duplicate alerts and no lost alerts.

Clocks
------
``LiveClock``   wall-clock UTC now (for a live meter feed).
``ReplayClock`` injected simulated minute, advanced by the replay script/tests.
``FixedClock``  single timestamp (CLI ``--now`` / tests).
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np
import pandas as pd

from energy_anomaly import alerts as alerts_mod
from energy_anomaly.config import load_config, resolve_path
from energy_anomaly.detector import EventEngine, compute_scores
from energy_anomaly.features import SeasonalProfile
from energy_anomaly.store import (
    connect,
    get_meta,
    init_db,
    set_meta,
    ts_to_str,
    upsert_scores,
)

logger = logging.getLogger(__name__)

CURSOR_KEY = "pipeline.cursor_ts"
HISTORY_START_KEY = "pipeline.history_start"
THRESHOLD_META_KEYS = (
    "detector.alert_threshold",
    "detector.recovery_threshold",
    "detector.tuned_at",
    "detector.provisional",
    "detector.tuning",
    "evaluation.target_false_alarms_per_day",
)


def _naive_utc(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


# ----------------------------------------------------------------------- clocks


class Clock(Protocol):
    def now(self) -> pd.Timestamp: ...


class LiveClock:
    """Wall-clock UTC (naive), truncated to the minute."""

    def now(self) -> pd.Timestamp:
        t = pd.Timestamp.now(tz="UTC").tz_convert("UTC").tz_localize(None)
        return t.floor("min")


class ReplayClock:
    """Injected simulated clock stepped by the replay runner or tests."""

    def __init__(self, start: Any, end: Any | None = None) -> None:
        self.start = _naive_utc(start)
        self.current = self.start
        self.end = _naive_utc(end) if end is not None else None

    def now(self) -> pd.Timestamp:
        return self.current

    def advance(self, minutes: int = 1) -> pd.Timestamp:
        self.current = self.current + pd.Timedelta(minutes=int(minutes))
        return self.current

    def at_end(self) -> bool:
        return self.end is not None and self.current > self.end


class FixedClock:
    """Always returns the same timestamp."""

    def __init__(self, ts: Any) -> None:
        self._ts = _naive_utc(ts)

    def now(self) -> pd.Timestamp:
        return self._ts


# ---------------------------------------------------------------- model loading


class _StubModelProtocol(Protocol):
    model_version: str

    def predict(self, index: pd.DatetimeIndex) -> pd.DataFrame: ...


def load_expected_model(cfg: Mapping[str, Any] | None = None) -> Any:
    """Load the configured expected-usage model.

    M8 supports the seasonal-profile artifact; M12 adds the gradient-boosted model.
    The returned object must have ``model_version`` and ``predict(index) ->
    DataFrame(expected_kw, spread_kw)``.
    """
    cfg = cfg or load_config()
    mtype = str((cfg.get("pipeline") or {}).get("model", "seasonal_profile"))
    if mtype == "seasonal_profile":
        path = resolve_path(cfg["profile"]["artifact_path"])
        if not Path(path).exists():
            raise FileNotFoundError(
                f"profile artifact missing at {path}; run scripts/fit_profile.py first"
            )
        return SeasonalProfile.load(path)
    if mtype == "gradient_boosting":
        from energy_anomaly.model import load_gradient_boost_model

        path = resolve_path((cfg.get("model") or {}).get("artifact_path", "artifacts/gbm_model.joblib"))
        return load_gradient_boost_model(path)
    raise ValueError(f"unknown pipeline.model: {mtype!r}")


# --------------------------------------------------------------------- pipeline


class Pipeline:
    """One-minute scorer/event/alert pipeline over the SQLite readings buffer."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        cfg: Mapping[str, Any] | None = None,
        *,
        clock: Clock | None = None,
        model: Any | None = None,
        engine: EventEngine | None = None,
        dry_run: bool | None = None,
        credentials: Any = None,
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.conn = conn
        self.cfg = cfg or load_config()
        self.clock: Clock = clock or LiveClock()
        self.model = model if model is not None else load_expected_model(self.cfg)
        self.engine = engine if engine is not None else EventEngine.from_config(conn, self.cfg)
        # None means "use cfg.alerting.dry_run" (resolved by deliver_alert)
        self.dry_run = dry_run
        self.credentials = credentials
        self.session = session
        self.sleep = sleep
        pcfg = self.cfg.get("pipeline") or {}
        self.batch_limit = int(pcfg.get("batch_limit", 5000))
        self.auto_deliver = bool(pcfg.get("auto_deliver", True))
        mh = self.cfg.get("min_history") or {}
        self.cold_start_days = int(mh.get("cold_start_days", 7))

    # -- helpers -------------------------------------------------------------
    def _history_start(self) -> pd.Timestamp | None:
        stored = get_meta(self.conn, HISTORY_START_KEY)
        if stored:
            return _naive_utc(stored)
        cfg_start = (self.cfg.get("pipeline") or {}).get("history_start")
        row = self.conn.execute("SELECT MIN(ts) AS ts FROM readings").fetchone()
        anchor = cfg_start or (row["ts"] if row is not None else None)
        if not anchor:
            return None
        ts = _naive_utc(anchor)
        with self.conn:
            set_meta(self.conn, HISTORY_START_KEY, ts_to_str(ts))
        return ts

    def _deliver(self, alert_id: int) -> dict[str, Any]:
        return alerts_mod.deliver_alert(
            self.conn,
            alert_id,
            self.cfg,
            credentials=self.credentials,
            dry_run=self.dry_run,
            session=self.session,
            sleep=self.sleep,
        )

    # -- main entry point ----------------------------------------------------
    def run_once(self, now: Any | None = None) -> dict[str, Any]:
        """Process all unprocessed readings with ``ts <= clock.now()`` (or ``now``)."""
        now_ts = _naive_utc(now) if now is not None else _naive_utc(self.clock.now())
        now_s = ts_to_str(now_ts)
        stats: dict[str, Any] = {
            "now": now_s,
            "candidates": 0,
            "processed": 0,
            "scored": 0,
            "warmup_skipped": 0,
            "action_counts": {},
            "alerts_created": 0,
            "pending_delivered": [],
            "deliveries": [],
            "cursor_before": get_meta(self.conn, CURSOR_KEY),
            "cursor_after": None,
        }

        # 1. crash recovery: alerts created but never attempted
        pending = self.conn.execute(
            "SELECT id FROM alerts WHERE ok = 0 AND error IS NULL ORDER BY id"
        ).fetchall()
        for row in pending:
            res = self._deliver(int(row["id"]))
            stats["pending_delivered"].append(
                {k: res.get(k) for k in ("alert_id", "event_id", "status", "ok", "message_id", "error")}
            )

        # 2. candidates: readings after cursor and at/before now
        cursor = stats["cursor_before"]
        sql = "SELECT ts, power_kw FROM readings WHERE ts <= ?"
        params: list[Any] = [now_s]
        if cursor:
            sql += " AND ts > ?"
            params.append(str(cursor))
        sql += " ORDER BY ts LIMIT ?"
        params.append(self.batch_limit)
        rows = self.conn.execute(sql, params).fetchall()
        stats["candidates"] = len(rows)
        if not rows:
            stats["cursor_after"] = cursor
            return stats

        idx = pd.DatetimeIndex(pd.to_datetime([r["ts"] for r in rows]))
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        actual = pd.Series(
            np.asarray([r["power_kw"] for r in rows], dtype="float64"), index=idx, name="actual_kw"
        )
        if getattr(self.model, "requires_history", False):
            # GBM-style model: build lag/rolling features from the stored readings window
            lookback = int(getattr(self.model, "lookback_minutes", 90))
            hist_start = ts_to_str(idx.min() - pd.Timedelta(minutes=lookback))
            hist_rows = self.conn.execute(
                "SELECT ts, power_kw FROM readings WHERE ts >= ? AND ts <= ? ORDER BY ts",
                (hist_start, ts_to_str(idx.max())),
            ).fetchall()
            hist_idx = pd.DatetimeIndex(pd.to_datetime([r["ts"] for r in hist_rows]))
            if hist_idx.tz is not None:
                hist_idx = hist_idx.tz_convert("UTC").tz_localize(None)
            hist_series = pd.Series(
                np.asarray([r["power_kw"] for r in hist_rows], dtype="float64"),
                index=hist_idx,
                name="actual_kw",
            )
            pred = self.model.predict(hist_series).reindex(idx)
            if pred.isna().any().any():
                raise RuntimeError("expected model could not produce predictions for all candidate timestamps")
        else:
            pred = self.model.predict(idx)
        expected = pd.Series(pred["expected_kw"].to_numpy(dtype="float64"), index=idx)
        spread = pd.Series(pred["spread_kw"].to_numpy(dtype="float64"), index=idx)
        scores = compute_scores(actual, expected, spread)
        model_version = str(getattr(self.model, "model_version", "unknown"))

        history_start = self._history_start()
        warmup_end = (
            history_start + pd.Timedelta(days=self.cold_start_days) if history_start is not None else None
        )

        # 3. process chronological, advancing the cursor after each minute
        for i in range(len(rows)):
            ts = idx[i]
            ts_s = ts_to_str(ts)

            if warmup_end is not None and ts < warmup_end:
                stats["warmup_skipped"] += 1
            else:
                a = float(actual.iloc[i])
                e = float(expected.iloc[i])
                s = float(spread.iloc[i])
                sc = float(scores.iloc[i])
                frame = pd.DataFrame(
                    {"actual_kw": [a], "expected_kw": [e], "spread_kw": [s], "score": [sc]},
                    index=pd.DatetimeIndex([ts]),
                )
                upsert_scores(self.conn, frame, model_version=model_version)

                res = self.engine.process(ts, a, e, s, sc)
                action = str(res["action"])
                stats["action_counts"][action] = stats["action_counts"].get(action, 0) + 1
                if action in ("activated", "resolved") and res.get("alert_id") is not None:
                    # activation alert, or optional resolution notice when notify_resolution=true
                    stats["alerts_created"] += 1
                    if self.auto_deliver:
                        dres = self._deliver(int(res["alert_id"]))
                        stats["deliveries"].append(
                            {
                                k: dres.get(k)
                                for k in ("alert_id", "event_id", "status", "ok", "message_id", "error")
                            }
                        )
                stats["scored"] += 1

            with self.conn:
                set_meta(self.conn, CURSOR_KEY, ts_s)
            stats["processed"] += 1

        stats["cursor_after"] = get_meta(self.conn, CURSOR_KEY)
        return stats


def run_once(
    conn: sqlite3.Connection,
    cfg: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper: build a Pipeline and run one pass."""
    return Pipeline(conn, cfg, **kwargs).run_once()


# --------------------------------------------------------------- replay setup


def prepare_replay_db(
    db_path: str | Path,
    cfg: Mapping[str, Any] | None = None,
    window_start: Any | None = None,
    source_db: str | Path | None = None,
) -> dict[str, Any]:
    """Rebuild a clean replay DB from the tracked 1-min dataset.

    * deletes any existing DB at ``db_path`` (+ WAL/SHM files);
    * ingests the primary home readings + DQ summary (``ingest_from_config``);
    * copies detector thresholds/tuning meta from the main DB (must be tuned);
    * sets ``pipeline.history_start`` to the first reading and, if ``window_start`` is
      given, sets ``pipeline.cursor_ts`` to one minute before the replay window so that
      only the window is processed.
    """
    from energy_anomaly.store import ingest_from_config

    cfg = cfg or load_config()
    db = Path(db_path)
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            p.unlink()

    src = Path(source_db) if source_db else resolve_path(cfg["data"]["db_path"])
    if not src.exists():
        raise FileNotFoundError(
            f"source DB not found at {src}; run scripts/fit_profile.py and scripts/tune_threshold.py first"
        )
    src_conn = connect(src)
    try:
        meta = {k: get_meta(src_conn, k) for k in THRESHOLD_META_KEYS}
    finally:
        src_conn.close()
    if meta["detector.alert_threshold"] is None or meta["detector.recovery_threshold"] is None:
        raise RuntimeError(
            "detector thresholds missing in source DB meta; run scripts/tune_threshold.py first"
        )

    home = int(cfg["data"]["primary_home"])
    ingest = ingest_from_config(cfg, home=home, db_path=db)

    conn = connect(db)
    try:
        with conn:
            for key, value in meta.items():
                if value is not None:
                    set_meta(conn, key, value)
            first_ts = conn.execute("SELECT MIN(ts) AS ts FROM readings").fetchone()["ts"]
            set_meta(conn, HISTORY_START_KEY, first_ts)
            if window_start is not None:
                start = _naive_utc(window_start)
                set_meta(conn, CURSOR_KEY, ts_to_str(start - pd.Timedelta(minutes=1)))
            # fresh DB has no event replay guard; make sure nothing stale survives
            conn.execute("DELETE FROM meta WHERE key = 'events.last_processed_ts'")
    finally:
        conn.close()
    return {
        "db_path": str(db),
        "ingested_valid_rows": int(ingest["valid_rows"]),
        "alert_threshold": meta["detector.alert_threshold"],
        "recovery_threshold": meta["detector.recovery_threshold"],
        "history_start": first_ts,
    }
