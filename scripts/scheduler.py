"""Minute scheduler for the pipeline using APScheduler (M8).

Two modes:

* Live mode (default): every ``--interval-seconds`` (default 60 s) calls
  ``Pipeline.run_once()`` with a ``LiveClock`` (wall-clock UTC) on the main DB.
* Replay-scheduled mode (``--start`` and ``--end`` given): every tick advances a
  ``ReplayClock`` by one simulated minute and calls ``Pipeline.run_once()`` on the replay
  DB; the job stops automatically after the window. With ``--fresh`` the replay DB is
  rebuilt first (see ``prepare_replay_db``).

Use ``--ticks N`` to stop after N ticks (useful as a cron/Task Scheduler dry run and for
evidence logs). Alerts honour ``alerting.dry_run`` unless ``--live`` is passed.

Manual command for cron / Windows Task Scheduler (live mode, one run per minute):
    python -m energy_anomaly.cli --config config.yaml run-once

Examples:
    python scripts/scheduler.py --start "2015-01-06 09:43" --end "2015-01-06 09:50" --interval-seconds 0.25 --fresh
    python scripts/scheduler.py --interval-seconds 60 --ticks 1
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from apscheduler.schedulers.background import BackgroundScheduler  # noqa: E402

from energy_anomaly.config import load_config, resolve_path  # noqa: E402
from energy_anomaly.pipeline import (  # noqa: E402
    Pipeline,
    ReplayClock,
    LiveClock,
    prepare_replay_db,
)
from energy_anomaly.store import connect  # noqa: E402

logger = logging.getLogger("scheduler")


def _naive(value: str) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    rcfg = cfg.get("replay") or {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--db", default=None)
    parser.add_argument("--interval-seconds", type=float, default=60.0)
    parser.add_argument("--ticks", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.setLevel(logging.INFO)

    replay_mode = args.start is not None or args.end is not None
    if replay_mode and (args.start is None or args.end is None):
        parser.error("replay-scheduled mode needs both --start and --end")
    if args.start is not None and args.end is not None:
        start, end = _naive(args.start), _naive(args.end)
        if end < start:
            parser.error("--end must not be before --start")
    if replay_mode:
        db = Path(args.db) if args.db else resolve_path(rcfg.get("db_path", "data/replay.db"))
        if args.fresh or not db.exists():
            info = prepare_replay_db(db, cfg, window_start=start)
            logger.info("prepared replay DB %s (%s valid readings)", info["db_path"], info["ingested_valid_rows"])
        clock = ReplayClock(start, end)
        default_ticks = int((end - start).total_seconds() // 60) + 1
    else:
        db = Path(args.db) if args.db else resolve_path(cfg["data"]["db_path"])
        clock = LiveClock()
        default_ticks = None

    max_ticks = args.ticks if args.ticks is not None else default_ticks
    done = threading.Event()
    state = {"tick": 0, "alerts": 0, "events": 0, "error": None}

    def tick() -> None:
        state["tick"] += 1
        # APScheduler runs jobs on a worker thread: open a short-lived connection here
        # (SQLite connections are bound to the thread that created them).
        conn = connect(db)
        try:
            pipe = Pipeline(conn, cfg, clock=clock, dry_run=(False if args.live else None))
            stats = pipe.run_once()
        except Exception as exc:  # never leave the scheduler hanging on a failed tick
            state["error"] = f"{type(exc).__name__}: {exc}"
            logger.exception("tick=%d failed: %s", state["tick"], exc)
            done.set()
            return
        finally:
            conn.close()
        state["alerts"] += int(stats.get("alerts_created", 0))
        state["events"] += int(stats.get("processed", 0))
        logger.info(
            "tick=%d now=%s processed=%d scored=%d alerts=%d actions=%s delivery=%s cursor=%s",
            state["tick"],
            stats["now"],
            stats["processed"],
            stats["scored"],
            stats["alerts_created"],
            stats.get("action_counts", {}),
            [d.get("status") for d in stats.get("deliveries", [])],
            stats["cursor_after"],
        )
        if replay_mode:
            clock.advance(1)
        if max_ticks is not None and state["tick"] >= max_ticks:
            done.set()

    scheduler = BackgroundScheduler()
    scheduler.add_job(
        tick,
        trigger="interval",
        seconds=max(0.05, float(args.interval_seconds)),
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    try:
        if max_ticks == 0:
            done.set()
        done.wait()
    except KeyboardInterrupt:
        logger.info("scheduler interrupted")
    finally:
        scheduler.shutdown(wait=False)
    logger.info("scheduler stopped after %d tick(s)", state["tick"])
    return 0 if state["error"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
