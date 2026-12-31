"""Accelerated replay of the tracked data through the real pipeline (M8).

Preparation (first run or ``--fresh``):
    rebuilds ``data/replay.db`` (gitignored) from the tracked 1-min dataset, copies the
    tuned thresholds from the main DB, and sets the pipeline cursor to one minute before
    the replay window start.

Replay:
    a ``ReplayClock`` starts at the first unprocessed minute; each loop iteration calls
    ``Pipeline.run_once()`` (the exact production code path) and advances the clock by one
    minute. Between minutes the script optionally sleeps ``60 / speed`` seconds so the
    replay is watchable (``--speed 0`` = no sleep).

Resume after a kill:
    the cursor lives in SQLite. Re-running without ``--fresh`` continues from
    ``cursor + 1 minute`` and ends at ``--end`` / ``replay.end``; no duplicates are
    created and any alert created but not yet handled is delivered first.

Alert delivery uses the config default ``alerting.dry_run: true`` (payload logged, nothing
sent). Pass ``--live`` to send real Telegram messages (requires credentials in .env).

Usage:
    python scripts/replay_demo.py --fresh --speed 0
    python scripts/replay_demo.py --start "2015-01-06 09:43" --end "2015-01-06 09:50" --speed 30
    python scripts/replay_demo.py --live
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from energy_anomaly.config import load_config, resolve_path  # noqa: E402
from energy_anomaly.pipeline import (  # noqa: E402
    CURSOR_KEY,
    Pipeline,
    ReplayClock,
    prepare_replay_db,
)
from energy_anomaly.store import connect, get_meta  # noqa: E402

logger = logging.getLogger("replay")


def _naive(value: str) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def _compact(stats: dict) -> str:
    actions = ", ".join(f"{k}={v}" for k, v in sorted(stats.get("action_counts", {}).items())) or "none"
    deliveries = ", ".join(f"{d.get('status')}" for d in stats.get("deliveries", [])) or "-"
    return (
        f"now={stats['now']} processed={stats['processed']} scored={stats['scored']} "
        f"warmup={stats['warmup_skipped']} actions=[{actions}] alerts={stats['alerts_created']} "
        f"delivery={deliveries} cursor={stats['cursor_after']}"
    )


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    rcfg = cfg.get("replay") or {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(resolve_path(rcfg.get("db_path", "data/replay.db"))))
    parser.add_argument("--start", default=rcfg.get("start"))
    parser.add_argument("--end", default=rcfg.get("end"))
    parser.add_argument("--speed", type=float, default=float(rcfg.get("speed", 30)),
                        help="simulated minutes per real minute (0 = no sleep)")
    parser.add_argument("--fresh", action="store_true", help="rebuild the replay DB and restart from --start")
    parser.add_argument("--live", action="store_true", help="send real Telegram alerts (overrides dry_run)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.setLevel(logging.INFO)

    db = Path(args.db)
    start_cfg, end_cfg = _naive(args.start), _naive(args.end)
    if end_cfg < start_cfg:
        parser.error("--end must not be before --start")

    if args.fresh or not db.exists():
        info = prepare_replay_db(db, cfg, window_start=start_cfg)
        logger.info("prepared replay DB %s (%s valid readings, thresholds %.3f/%.3f)",
                    info["db_path"], info["ingested_valid_rows"],
                    info["alert_threshold"], info["recovery_threshold"])

    conn = connect(db)
    try:
        cursor = get_meta(conn, CURSOR_KEY)
        first = start_cfg if cursor is None else max(start_cfg, _naive(cursor) + pd.Timedelta(minutes=1))
        if first > end_cfg:
            logger.info("replay already complete (cursor=%s, end=%s)", cursor, end_cfg)
            return 0
        clock = ReplayClock(first, end_cfg)
        pipe = Pipeline(conn, cfg, clock=clock, dry_run=(False if args.live else None))
        logger.info("replay %s -> %s at speed %s (%s)", first, end_cfg, args.speed,
                    "LIVE delivery" if args.live else "dry-run delivery")
        tried = 0
        while not clock.at_end():
            stats = pipe.run_once()
            logger.info("%s", _compact(stats))
            tried += 1
            if args.speed and args.speed > 0 and not clock.at_end():
                time.sleep(60.0 / args.speed)
            clock.advance(1)

        events = [dict(r) for r in conn.execute(
            "SELECT id, onset_ts, resolved_ts, state, hits, peak_ts, score FROM events ORDER BY id")]
        alerts = [dict(r) for r in conn.execute(
            "SELECT a.id, a.event_id, a.ok, a.error, a.payload FROM alerts a ORDER BY a.id")]
        summary = {
            "db": str(db),
            "window": [str(first), str(end_cfg)],
            "minutes_replayed": tried,
            "delivery_mode": "live" if args.live else "dry_run",
            "cursor": get_meta(conn, CURSOR_KEY),
            "events": events,
            "alerts": [
                {
                    "alert_id": a["id"],
                    "event_id": a["event_id"],
                    "ok": a["ok"],
                    "error": a["error"],
                    "chart_path": json.loads(a["payload"]).get("chart_path"),
                    "text": json.loads(a["payload"]).get("text"),
                }
                for a in alerts
            ],
        }
        log_path = Path("reports") / "replay_demo_last.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        logger.info("replay complete: %d events, %d alerts, cursor=%s; summary -> %s",
                    len(events), len(alerts), summary["cursor"], log_path)
        return 0
    except KeyboardInterrupt:
        cursor = get_meta(conn, CURSOR_KEY)
        logger.info("replay interrupted at cursor=%s; re-run the same command to resume", cursor)
        return 130
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
