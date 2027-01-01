"""Command-line entry point for the energy anomaly package.

Subcommands are added milestone by milestone (see state.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from energy_anomaly import __version__
from energy_anomaly.config import load_config, resolve_path


def _db_path_from_args(args: argparse.Namespace) -> Path:
    if getattr(args, "db", None):
        return Path(args.db)
    cfg = load_config(args.config)
    return resolve_path(cfg["data"]["db_path"])


def _cmd_init_db(args: argparse.Namespace) -> int:
    from energy_anomaly.store import init_db

    path = init_db(_db_path_from_args(args))
    print(f"initialized database: {path}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from energy_anomaly.store import connect, init_db, ingest_dq_json, ingest_parquet, set_meta, table_counts, utc_now_iso

    cfg = load_config(args.config)
    home = int(args.home if args.home is not None else cfg["data"]["primary_home"])
    db = _db_path_from_args(args)
    data_dir = resolve_path(cfg["data"]["tracked_1min_dir"])
    parquet_path = data_dir / f"house{home}_1min.parquet"
    dq_path = data_dir / f"house{home}_dq.json"

    init_db(db)
    conn = connect(db)
    try:
        stats = ingest_parquet(conn, parquet_path, limit=args.limit)
        if dq_path.exists():
            ingest_dq_json(conn, dq_path)
        with conn:
            set_meta(conn, "primary_home", home)
            set_meta(conn, "data_source", parquet_path.name)
            set_meta(conn, "last_ingest", {"at": utc_now_iso(), "home": home, **stats})
        counts = table_counts(conn)
    finally:
        conn.close()
    print(
        f"ingested house {home}: valid={stats['valid_rows']} inserted={stats['inserted']} "
        f"already_present={stats['already_present']} | rows in db: {counts['readings']}"
    )
    return 0


def _cmd_run_once(args: argparse.Namespace) -> int:
    import json

    from energy_anomaly.pipeline import FixedClock, LiveClock, Pipeline
    from energy_anomaly.store import connect, init_db

    cfg = load_config(args.config)
    db = _db_path_from_args(args)
    init_db(db)
    conn = connect(db)
    try:
        clock = FixedClock(args.now) if args.now else LiveClock()
        pipe = Pipeline(conn, cfg, clock=clock, dry_run=args.dry_run)
        stats = pipe.run_once()
    finally:
        conn.close()
    print(json.dumps(stats, indent=2, default=str))
    return 0


def _cmd_retry_alerts(args: argparse.Namespace) -> int:
    import json

    from energy_anomaly.alerts import retry_failed_alerts
    from energy_anomaly.store import connect, init_db

    cfg = load_config(args.config)
    db = _db_path_from_args(args)
    init_db(db)
    conn = connect(db)
    try:
        res = retry_failed_alerts(
            conn, cfg, alert_ids=args.alert_id, dry_run=(False if args.live else None)
        )
    finally:
        conn.close()
    print(json.dumps(res, indent=2, default=str))
    return 0 if int(res.get("failed", 0)) == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="energy-anomaly",
        description="Detect abrupt upward electricity surges and alert the building manager.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_init = sub.add_parser("init-db", help="Create the SQLite schema (idempotent).")
    p_init.add_argument("--db", help="Override data.db_path from config.")
    p_init.set_defaults(func=_cmd_init_db)

    p_ingest = sub.add_parser("ingest", help="Ingest the primary home's 1-min readings into SQLite.")
    p_ingest.add_argument("--home", type=int, default=None, help="REFIT home number (default: config primary_home).")
    p_ingest.add_argument("--db", help="Override data.db_path from config.")
    p_ingest.add_argument("--limit", type=int, default=None, help="Only ingest the first N rows (debug/resume tests).")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_run = sub.add_parser(
        "run-once",
        help="Process new readings up to the clock time (default: now UTC) through the pipeline.",
    )
    p_run.add_argument("--db", help="Override data.db_path from config.")
    p_run.add_argument("--now", default=None, help="Fixed clock time (e.g. '2015-01-06 09:43') instead of wall clock.")
    delivery = p_run.add_mutually_exclusive_group()
    delivery.add_argument("--dry-run", dest="dry_run", action="store_true", default=None,
                          help="Log alerts without sending (overrides config).")
    delivery.add_argument("--live", dest="dry_run", action="store_false",
                          help="Send real Telegram alerts (overrides config).")
    p_run.set_defaults(func=_cmd_run_once)

    p_retry = sub.add_parser(
        "retry-alerts",
        help="Retry alerts that previously failed delivery (dry-run rows are skipped; honours alerting.dry_run).",
    )
    p_retry.add_argument("--db", help="Override data.db_path from config.")
    p_retry.add_argument("--alert-id", type=int, nargs="+", default=None, help="Only retry these alert ids.")
    p_retry.add_argument("--live", action="store_true", help="Override alerting.dry_run for this retry run.")
    p_retry.set_defaults(func=_cmd_retry_alerts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
