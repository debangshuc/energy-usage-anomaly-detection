"""Command-line entry point for the energy anomaly package.

Subcommands are added milestone by milestone (see state.md).
"""

from __future__ import annotations

import argparse
import sys

from energy_anomaly import __version__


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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
