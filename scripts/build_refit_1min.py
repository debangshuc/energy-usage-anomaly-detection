"""Build the tracked 1-min REFIT parquet files from the raw cleaned CSVs.

Usage:
    python scripts/build_refit_1min.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.data import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
