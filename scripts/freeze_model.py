"""Freeze the model artifact and thresholds BEFORE any holdout evaluation (M13).

Writes reports/freeze_manifest.json and SQLite meta freeze.* keys.
Refuses to run if the holdout has already been evaluated.
After committing this manifest, tag the commit (e.g. ``v1.0-frozen``) and only then run
``scripts/evaluate_final.py`` exactly once.

Usage:
    python scripts/train_gbm.py
    python scripts/evaluate.py
    python scripts/freeze_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.config import load_config, resolve_path  # noqa: E402
from energy_anomaly.final_eval import freeze_model  # noqa: E402


def main() -> int:
    cfg = load_config()
    manifest = freeze_model(cfg)
    path = resolve_path(cfg["freeze"]["manifest_path"])
    print(json.dumps(
        {
            "frozen_at": manifest["frozen_at"],
            "freeze_tag": manifest["freeze_tag"],
            "model": {
                "type": manifest["model"]["type"],
                "version": manifest["model"]["version"],
                "artifact": manifest["model"]["artifact"],
                "artifact_sha256": manifest["model"]["artifact_sha256"],
            },
            "detector": manifest["detector"],
            "split": manifest["split"],
            "holdout_homes": manifest["data"]["holdout_homes"],
            "manifest": str(path),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
