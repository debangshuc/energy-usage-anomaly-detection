"""Train the gradient-boosted expected-usage model on the fit slice (M12).

Writes:
    artifacts/gbm_model.joblib        (gitignored model artifact)
    artifacts/gbm_model_meta.json     (gitignored metadata sidecar)
    reports/model_training.json       (tracked training summary)
and updates the main DB meta with model.version / artifact path / training summary.

Usage:
    python scripts/train_gbm.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from energy_anomaly.model import train_gradient_boost_model  # noqa: E402
from energy_anomaly.store import connect, init_db, set_meta, utc_now_iso  # noqa: E402


def main() -> int:
    cfg = load_config()
    model, metadata = train_gradient_boost_model(cfg, save=True)
    primary = int(cfg["data"]["primary_home"])
    meta_path = resolve_path(cfg["model"].get("meta_path", "artifacts/gbm_model_meta.json"))
    metadata_full = json.loads(meta_path.read_text(encoding="utf-8"))

    report_path = REPO_ROOT / "reports" / "model_training.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metadata_full, indent=2) + "\n", encoding="utf-8")

    db_path = resolve_path(cfg["data"]["db_path"])
    init_db(db_path)
    conn = connect(db_path)
    try:
        with conn:
            set_meta(conn, "model.type", cfg["model"].get("type", "gradient_boosting"))
            set_meta(conn, "model.version", model.model_version)
            set_meta(conn, "model.artifact_path", cfg["model"].get("artifact_path"))
            set_meta(conn, "model.trained_at", utc_now_iso())
            set_meta(
                conn,
                "model.training",
                {
                    "model_version": model.model_version,
                    "fit_start": metadata["fit_start"],
                    "fit_end": metadata["fit_end"],
                    "train_rows": metadata["train_rows"],
                    "calibration_rows": metadata["calibration_rows"],
                    "train_fraction": metadata["train_fraction"],
                    "features": metadata["features"],
                    "params": metadata["params"],
                    "residual_calibration": metadata["residual_calibration"],
                    "spread": metadata["spread"],
                },
            )
    finally:
        conn.close()

    print(json.dumps(
        {
            "model_version": model.model_version,
            "fit": [metadata["fit_start"], metadata["fit_end"]],
            "train_rows": metadata["train_rows"],
            "calibration_rows": metadata["calibration_rows"],
            "features": metadata["features"],
            "calibration_mae_kw": metadata["residual_calibration"]["mae_kw"],
            "artifact": str(resolve_path(cfg["model"]["artifact_path"])),
            "meta": str(meta_path),
            "report": str(report_path),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
