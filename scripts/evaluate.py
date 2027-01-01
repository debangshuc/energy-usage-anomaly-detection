"""Tune and evaluate the detector + baselines on the tune slice (M11).

Reads the tune injection manifest (reports/injections/tune_manifest.json), the fitted
seasonal-profile artifact, and writes:
    reports/results.json, reports/results.csv, reports/results.md,
    reports/baseline_comparison.png
and updates the main DB meta with the tuned main-detector thresholds (provisional=False).

The holdout slice is NOT evaluated here — it stays frozen until M13.

Usage:
    python scripts/fit_profile.py
    python scripts/inject.py
    python scripts/evaluate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.config import load_config  # noqa: E402
from energy_anomaly.evaluation import run_tune_evaluation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-meta", action="store_true", help="do not update SQLite meta thresholds")
    parser.add_argument("--no-reports", action="store_true", help="do not write report files")
    args = parser.parse_args(argv)

    cfg = load_config()
    payload = run_tune_evaluation(cfg, update_meta=not args.no_meta, write_reports=not args.no_reports)
    rows = payload["scores"]
    for name in payload["detector_order"]:
        r = rows[name]
        print(
            f"{name:26s} threshold={r['alert_threshold']:8.2f} recall={r['detected']}/{r['n_events']} "
            f"({(r['recall'] or 0)*100:5.1f}%) FA/day={r['false_alarms_per_day']:.3f} "
            f"({r['false_alarms']} FA) median_delay={r['median_delay_min']}"
        )
    print("main detector:", payload["main_detector"], "|", payload["model"]["decision"])
    if payload.get("expected_model_quality"):
        print("expected-usage quality (clean tune):", json.dumps(payload["expected_model_quality"]))
    if payload.get("feature_importance"):
        top = ", ".join(f"{r['feature']} (+{r['mae_increase_kw']:.4f})" for r in payload["feature_importance"][:5])
        print("top feature importance:", top)
    print(json.dumps({"tuned_on": payload["tuned_on"], "holdout_used": payload["holdout_used"],
                      "tune_slice": payload["tune_slice"]}, indent=2))
    print("reports: reports/results.{json,csv,md}, reports/baseline_comparison.png, reports/feature_importance.{csv,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
