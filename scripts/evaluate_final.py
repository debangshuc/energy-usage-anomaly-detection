"""Single final frozen-model evaluation: House 1 holdout + unseen Homes 2 & 5 (M13).

Requires an existing freeze manifest (scripts/freeze_model.py) and refuses to run twice.
No thresholds/model/config are changed here.

Writes (under paths from config.freeze):
    reports/final_results.json / .csv / .md
    reports/final_summary.png
    reports/real_flag_review.csv            (raw context for >=20 clean holdout flags)
    reports/injections/unseen_house{2,5}_manifest.json

Usage:
    python scripts/evaluate_final.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.config import load_config  # noqa: E402
from energy_anomaly.final_eval import run_final_evaluation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="only for emergency re-renders; never used in normal flow")
    args = parser.parse_args(argv)
    cfg = load_config()
    payload = run_final_evaluation(cfg, force=args.force)
    ph = payload["primary_holdout"]
    print(
        f"PRIMARY HOLDOUT House {ph['house']} ({ph['days']:.1f} days, {ph['n_events']} events): "
        f"recall {ph['detected']}/{ph['n_events']} ({(ph['recall'] or 0)*100:.1f}%), "
        f"FA {ph['false_alarms']} ({ph['false_alarms_per_day']:.3f}/day), "
        f"median delay {ph['median_delay_min']} (IQR {ph['delay_q1_min']}–{ph['delay_q3_min']}) min"
    )
    for key in sorted(payload["unseen_homes"], key=lambda k: int(k)):
        u = payload["unseen_homes"][key]
        print(
            f"UNSEEN House {u['house']} ({u['days']:.1f} days, {u['n_events']} events): "
            f"recall {u['detected']}/{u['n_events']} ({(u['recall'] or 0)*100:.1f}%), "
            f"FA {u['false_alarms']} ({u['false_alarms_per_day']:.3f}/day), "
            f"median delay {u['median_delay_min']} min"
        )
    print("clean holdout flags:", payload["primary_holdout"]["clean_slice_flags_total"],
          "| sampled for review:", payload["primary_holdout"]["real_flags_sampled"])
    print(json.dumps(payload["attestation"], indent=2))
    print("reports:", payload.get("artifacts"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
