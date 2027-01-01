"""Generate bootstrap uncertainty statistics for the frozen v1 results (M19).

Reads saved frozen outputs only (reports/final_results.json); never re-scores the holdout.
Writes reports/v1_uncertainty.json and reports/v1_uncertainty.md.

Usage:
    python scripts/uncertainty_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.uncertainty import write_uncertainty_report  # noqa: E402


def main() -> int:
    report = write_uncertainty_report()
    boot = report["bootstrap"]
    print(f"bootstrap: n={boot['n_boot']} level={boot['level']} seed={boot['seed']}")
    for s in report["sets"]:
        r, f, d = s["recall"], s["false_alarms_per_day"], s["delay_median_min"]
        delay = "—" if d["estimate"] is None else f"{d['estimate']:.1f} [{d['ci_low']:.1f}, {d['ci_high']:.1f}]"
        print(
            f"{s['label']:28s} recall {r['estimate']*100:5.1f}% "
            f"[{r['ci_low']*100:5.1f}, {r['ci_high']*100:5.1f}]  "
            f"FA/day {f['estimate']:.3f} [{f['ci_low']:.3f}, {f['ci_high']:.3f}]  "
            f"delay {delay}"
        )
    print("noise:", report["noise_note"])
    print("wrote reports/v1_uncertainty.json and reports/v1_uncertainty.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
