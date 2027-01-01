"""Build labelled anomaly-injection manifests from real REFIT appliance episodes (M10).

Outputs (default under reports/injections/):
    tune_manifest.json, tune_events.csv
    holdout_manifest.json, holdout_events.csv
    summary.json
    reports/injection_sanity.png (via config injection.sanity_plot)

Usage:
    python scripts/inject.py
    python scripts/inject.py --seed 42 --events 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.config import load_config  # noqa: E402
from energy_anomaly.injection import build_injection_manifests  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None, help="override injection.seed")
    parser.add_argument("--events", type=int, default=None, help="override injection.events_per_slice")
    args = parser.parse_args(argv)

    manifests = build_injection_manifests(cfg, seed=args.seed, events_per_slice=args.events, write=True)
    for slice_name, m in manifests.items():
        print(f"=== {slice_name} === {m['n_events']} events  [{m['slice_start']} -> {m['slice_end']}]")
        print("  magnitude tiers:", m["tier_counts"]["magnitude"])
        print("  duration tiers :", m["tier_counts"]["duration"])
        print("  cells          :", m["tier_counts"]["cells"])
        print("  source mix     :", m["source_mix"])
        first = m["events"][0]
        last = m["events"][-1]
        print(f"  first onset {first['onset_ts']} ({first['appliance_label']}, +{first['added_mean_kw']} kW, {first['duration_min']} min)")
        print(f"  last  onset {last['onset_ts']} ({last['appliance_label']}, +{last['added_mean_kw']} kW, {last['duration_min']} min)")
    summary = json.loads(Path(cfg["injection"]["manifest_dir"]).joinpath("summary.json").read_text(encoding="utf-8"))
    print("episode pool:", summary["episode_pool"]["total_episodes"], "episodes")
    print("manifest dir:", cfg["injection"]["manifest_dir"], "| sanity plot:", cfg["injection"]["sanity_plot"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
