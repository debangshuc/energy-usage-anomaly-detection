"""Fit the seasonal-profile baseline on the primary home's fit slice (M4).

Writes:
    artifacts/seasonal_profile.json          (gitignored model artifact)
    reports/profile_fit_summary.json         (slot layout, fallbacks, stats)
    reports/profile_fit_week.png             (actual vs expected sanity plot for one week)

Usage:
    python scripts/fit_profile.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from energy_anomaly.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from energy_anomaly.data import load_1min  # noqa: E402
from energy_anomaly.features import fit_profile_from_config  # noqa: E402


def _plot_week(profile, series: pd.Series, week_start: str, out_path: Path) -> dict:
    start = pd.Timestamp(week_start)
    if start.tzinfo is not None:
        start = start.tz_convert("UTC").tz_localize(None)
    end = start + pd.Timedelta(days=7)
    actual = series.loc[start : end - pd.Timedelta(minutes=1)]
    pred = profile.predict(actual.index)
    valid = actual.notna()

    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=130)
    ax.fill_between(
        actual.index,
        pred["expected_kw"] - pred["spread_kw"],
        pred["expected_kw"] + pred["spread_kw"],
        color="#2F6F4E",
        alpha=0.14,
        linewidth=0,
        label="expected ± spread",
    )
    ax.plot(actual.index, pred["expected_kw"], color="#2F6F4E", linewidth=1.4, label="expected (slot median)")
    ax.plot(actual.index, actual, color="#1F2328", linewidth=0.8, alpha=0.85, label="actual")
    ax.set_title(f"Seasonal-profile baseline — fit week starting {start.date()}", fontsize=10, loc="left")
    ax.set_ylabel("Power (kW)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, color="#E5E7EB", linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", ncol=3)
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return {
        "week_start": str(start),
        "rows": int(len(actual)),
        "valid_rows": int(valid.sum()),
        "mean_actual_kw": round(float(actual.mean()), 4),
        "mean_expected_kw": round(float(pred["expected_kw"].mean()), 4),
        "mean_abs_error_kw": round(float((actual - pred["expected_kw"]).abs().mean()), 4),
    }


def main() -> int:
    cfg = load_config()
    home = int(cfg["data"]["primary_home"])
    profile = fit_profile_from_config(cfg, home=home, save=True)

    df = load_1min(home)
    series = df["aggregate_kw"]
    plot_path = resolve_path(cfg["profile"]["sanity_plot_path"])
    week_stats = _plot_week(profile, series, cfg["profile"]["sanity_week_start"], plot_path)

    summary = {
        "model_version": profile.model_version,
        "home": home,
        "slot_definition": (
            f"{cfg['slots']['bucket_minutes']}-minute time-of-day bucket x "
            + ("weekday/weekend groups" if profile.weekend_grouping else "weekday (7 groups)")
            + f" -> {profile.n_day_groups} x {profile.n_slots} = {profile.n_keys} slots"
        ),
        "bucket_minutes": profile.bucket_minutes,
        "weekend_grouping": profile.weekend_grouping,
        "n_day_groups": profile.n_day_groups,
        "n_slots": profile.n_slots,
        "fit_start": profile.fit_start,
        "fit_end": profile.fit_end,
        "fit_rows": profile.fit_rows,
        "valid_rows": profile.valid_rows,
        "min_slot_samples": profile.min_slot_samples,
        "min_spread_kw": profile.min_spread_kw,
        "global_median_kw": round(profile.global_median, 5),
        "global_spread_kw": round(profile.global_spread, 5),
        "fallback_counts": profile.fallback_counts(),
        "expected_kw_min_median_max": [
            round(float(min(profile.location)), 4),
            round(float(pd.Series(profile.location).median()), 4),
            round(float(max(profile.location)), 4),
        ],
        "spread_kw_min_median_max": [
            round(float(min(profile.spread)), 4),
            round(float(pd.Series(profile.spread).median()), 4),
            round(float(max(profile.spread)), 4),
        ],
        "sanity_week": week_stats,
        "artifact": cfg["profile"]["artifact_path"],
        "plot": cfg["profile"]["sanity_plot_path"],
    }
    out = REPO_ROOT / "reports" / "profile_fit_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
