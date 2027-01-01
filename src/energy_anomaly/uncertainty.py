"""Bootstrap uncertainty statistics for the frozen v1 results (M19).

All inputs come from the SAVED frozen outputs (``reports/final_results.json``). This module
never loads readings, never re-scores a slice and never re-runs the holdout evaluation.

Methods (fixed seed, percentile bootstrap at 95 % by default):
* **Recall** — parametric binomial bootstrap over the ``n_events`` binary outcomes with
  ``p_hat = detected / n_events`` (equivalent to resampling the event labels with
  replacement).
* **False alarms/day** — Poisson parametric bootstrap from the saved total false-alarm
  count: draw ``FA* ~ Poisson(FA)`` per replicate and divide by the calendar days of the
  slice. A day-block bootstrap would need per-day counts, which the v1 outputs did not
  store; recovering them would mean re-scoring the frozen holdout, so the Poisson bootstrap
  is used and the choice is stated in the report.
* **Median delay** — nonparametric bootstrap of the detected events' delays (resample with
  replacement, take the median). If every detected delay is identical the CI legitimately
  collapses to a point.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from energy_anomaly.config import REPO_ROOT, load_config, resolve_path

DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = 2027
DEFAULT_LEVEL = 0.95
NOISE_NOTE = (
    "With 60 injected events per evaluation set, roughly ±1–2 events is within sampling "
    "noise: differences of one or two detections between detectors, sets or reruns should "
    "not be over-interpreted."
)


def _check_level(level: float) -> float:
    level = float(level)
    if not (0.0 < level < 1.0):
        raise ValueError("level must be between 0 and 1 (e.g. 0.95)")
    return level


def _check_n_boot(n_boot: int) -> int:
    n_boot = int(n_boot)
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    return n_boot


def _percentile_ci(draws: np.ndarray, level: float) -> tuple[float, float]:
    alpha = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(draws, [alpha, 100.0 - alpha])
    return float(lo), float(hi)


def bootstrap_recall_ci(
    n_events: int,
    detected: int,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> dict[str, Any]:
    """95 % bootstrap CI for event recall from saved (detected, n_events) counts."""
    n_events = int(n_events)
    detected = int(detected)
    if n_events <= 0:
        raise ValueError("n_events must be > 0")
    if detected < 0 or detected > n_events:
        raise ValueError("detected must be between 0 and n_events")
    n_boot = _check_n_boot(n_boot)
    level = _check_level(level)
    p_hat = detected / n_events
    rng = np.random.default_rng(int(seed))
    draws = rng.binomial(n_events, p_hat, size=n_boot) / float(n_events)
    lo, hi = _percentile_ci(draws, level)
    return {
        "estimate": float(p_hat),
        "ci_low": lo,
        "ci_high": hi,
        "n_events": n_events,
        "detected": detected,
        "n_boot": n_boot,
        "level": level,
        "seed": int(seed),
        "method": "binomial bootstrap over events",
    }


def bootstrap_rate_ci(
    fa_count: int,
    days: float,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> dict[str, Any]:
    """95 % Poisson-bootstrap CI for false alarms per day from saved (FA, days)."""
    fa_count = int(fa_count)
    days = float(days)
    if fa_count < 0:
        raise ValueError("fa_count must be >= 0")
    if days <= 0:
        raise ValueError("days must be > 0")
    n_boot = _check_n_boot(n_boot)
    level = _check_level(level)
    rng = np.random.default_rng(int(seed))
    draws = rng.poisson(fa_count, size=n_boot) / days
    lo, hi = _percentile_ci(draws, level)
    return {
        "estimate": fa_count / days,
        "ci_low": lo,
        "ci_high": hi,
        "false_alarms": fa_count,
        "days": days,
        "n_boot": n_boot,
        "level": level,
        "seed": int(seed),
        "method": "Poisson bootstrap from saved total count / calendar days",
    }


def bootstrap_median_ci(
    values: Sequence[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> dict[str, Any]:
    """95 % nonparametric bootstrap CI for the median of ``values`` (e.g. delays)."""
    arr = np.asarray(list(values), dtype="float64")
    n_boot = _check_n_boot(n_boot)
    level = _check_level(level)
    if arr.size == 0:
        return {
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "n": 0,
            "n_boot": n_boot,
            "level": level,
            "seed": int(seed),
            "method": "nonparametric median bootstrap",
        }
    if not np.isfinite(arr).all():
        raise ValueError("values must be finite")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    medians = np.median(arr[idx], axis=1)
    lo, hi = _percentile_ci(medians, level)
    return {
        "estimate": float(np.median(arr)),
        "ci_low": lo,
        "ci_high": hi,
        "n": int(arr.size),
        "n_boot": n_boot,
        "level": level,
        "seed": int(seed),
        "method": "nonparametric median bootstrap",
    }


def build_uncertainty_report(
    source: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    level: float = DEFAULT_LEVEL,
    source_path: str = "reports/final_results.json",
) -> dict[str, Any]:
    """Build the supplementary uncertainty report from saved frozen v1 results."""
    n_boot = _check_n_boot(n_boot)
    level = _check_level(level)
    attestation = dict(source.get("attestation") or {})

    sets: list[dict[str, Any]] = []
    items: list[tuple[str, str, Mapping[str, Any]]] = [
        ("primary_holdout", "House 1 holdout (primary)", source["primary_holdout"])
    ]
    for home_key in sorted(source.get("unseen_homes", {}), key=lambda k: int(k)):
        r = source["unseen_homes"][home_key]
        items.append((f"unseen_house_{home_key}", f"House {r['house']} (unseen)", r))

    for i, (key, label, r) in enumerate(items):
        base = int(seed) + i * 10
        recall = bootstrap_recall_ci(r["n_events"], r["detected"], n_boot=n_boot, level=level, seed=base)
        fa_rate = bootstrap_rate_ci(r["false_alarms"], r["days"], n_boot=n_boot, level=level, seed=base + 1)
        delays = r.get("delays_min") or []
        delay = bootstrap_median_ci(delays, n_boot=n_boot, level=level, seed=base + 2)
        sets.append(
            {
                "set": key,
                "label": label,
                "house": r.get("house"),
                "days": float(r["days"]),
                "valid_observations": r.get("valid_observations"),
                "n_events": int(r["n_events"]),
                "detected": int(r["detected"]),
                "recall": recall,
                "false_alarms": int(r["false_alarms"]),
                "false_alarms_per_day": fa_rate,
                "delay_median_min": delay,
            }
        )

    return {
        "generated_at": source.get("generated_at"),
        "report": "v1 supplementary uncertainty statistics (M19)",
        "computed_from": source_path,
        "holdout_rescored": False,
        "retuned": False,
        "bootstrap": {"n_boot": n_boot, "level": level, "seed": int(seed), "rng": "numpy.random.default_rng"},
        "frozen_attestation": {
            "freeze_tag": attestation.get("freeze_tag"),
            "frozen_at": attestation.get("frozen_at"),
            "model_type": attestation.get("model_type"),
            "model_version": attestation.get("model_version"),
            "artifact_sha256": attestation.get("artifact_sha256"),
            "alert_threshold": attestation.get("alert_threshold"),
            "recovery_threshold": attestation.get("recovery_threshold"),
        },
        "methods": {
            "recall": "binomial bootstrap over the 60 event outcomes per set",
            "false_alarms_per_day": (
                "Poisson bootstrap from the saved total false-alarm count divided by calendar days "
                "(day-block bootstrap needs per-day counts not stored in v1 outputs; holdout was not re-scored)"
            ),
            "median_delay": "nonparametric bootstrap over detected events' delays",
        },
        "noise_note": NOISE_NOTE,
        "sets": sets,
    }


def render_uncertainty_markdown(report: Mapping[str, Any]) -> str:
    """Render the supplementary uncertainty report as markdown."""
    boot = report.get("bootstrap", {})
    level_pct = float(boot.get("level", 0.95)) * 100.0
    att = report.get("frozen_attestation", {})
    lines = [
        "# v1 supplementary uncertainty statistics (M19)",
        "",
        f"Computed from `{report.get('computed_from')}` (frozen v1 final results) — "
        "**holdout not re-scored, model/thresholds not retuned**. "
        f"Bootstrap: {boot.get('n_boot')} resamples, {level_pct:.0f} % percentile intervals, seed {boot.get('seed')}.",
        "",
        f"Frozen model `{att.get('model_version')}` (artifact `{str(att.get('artifact_sha256', ''))[:16]}…`), "
        f"thresholds {att.get('alert_threshold')} / {att.get('recovery_threshold')}, tag `{att.get('freeze_tag')}`.",
        "",
        f"| Evaluation set | Days | Events | Detected | Recall ({level_pct:.0f} % CI) | "
        f"False alarms/day ({level_pct:.0f} % CI) | Median delay, min ({level_pct:.0f} % CI) |",
        "|---|---:|---:|---:|---|---|---|",
    ]

    def _pct_ci(ci: Mapping[str, Any]) -> str:
        return f"{ci['estimate'] * 100:.1f}% [{ci['ci_low'] * 100:.1f}, {ci['ci_high'] * 100:.1f}]"

    def _num_ci(ci: Mapping[str, Any], nd: int = 2) -> str:
        return f"{ci['estimate']:.{nd}f} [{ci['ci_low']:.{nd}f}, {ci['ci_high']:.{nd}f}]"

    def _delay_ci(ci: Mapping[str, Any]) -> str:
        if ci.get("estimate") is None:
            return "—"
        return f"{ci['estimate']:.1f} [{ci['ci_low']:.1f}, {ci['ci_high']:.1f}]"

    for s in report.get("sets", []):
        lines.append(
            f"| {s['label']} | {s['days']:.1f} | {s['detected']}/{s['n_events']} | {s['detected']} | "
            f"{_pct_ci(s['recall'])} | {_num_ci(s['false_alarms_per_day'], 3)} | "
            f"{_delay_ci(s['delay_median_min'])} |"
        )

    lines += [
        "",
        "Notes:",
        f"- **{report.get('noise_note')}**",
        "- Recall CI = binomial bootstrap over the 60 injected events per set.",
        "- FA/day CI = Poisson bootstrap from the saved false-alarm count / calendar days "
        "(per-day counts were not stored in the frozen v1 outputs; the holdout was not re-scored).",
        "- Median-delay CI = nonparametric bootstrap over detected events' delays; the v1 "
        "delays are all 1 minute (persistence = 2 readings), so the interval legitimately "
        "collapses to [1.0, 1.0].",
        "- Generated from saved frozen results only; see `reports/final_results.md` for the "
        "headline table and `reports/v1_frozen_hashes.json` for the v1 immutability manifest.",
        "",
    ]
    return "\n".join(lines)


def write_uncertainty_report(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Read saved final_results, build the report, write JSON + markdown outputs."""
    cfg = cfg or load_config()
    ucfg = cfg.get("uncertainty") or {}
    source_path = resolve_path(ucfg.get("source_results", "reports/final_results.json"))
    if not source_path.exists():
        raise FileNotFoundError(f"frozen results not found at {source_path}")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    try:
        rel_source = source_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_source = str(source_path)
    report = build_uncertainty_report(
        source,
        n_boot=int(ucfg.get("n_boot", DEFAULT_N_BOOT)),
        seed=int(ucfg.get("seed", DEFAULT_SEED)),
        level=float(ucfg.get("level", DEFAULT_LEVEL)),
        source_path=rel_source,
    )
    out_json = resolve_path(ucfg.get("output_json", "reports/v1_uncertainty.json"))
    out_md = resolve_path(ucfg.get("output_md", "reports/v1_uncertainty.md"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_uncertainty_markdown(report), encoding="utf-8")
    return report
