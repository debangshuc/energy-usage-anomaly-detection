"""Evaluation harness: chronological split, event metrics, baselines and tuning (M11).

Definitions (docs/spec.md §7)
-----------------------------
* A *trigger* is the confirmation reading of a run of >= persistence readings above the
  alert threshold (``detector.trigger_times``; one trigger per run).
* An injected event with window [onset, end] is **detected** if a trigger falls in
  [onset, min(onset + K, end)] (K = 5 min) — i.e. confirmed within 5 minutes of onset and
  overlapping the event.
* A trigger overlapping no event window (onset <= t <= end) is a **false alarm**.
* **FA/day** = false alarms / calendar days of the evaluated slice.
* **Detection delay** = trigger time - onset, in minutes (median over detected events).

Split / holdout guard
---------------------
The chronological split is fit | tune | holdout (all UTC, end-exclusive). M11 tunes and
evaluates **only the tune slice**. Any attempt to tune or evaluate the holdout here raises
``EvaluationError``; the frozen-threshold holdout run is M13.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from energy_anomaly.config import REPO_ROOT, load_config, resolve_path
from energy_anomaly.data import load_1min
from energy_anomaly.detector import (
    compute_scores,
    evaluate_triggers,
    trigger_times,
    tune_threshold,
)
from energy_anomaly.features import SeasonalProfile
from energy_anomaly.injection import InjectionError, apply_injections, events_from_manifest
from energy_anomaly.store import connect, get_meta, init_db, set_meta, ts_to_str, utc_now_iso

TUNE_SLICE = "tune"
FROZEN_SLICE = "holdout"


class EvaluationError(ValueError):
    """Raised for split/guard violations or missing evaluation inputs."""


def _naive(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


# ---------------------------------------------------------------- split


def chronological_slices(
    cfg: Mapping[str, Any],
    data_start: Any,
    data_end_inclusive: Any,
) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Return {slice: (start, end_exclusive)} for fit/tune/holdout; validates ordering.

    Raises EvaluationError if the configured boundaries do not produce three strictly
    ordered, non-overlapping, non-empty slices within the data range.
    """
    fit_end = _naive(cfg["split"]["fit_end"])
    tune_end = _naive(cfg["split"]["tune_end"])
    start = _naive(data_start)
    end = _naive(data_end_inclusive) + pd.Timedelta(minutes=1)
    if not (start < fit_end < tune_end < end):
        raise EvaluationError(
            "invalid chronological split: need data_start < split.fit_end < split.tune_end <= data_end "
            f"(got {start} / {fit_end} / {tune_end} / {end - pd.Timedelta(minutes=1)})"
        )
    return {
        "fit": (start, fit_end),
        "tune": (fit_end, tune_end),
        "holdout": (tune_end, end),
    }


def ensure_tuning_slice(slice_name: str) -> None:
    """M11 hard guard: tuning/evaluation is only allowed on the tune slice."""
    if slice_name != TUNE_SLICE:
        if slice_name == FROZEN_SLICE:
            raise EvaluationError(
                "the holdout slice is frozen until M13; it must not be touched during M11 tuning"
            )
        raise EvaluationError(f"unknown slice {slice_name!r}; only the tune slice may be tuned in M11")


def slice_days(start: pd.Timestamp, end_exclusive: pd.Timestamp) -> float:
    return (end_exclusive - start).total_seconds() / 86400.0


# ---------------------------------------------------------------- metrics


def metrics_from_triggers(
    triggers: pd.DatetimeIndex | Sequence[Any],
    events: pd.DataFrame,
    days: float,
    window_minutes: int = 5,
) -> dict[str, Any]:
    """Event recall, false alarms/day, detection delay for one detector's triggers."""
    if days <= 0:
        raise EvaluationError("days must be positive")
    res = evaluate_triggers(triggers, events, window_minutes=window_minutes)
    n_events = int(res["n_events"])
    detected = int(res["detected"])
    fa = int(res["false_alarms"])
    return {
        "n_events": n_events,
        "detected": detected,
        "missed": n_events - detected,
        "recall": (detected / n_events) if n_events else None,
        "false_alarms": fa,
        "false_alarms_per_day": fa / float(days),
        "median_delay_min": res["median_delay_min"],
        "delays_min": res["delays_min"],
        "triggers_total": int(res["triggers_total"]),
    }


# ---------------------------------------------------------------- scoring


def score_profile(profile: SeasonalProfile, series: pd.Series) -> pd.Series:
    """Normalised residual scores from the seasonal profile (negative = below expectation)."""
    pred = profile.predict(series.index)
    return compute_scores(series, pred["expected_kw"], pred["spread_kw"])


def score_rolling_zscore(
    series: pd.Series,
    cfg: Mapping[str, Any] | None = None,
    *,
    window_minutes: int | None = None,
    min_periods: int | None = None,
    std_floor_kw: float | None = None,
) -> pd.Series:
    """Calendar-blind baseline: z-score against the trailing window of past readings.

    ``window_minutes`` determines the rolling window over ``series.shift(1)`` (current
    reading excluded); the std is floored at ``std_floor_kw`` to avoid huge scores in quiet
    periods. Returns NaN where there is not enough history or the reading is missing.
    """
    cfg = cfg or {}
    bcfg = ((cfg.get("baselines") or {}).get("rolling") or {}) if cfg else {}
    w = int(window_minutes if window_minutes is not None else bcfg.get("window_minutes", 60))
    mp = int(min_periods if min_periods is not None else bcfg.get("min_periods", max(1, w // 2)))
    floor = float(std_floor_kw if std_floor_kw is not None else bcfg.get("std_floor_kw", 0.02))
    if w < 1 or mp < 1 or floor <= 0:
        raise EvaluationError("rolling baseline needs window>=1, min_periods>=1, std_floor_kw>0")

    s = series.astype("float64")
    past = s.shift(1)
    roll = past.rolling(window=w, min_periods=mp)
    mean = roll.mean()
    std = roll.std(ddof=0)
    denom = std.clip(lower=floor)
    scores = (s - mean) / denom
    valid = s.notna() & mean.notna() & std.notna()
    out = scores.where(valid)
    out.name = "score"
    return out


# ---------------------------------------------------------------- tune+eval


def evaluate_scores(
    scores: pd.Series,
    events: pd.DataFrame,
    days: float,
    target_fa_per_day: float = 1.0,
    persistence: int = 2,
    window_minutes: int = 5,
    candidates: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Tune a threshold on ``scores`` and return the selected point + metrics + curve."""
    tune_res = tune_threshold(
        scores,
        events,
        slice_days=float(days),
        target_false_alarms_per_day=float(target_fa_per_day),
        persistence=int(persistence),
        window_minutes=int(window_minutes),
        candidates=candidates,
    )
    selected = tune_res["selected"]
    threshold = float(selected["threshold"])
    triggers = trigger_times(scores, threshold, persistence=int(persistence))
    metrics = metrics_from_triggers(triggers, events, float(days), window_minutes=int(window_minutes))
    return {
        "alert_threshold": threshold,
        "budget_met": bool(tune_res["budget_met"]),
        "metrics": metrics,
        "selected": selected,
        "candidates": tune_res["candidates"],
        "n_candidates": len(tune_res["candidates"]),
    }


# ----------------------------------------------------------- tune data prep


def prepare_tune_data(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load primary aggregate + tune injection manifest and build the injected series."""
    cfg = cfg or load_config()
    ensure_tuning_slice(TUNE_SLICE)
    primary = int(cfg["data"]["primary_home"])
    aggregate = load_1min(primary)["aggregate_kw"].astype("float64")
    aggregate.index.name = "ts"
    slices = chronological_slices(cfg, aggregate.index.min(), aggregate.index.max())

    manifest_path = resolve_path(cfg["injection"]["manifest_dir"]) / f"{TUNE_SLICE}_manifest.json"
    if not manifest_path.exists():
        raise EvaluationError(f"tune injection manifest missing at {manifest_path}; run scripts/inject.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("slice") != TUNE_SLICE:
        raise EvaluationError(f"expected a tune manifest, got slice={manifest.get('slice')!r}")
    events = events_from_manifest(manifest)
    if not events:
        raise EvaluationError("tune injection manifest has no events")

    fit_start, fit_end = slices["fit"]
    tune_start, tune_end = slices["tune"]
    for ev in events:
        if ev.onset_ts < fit_end or ev.onset_ts >= tune_end or ev.end_ts >= tune_end:
            raise EvaluationError(
                f"event {ev.event_id} ({ev.onset_ts}..{ev.end_ts}) is outside the tune slice"
            )

    try:
        injected_full = apply_injections(aggregate, events, fit_end=fit_end)
    except InjectionError as exc:  # pragma: no cover - surfaced as evaluation error
        raise EvaluationError(str(exc)) from exc

    tune_mask = (aggregate.index >= tune_start) & (aggregate.index < tune_end)
    events_df = pd.DataFrame(
        {
            "event_id": [ev.event_id for ev in events],
            "onset_ts": [ev.onset_ts for ev in events],
            "end_ts": [ev.end_ts for ev in events],
        }
    )
    return {
        "aggregate": aggregate,
        "injected_full": injected_full,
        "tune_index": aggregate.index[tune_mask],
        "tune_clean": aggregate[tune_mask],
        "tune_actual": injected_full[tune_mask],
        "events": events,
        "events_df": events_df,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "slices": slices,
        "tune_days": slice_days(tune_start, tune_end),
    }


# --------------------------------------------------------------- orchestration


def _detector_row(name: str, role: str, res: dict[str, Any], recovery_ratio: float) -> dict[str, Any]:
    m = res["metrics"]
    threshold = float(res["alert_threshold"])
    return {
        "detector": name,
        "role": role,
        "alert_threshold": round(threshold, 4),
        "recovery_threshold": round(threshold * recovery_ratio, 4),
        "budget_met": bool(res["budget_met"]),
        "n_events": m["n_events"],
        "detected": m["detected"],
        "missed": m["missed"],
        "recall": None if m["recall"] is None else round(float(m["recall"]), 4),
        "false_alarms": m["false_alarms"],
        "false_alarms_per_day": round(float(m["false_alarms_per_day"]), 4),
        "median_delay_min": m["median_delay_min"],
        "triggers_total": m["triggers_total"],
    }


def run_tune_evaluation(
    cfg: Mapping[str, Any] | None = None,
    *,
    update_meta: bool = True,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Tune main detector + both baselines on the tune slice and write results/meta."""
    cfg = cfg or load_config()
    ensure_tuning_slice(TUNE_SLICE)
    data = prepare_tune_data(cfg)
    tune_start, tune_end = data["slices"]["tune"]
    tune_days = float(data["tune_days"])
    events_df = data["events_df"]
    events = data["events"]
    ecfg = cfg["evaluation"]
    dcfg = cfg["detector"]
    target_fa = float(ecfg["target_false_alarms_per_day"])
    persistence = int(dcfg["persistence_readings"])
    window_minutes = int(dcfg["detection_window_minutes"])
    recovery_ratio = float(dcfg.get("recovery_ratio", 0.5))

    # --- models / scores on the injected full series, then restricted to the tune slice
    profile_path = resolve_path(cfg["profile"]["artifact_path"])
    if not profile_path.exists():
        raise EvaluationError(f"seasonal profile artifact missing at {profile_path}; run scripts/fit_profile.py")
    profile = SeasonalProfile.load(profile_path)
    scores_profile_full = score_profile(profile, data["injected_full"])
    scores_rolling_full = score_rolling_zscore(data["injected_full"], cfg)

    tune_mask = (data["aggregate"].index >= tune_start) & (data["aggregate"].index < tune_end)
    scores_profile = scores_profile_full[tune_mask]
    scores_rolling = scores_rolling_full[tune_mask]

    def _eval(scores: pd.Series) -> dict[str, Any]:
        return evaluate_scores(
            scores, events_df, tune_days,
            target_fa_per_day=target_fa, persistence=persistence, window_minutes=window_minutes,
        )

    profile_res = _eval(scores_profile)
    rolling_res = _eval(scores_rolling)

    summary_main = _detector_row(
        "seasonal_profile", "main detector until M12 adds the GBM expected-usage model",
        profile_res, recovery_ratio,
    )
    summary_rolling = _detector_row(
        "baseline_rolling_zscore", "baseline: calendar-blind rolling z-score (60-min trailing window)",
        rolling_res, recovery_ratio,
    )
    summary_profile_baseline = _detector_row(
        "baseline_seasonal_profile",
        "baseline: seasonal-profile threshold without ML (identical to main before M12)",
        profile_res, recovery_ratio,
    )

    notes: list[str] = []
    if (summary_main["recall"] or 0.0) == 0.0:
        hitting = [c for c in profile_res["candidates"] if int(c["detected"]) > 0]
        if hitting:
            closest = min(hitting, key=lambda c: (c["fa_per_day"], -c["recall"]))
            notes.append(
                f"Seasonal-profile score at the ≤{target_fa:g} FA/day budget catches "
                f"{summary_main['detected']}/{summary_main['n_events']} injected surges "
                f"(T={summary_main['alert_threshold']:.2f}). Its cheapest point with any detection is "
                f"T={closest['threshold']:.2f}: {closest['detected']}/{closest['n_events']} detected at "
                f"{closest['fa_per_day']:.2f} FA/day (above budget) — the profile-only score is too "
                "noisy for this budget; M12 tests the GBM expected-usage model."
            )

    tuned_at = utc_now_iso()
    tune_payload = {
        "generated_at": tuned_at,
        "tuned_on": TUNE_SLICE,
        "holdout_used": False,
        "holdout_note": (
            "Holdout slice (2015-02-01 onward) untouched by M11 tuning; "
            "frozen-threshold final evaluation happens in M13."
        ),
        "seed": int(cfg["injection"].get("seed", 42)),
        "target_false_alarms_per_day": target_fa,
        "persistence_readings": persistence,
        "detection_window_minutes": window_minutes,
        "recovery_ratio": recovery_ratio,
        "tune_slice": {
            "start": ts_to_str(tune_start),
            "end_inclusive": ts_to_str(tune_end - pd.Timedelta(minutes=1)),
            "days": round(tune_days, 4),
            "valid_observations": int(data["tune_actual"].notna().sum()),
            "n_injected_events": len(events),
            "injection_manifest": _rel(data["manifest_path"]),
            "tier_counts": data["manifest"].get("tier_counts"),
        },
        "profile_version": getattr(profile, "model_version", "seasonal-profile-v1"),
        "scores": {
            "seasonal_profile": summary_main,
            "baseline_rolling_zscore": summary_rolling,
            "baseline_seasonal_profile": summary_profile_baseline,
        },
        "detectors": {
            "seasonal_profile": {**summary_main, "selected": profile_res["selected"]},
            "baseline_rolling_zscore": {**summary_rolling, "selected": rolling_res["selected"]},
            "baseline_seasonal_profile": {**summary_profile_baseline, "selected": profile_res["selected"]},
        },
        "threshold_curves": {
            "seasonal_profile": profile_res["candidates"],
            "baseline_rolling_zscore": rolling_res["candidates"],
        },
        "notes": notes,
    }

    if write_reports:
        write_results_reports(tune_payload, cfg)

    if update_meta:
        _update_db_meta(cfg, tune_payload, tuned_at, recovery_ratio)
    return tune_payload


def _update_db_meta(cfg: Mapping[str, Any], payload: Mapping[str, Any], tuned_at: str, recovery_ratio: float) -> None:
    db_path = resolve_path(cfg["data"]["db_path"])
    init_db(db_path)
    conn = connect(db_path)
    try:
        main = payload["scores"]["seasonal_profile"]
        rolling = payload["scores"]["baseline_rolling_zscore"]
        with conn:
            set_meta(conn, "detector.alert_threshold", main["alert_threshold"])
            set_meta(conn, "detector.recovery_threshold", main["recovery_threshold"])
            set_meta(conn, "detector.tuned_at", tuned_at)
            set_meta(conn, "detector.provisional", False)
            set_meta(
                conn,
                "detector.tuning",
                {
                    "tuned_at": tuned_at,
                    "tuned_on": TUNE_SLICE,
                    "provisional": False,
                    "injection_source": "real appliance-profile replay (M10 tune manifest)",
                    "tune_slice": payload["tune_slice"],
                    "target_false_alarms_per_day": payload["target_false_alarms_per_day"],
                    "persistence_readings": payload["persistence_readings"],
                    "detection_window_minutes": payload["detection_window_minutes"],
                    "selected": {
                        "threshold": main["alert_threshold"],
                        "recovery_threshold": main["recovery_threshold"],
                        "recovery_ratio": recovery_ratio,
                        "recall": main["recall"],
                        "detected": main["detected"],
                        "n_events": main["n_events"],
                        "false_alarms": main["false_alarms"],
                        "fa_per_day": main["false_alarms_per_day"],
                        "median_delay_min": main["median_delay_min"],
                    },
                    "baselines": {
                        "rolling_zscore": {
                            "threshold": rolling["alert_threshold"],
                            "recall": rolling["recall"],
                            "false_alarms_per_day": rolling["false_alarms_per_day"],
                            "median_delay_min": rolling["median_delay_min"],
                        }
                    },
                },
            )
            set_meta(conn, "evaluation.tuned_slice", TUNE_SLICE)
            set_meta(conn, "evaluation.holdout_used", False)
            set_meta(conn, "evaluation.results", payload["scores"])
            set_meta(conn, "evaluation.generated_at", tuned_at)
    finally:
        conn.close()


# ------------------------------------------------------------------ reports


def write_results_reports(payload: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Write reports/results.json, results.csv, results.md and the comparison plot."""
    cfg = cfg or load_config()
    ecfg = cfg["evaluation"]
    json_path = resolve_path(ecfg.get("results_json", "reports/results.json"))
    csv_path = resolve_path(ecfg.get("results_csv", "reports/results.csv"))
    md_path = resolve_path(ecfg.get("results_md", "reports/results.md"))
    plot_path = resolve_path(ecfg.get("comparison_plot", "reports/baseline_comparison.png"))
    for p in (json_path, csv_path, md_path, plot_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    rows = [payload["scores"][k] for k in ("seasonal_profile", "baseline_rolling_zscore", "baseline_seasonal_profile")]
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    def _pct(v: Any) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    def _f(v: Any, nd: int = 2) -> str:
        return "—" if v is None else f"{v:.{nd}f}"

    lines = [
        "# Tune-slice evaluation results (M11)",
        "",
        f"Generated {payload['generated_at']} · tuned on **{payload['tuned_on']}** slice only · "
        f"holdout used: **{payload['holdout_used']}**",
        "",
        f"Tune slice: {payload['tune_slice']['start']} → {payload['tune_slice']['end_inclusive']} "
        f"({payload['tune_slice']['days']} days, {payload['tune_slice']['valid_observations']} valid minutes, "
        f"{payload['tune_slice']['n_injected_events']} injected real-appliance surges from "
        f"`{payload['tune_slice']['injection_manifest']}`).",
        "",
        f"Budget: ≤ {payload['target_false_alarms_per_day']:g} false alarm/day · "
        f"persistence {payload['persistence_readings']} readings · detection window "
        f"{payload['detection_window_minutes']} min from onset.",
        "",
        "| Detector | Role | Threshold | Recovery | Recall | Detected | False alarms (/day) | Median delay (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['detector']}` | {r['role']} | {r['alert_threshold']:.2f} | {r['recovery_threshold']:.2f} | "
            f"{_pct(r['recall'])} | {r['detected']}/{r['n_events']} | "
            f"{r['false_alarms']} ({r['false_alarms_per_day']:.3f}/day) | {_f(r['median_delay_min'], 2)} |"
        )
    lines += [
        "",
        "Notes:",
        "- Main detector is the seasonal-profile residual score until M12 adds the gradient-boosted "
        "expected-usage model; `baseline_seasonal_profile` is therefore numerically identical at this stage.",
        "- Both baselines are tuned with the same grid-search rule and the same ≤1 FA/day budget as the main detector.",
        "- Holdout (2015-02-01 onward) is untouched; final frozen-threshold evaluation is M13.",
    ]
    for note in payload.get("notes", []) or []:
        lines.append(f"- {note}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    _plot_comparison(rows, float(payload["target_false_alarms_per_day"]), plot_path)
    return {"json": str(json_path), "csv": str(csv_path), "md": str(md_path), "plot": str(plot_path)}


def _plot_comparison(rows: Sequence[Mapping[str, Any]], budget: float, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [str(r["detector"]) for r in rows]
    recall = [0.0 if r["recall"] is None else float(r["recall"]) * 100.0 for r in rows]
    fa = [float(r["false_alarms_per_day"]) for r in rows]
    colors = ["#2F6F4E", "#9CA3AF", "#6B7280"][: len(rows)]
    y = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 0.9 * len(rows) + 2.2), dpi=130, sharey=True)
    ax1.barh(y, recall, color=colors, height=0.55)
    ax1.set_yticks(y, labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Event recall (%)", fontsize=8.5)
    ax1.set_title("Recall of injected surges", fontsize=9.5, loc="left")
    for yi, val, r in zip(y, recall, rows):
        ax1.text(min(val + 2, 100), yi, f"{val:.1f}% ({r['detected']}/{r['n_events']})", va="center", fontsize=7.5)

    ax2.barh(y, fa, color=colors, height=0.55)
    ax2.axvline(budget, color="#B42318", linestyle=":", linewidth=1.0)
    ax2.text(budget + 0.03, y[-1] + 0.45, f"budget {budget:g}/day", color="#B42318", fontsize=7.5, va="bottom")
    ax2.set_xlim(0, max(budget * 2.2, max(fa) * 1.6, 0.5))
    ax2.set_xlabel("False alarms per day", fontsize=8.5)
    ax2.set_title("False alarms (lower is better)", fontsize=9.5, loc="left")
    for yi, val in zip(y, fa):
        ax2.text(val + 0.02, yi, f"{val:.2f}/day", va="center", fontsize=7.5)

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelsize=8, colors="#374151")
        ax.grid(True, axis="x", color="#E5E7EB", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#D1D5DB")
    fig.suptitle("Tune slice — main detector vs baselines at the same alert budget", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path
