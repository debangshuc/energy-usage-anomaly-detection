"""Evaluation harness: chronological split, event metrics, baselines and tuning (M11-M12).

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
The chronological split is fit | tune | holdout (all UTC, end-exclusive). Tuning and
evaluation here use **only the tune slice**. Any attempt to tune or evaluate the holdout
raises ``EvaluationError``; the frozen-threshold holdout run is M13.

M12 comparison
--------------
When the GBM artifact exists (``scripts/train_gbm.py``), the main detector is
``gradient_boosting`` and the two baselines are ``baseline_rolling_zscore`` and
``baseline_seasonal_profile``. If the GBM does not beat/match both baselines at the same
budget, the simpler ``seasonal_profile`` detector stays the main detector and the GBM is
reported as a rejected candidate.
"""

from __future__ import annotations

import json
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
from energy_anomaly.features import SeasonalProfile, make_features
from energy_anomaly.injection import InjectionError, apply_injections, events_from_manifest
from energy_anomaly.store import connect, init_db, set_meta, ts_to_str, utc_now_iso

TUNE_SLICE = "tune"
FROZEN_SLICE = "holdout"
MAIN_GBM = "gradient_boosting"
BASELINE_ROLLING = "baseline_rolling_zscore"
BASELINE_PROFILE = "baseline_seasonal_profile"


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


def score_expected_frame(series: pd.Series, pred: pd.DataFrame) -> pd.Series:
    """Normalised residual scores from an (expected_kw, spread_kw) prediction frame."""
    return compute_scores(series, pred["expected_kw"], pred["spread_kw"])


def score_profile(profile: SeasonalProfile, series: pd.Series) -> pd.Series:
    """Normalised residual scores from the seasonal profile (negative = below expectation)."""
    return score_expected_frame(series, profile.predict(series.index))


def score_gbm(model: Any, series: pd.Series) -> pd.Series:
    """Normalised residual scores from the gradient-boosted expected-usage model."""
    return score_expected_frame(series, model.predict(series))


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


# ------------------------------------------------------ model diagnostics


def expected_quality(
    clean_series: pd.Series,
    predictions: Mapping[str, pd.DataFrame],
    tune_start: Any,
    tune_end: Any,
) -> dict[str, dict[str, Any]]:
    """Expected-usage error metrics on the clean (uninjected) tune slice."""
    start, end = _naive(tune_start), _naive(tune_end)
    mask = (clean_series.index >= start) & (clean_series.index < end) & clean_series.notna()
    actual = clean_series[mask].astype("float64")
    out: dict[str, dict[str, Any]] = {}
    for name, pred in predictions.items():
        expected = pd.Series(pred["expected_kw"], index=pd.DatetimeIndex(pred.index)).reindex(clean_series.index)[mask]
        residual = actual - expected
        residual = residual[np.isfinite(residual)]
        out[name] = {
            "n": int(len(residual)),
            "mae_kw": round(float(residual.abs().mean()), 4),
            "median_abs_kw": round(float(residual.abs().median()), 4),
            "rmse_kw": round(float(np.sqrt(np.mean(np.square(residual)))), 4),
            "bias_kw": round(float(residual.mean()), 4),
        }
    return out


def compute_feature_importance(
    model: Any,
    clean_series: pd.Series,
    cfg: Mapping[str, Any],
    sample_rows: int = 8000,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Permutation importance on a random sample of clean tune-slice rows (MAE increase)."""
    feats = make_features(clean_series, model.feature_cfg)
    tune_start = _naive(cfg["split"]["fit_end"])
    tune_end = _naive(cfg["split"]["tune_end"])
    index = clean_series.index
    mask = (index >= tune_start) & (index < tune_end) & clean_series.notna().to_numpy()
    positions = np.flatnonzero(mask)
    k = min(int(sample_rows), int(positions.size))
    if k == 0:
        raise EvaluationError("no clean tune rows available for feature importance")
    rng = np.random.default_rng(int(seed))
    pick = np.sort(rng.choice(positions, size=k, replace=False))
    X = feats.iloc[pick][list(model.feature_cols)].to_numpy(dtype="float64")
    y = clean_series.iloc[pick].to_numpy(dtype="float64")
    base_pred = model.regressor.predict(X)
    base_mae = float(np.mean(np.abs(y - base_pred)))
    rows: list[dict[str, Any]] = []
    for j, col in enumerate(model.feature_cols):
        deltas = []
        for _ in range(int(n_repeats)):
            Xp = X.copy()
            Xp[:, j] = X[rng.permutation(k), j]
            pred = model.regressor.predict(Xp)
            deltas.append(float(np.mean(np.abs(y - pred))) - base_mae)
        delta = float(np.mean(deltas))
        rows.append(
            {
                "feature": col,
                "mae_increase_kw": round(delta, 5),
                "relative_increase": round(delta / base_mae, 4) if base_mae > 0 else None,
            }
        )
    df = pd.DataFrame(rows).sort_values("mae_increase_kw", ascending=False).reset_index(drop=True)
    return df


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


def _load_gbm_if_available(cfg: Mapping[str, Any]) -> tuple[Any | None, Path | None]:
    mcfg = cfg.get("model") or {}
    if not mcfg or str(mcfg.get("type", MAIN_GBM)) != MAIN_GBM:
        return None, None
    path = resolve_path(mcfg.get("artifact_path", "artifacts/gbm_model.joblib"))
    if not path.exists():
        return None, path
    from energy_anomaly.model import load_gradient_boost_model

    return load_gradient_boost_model(path), path


def run_tune_evaluation(
    cfg: Mapping[str, Any] | None = None,
    *,
    update_meta: bool = True,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Tune main detector + baselines on the tune slice and write results/meta."""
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

    # --- statistical model / baseline scores
    profile_path = resolve_path(cfg["profile"]["artifact_path"])
    if not profile_path.exists():
        raise EvaluationError(f"seasonal profile artifact missing at {profile_path}; run scripts/fit_profile.py")
    profile = SeasonalProfile.load(profile_path)
    tune_mask = (data["aggregate"].index >= tune_start) & (data["aggregate"].index < tune_end)
    scores_profile_full = score_profile(profile, data["injected_full"])
    scores_rolling_full = score_rolling_zscore(data["injected_full"], cfg)
    scores_profile = scores_profile_full[tune_mask]
    scores_rolling = scores_rolling_full[tune_mask]

    def _eval(scores: pd.Series) -> dict[str, Any]:
        return evaluate_scores(
            scores, events_df, tune_days,
            target_fa_per_day=target_fa, persistence=persistence, window_minutes=window_minutes,
        )

    profile_res = _eval(scores_profile)
    rolling_res = _eval(scores_rolling)

    # --- gradient-boosted main model (if trained artifact exists)
    gbm_model, gbm_path = _load_gbm_if_available(cfg)
    gbm_res = None
    gbm_scores = None
    if gbm_model is not None:
        scores_gbm_full = score_gbm(gbm_model, data["injected_full"])
        gbm_scores = scores_gbm_full[tune_mask]
        gbm_res = _eval(gbm_scores)

    profile_row = _detector_row(
        "seasonal_profile",
        "baseline: seasonal-profile threshold without ML",
        profile_res,
        recovery_ratio,
    )
    profile_baseline_row = _detector_row(
        BASELINE_PROFILE,
        "baseline: seasonal-profile threshold without ML",
        profile_res,
        recovery_ratio,
    )
    rolling_row = _detector_row(
        BASELINE_ROLLING,
        "baseline: calendar-blind rolling z-score (60-min trailing window)",
        rolling_res,
        recovery_ratio,
    )
    rows: dict[str, dict[str, Any]] = {}
    curves: dict[str, list[dict[str, Any]]] = {
        "seasonal_profile": profile_res["candidates"],
        BASELINE_ROLLING: rolling_res["candidates"],
    }
    selected_map = {
        BASELINE_ROLLING: rolling_res["selected"],
        "seasonal_profile": profile_res["selected"],
        BASELINE_PROFILE: profile_res["selected"],
    }
    decision: str
    if gbm_res is not None:
        gbm_row = _detector_row(
            MAIN_GBM,
            "main detector: HistGradientBoosting expected usage + max(slot spread, trailing 60-min std) spread",
            gbm_res,
            recovery_ratio,
        )
        curves[MAIN_GBM] = gbm_res["candidates"]
        selected_map[MAIN_GBM] = gbm_res["selected"]
        best_baseline_recall = max(rolling_row["recall"] or 0.0, profile_row["recall"] or 0.0)
        gbm_recall = gbm_row["recall"] or 0.0
        gbm_wins = bool(gbm_row["budget_met"] and gbm_recall >= best_baseline_recall - 1e-12)
        if gbm_wins:
            main_key = MAIN_GBM
            detector_order = [MAIN_GBM, BASELINE_ROLLING, BASELINE_PROFILE]
            rows[MAIN_GBM] = gbm_row
            rows[BASELINE_ROLLING] = rolling_row
            rows[BASELINE_PROFILE] = profile_baseline_row
            decision = (
                f"gradient_boosting kept as main detector: recall {gbm_row['detected']}/{gbm_row['n_events']} "
                f"({(gbm_row['recall'] or 0)*100:.1f}%) at {gbm_row['false_alarms_per_day']:.3f} FA/day beats/matches "
                f"rolling z-score {(rolling_row['recall'] or 0)*100:.1f}% at {rolling_row['false_alarms_per_day']:.3f} FA/day "
                f"and seasonal-profile {(profile_row['recall'] or 0)*100:.1f}% at {profile_row['false_alarms_per_day']:.3f} FA/day."
            )
            chosen_model_type = "gradient_boosting"
            model_version = gbm_model.model_version
        else:
            main_key = "seasonal_profile"
            detector_order = ["seasonal_profile", BASELINE_ROLLING, MAIN_GBM]
            profile_main = _detector_row(
                "seasonal_profile", "main detector (statistical; GBM did not clearly beat the baselines)",
                profile_res, recovery_ratio,
            )
            gbm_rejected = dict(gbm_row, role="candidate model rejected: did not beat both baselines at equal budget")
            rows["seasonal_profile"] = profile_main
            rows[BASELINE_ROLLING] = rolling_row
            rows[MAIN_GBM] = gbm_rejected
            decision = (
                f"GBM did not clearly beat both baselines at the same budget (GBM {(gbm_row['recall'] or 0)*100:.1f}%, "
                f"rolling {(rolling_row['recall'] or 0)*100:.1f}%, profile {(profile_row['recall'] or 0)*100:.1f}%); "
                "keeping the simpler seasonal_profile detector as main."
            )
            chosen_model_type = "seasonal_profile"
            model_version = getattr(profile, "model_version", "seasonal-profile-v1")
    else:
        main_key = "seasonal_profile"
        detector_order = ["seasonal_profile", BASELINE_ROLLING, BASELINE_PROFILE]
        profile_main = _detector_row(
            "seasonal_profile", "main detector (statistical; GBM artifact not trained/found)",
            profile_res, recovery_ratio,
        )
        rows["seasonal_profile"] = profile_main
        rows[BASELINE_ROLLING] = rolling_row
        rows[BASELINE_PROFILE] = profile_baseline_row
        decision = (
            "GBM artifact not available; seasonal_profile remains the main detector at this stage "
            "(run scripts/train_gbm.py to evaluate the gradient-boosted model)."
        )
        chosen_model_type = "seasonal_profile"
        model_version = getattr(profile, "model_version", "seasonal-profile-v1")

    main_row = rows[main_key]

    # --- extra diagnostics for the GBM (clean tune expectations + feature importance)
    expected_q: dict[str, Any] | None = None
    fi_rows: list[dict[str, Any]] | None = None
    if gbm_model is not None:
        clean = data["aggregate"]
        predictions = {
            "gradient_boosting": gbm_model.predict(clean),
            "seasonal_profile": profile.predict(clean.index),
        }
        expected_q = expected_quality(clean, predictions, tune_start, tune_end)
        fi_df = compute_feature_importance(
            gbm_model, clean, cfg, sample_rows=8000, n_repeats=3, seed=int(cfg["model"].get("seed", 42))
        )
        fi_rows = fi_df.to_dict(orient="records")

    notes: list[str] = []
    if (main_row["recall"] or 0.0) == 0.0:
        main_curve = curves.get(main_key, [])
        hitting = [c for c in main_curve if int(c["detected"]) > 0]
        if hitting:
            closest = min(hitting, key=lambda c: (c["fa_per_day"], -c["recall"]))
            notes.append(
                f"{main_key} at the ≤{target_fa:g} FA/day budget catches {main_row['detected']}/{main_row['n_events']} "
                f"injected surges (T={main_row['alert_threshold']:.2f}). Its cheapest point with any detection is "
                f"T={closest['threshold']:.2f}: {closest['detected']}/{closest['n_events']} detected at "
                f"{closest['fa_per_day']:.2f} FA/day (above budget)."
            )
    notes.append(
        "Holdout slice (2015-02-01 onward) is untouched by tune-slice tuning; final frozen-threshold evaluation is M13."
    )
    notes.append(decision)

    tuned_at = utc_now_iso()
    payload: dict[str, Any] = {
        "generated_at": tuned_at,
        "tuned_on": TUNE_SLICE,
        "holdout_used": False,
        "holdout_note": (
            "Holdout slice (2015-02-01 onward) untouched by tune-slice tuning; "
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
        "main_detector": main_key,
        "detector_order": detector_order,
        "model": {
            "type": chosen_model_type,
            "version": model_version,
            "artifact": _rel(gbm_path) if (gbm_path is not None and chosen_model_type == "gradient_boosting") else _rel(profile_path),
            "gbm_artifact_present": gbm_model is not None,
            "decision": decision,
        },
        "scores": rows,
        "detectors": {name: {**rows[name], "selected": selected_map.get(name)} for name in detector_order},
        "threshold_curves": curves,
        "expected_model_quality": expected_q,
        "feature_importance": fi_rows,
        "notes": notes,
    }

    if write_reports:
        payload["artifacts"] = write_results_reports(payload, cfg)
    if update_meta:
        _update_db_meta(cfg, payload, tuned_at, recovery_ratio)
    return payload


def _update_db_meta(cfg: Mapping[str, Any], payload: Mapping[str, Any], tuned_at: str, recovery_ratio: float) -> None:
    db_path = resolve_path(cfg["data"]["db_path"])
    init_db(db_path)
    conn = connect(db_path)
    try:
        main_key = payload["main_detector"]
        main = payload["scores"][main_key]
        baselines = {
            name: {
                "threshold": r["alert_threshold"],
                "recall": r["recall"],
                "false_alarms_per_day": r["false_alarms_per_day"],
                "median_delay_min": r["median_delay_min"],
            }
            for name, r in payload["scores"].items()
            if name != main_key
        }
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
                    "main_detector": main_key,
                    "model_type": payload["model"]["type"],
                    "model_version": payload["model"]["version"],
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
                    "baselines": baselines,
                    "decision": payload["model"]["decision"],
                },
            )
            set_meta(conn, "evaluation.tuned_slice", TUNE_SLICE)
            set_meta(conn, "evaluation.holdout_used", False)
            set_meta(conn, "evaluation.results", payload["scores"])
            set_meta(conn, "evaluation.main_detector", main_key)
            set_meta(conn, "evaluation.model_comparison", payload["model"])
            if payload.get("expected_model_quality") is not None:
                set_meta(conn, "evaluation.expected_model_quality", payload["expected_model_quality"])
            set_meta(conn, "evaluation.generated_at", tuned_at)
            if payload["model"]["type"] == "gradient_boosting":
                mcfg = cfg.get("model") or {}
                set_meta(conn, "model.type", "gradient_boosting")
                set_meta(conn, "model.version", payload["model"]["version"])
                set_meta(conn, "model.artifact_path", mcfg.get("artifact_path", "artifacts/gbm_model.joblib"))
    finally:
        conn.close()


# ------------------------------------------------------------------ reports


def _plot_feature_importance(rows: Sequence[Mapping[str, Any]], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(list(rows)).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(df) + 1.4), dpi=130)
    ax.barh(df["feature"], df["mae_increase_kw"], color="#2F6F4E", height=0.55)
    ax.set_xlabel("MAE increase when permuted (kW)", fontsize=8.5)
    ax.set_title("GBM feature importance — permutation on tune slice", fontsize=9.5, loc="left")
    ax.tick_params(labelsize=8, colors="#374151")
    ax.grid(True, axis="x", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#D1D5DB")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def write_results_reports(payload: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Write reports/results.json, results.csv, results.md, comparison plot (+ FI files)."""
    cfg = cfg or load_config()
    ecfg = cfg["evaluation"]
    json_path = resolve_path(ecfg.get("results_json", "reports/results.json"))
    csv_path = resolve_path(ecfg.get("results_csv", "reports/results.csv"))
    md_path = resolve_path(ecfg.get("results_md", "reports/results.md"))
    plot_path = resolve_path(ecfg.get("comparison_plot", "reports/baseline_comparison.png"))
    for p in (json_path, csv_path, md_path, plot_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    fi_rows = payload.get("feature_importance")
    fi_csv = fi_png = None
    artifacts: dict[str, str] = {}
    # write json/csv/md payload without the artifacts key to avoid recursion
    body = {k: v for k, v in payload.items() if k != "artifacts"}
    json_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

    order = list(payload.get("detector_order") or list(payload["scores"].keys()))
    rows = [payload["scores"][k] for k in order]
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    def _pct(v: Any) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    def _f(v: Any, nd: int = 2) -> str:
        return "—" if v is None else f"{v:.{nd}f}"

    lines = [
        "# Tune-slice evaluation results (M11/M12)",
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

    eq = payload.get("expected_model_quality")
    if eq:
        lines += [
            "",
            "## Expected-usage accuracy on clean tune data",
            "",
            "| Model | MAE (kW) | Median abs error (kW) | RMSE (kW) | Bias (kW) |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, m in eq.items():
            lines.append(
                f"| `{name}` | {m['mae_kw']:.4f} | {m['median_abs_kw']:.4f} | {m['rmse_kw']:.4f} | {m['bias_kw']:+.4f} |"
            )

    if fi_rows:
        lines += [
            "",
            "## GBM feature importance (permutation, tune slice sample)",
            "",
            "| Feature | MAE increase (kW) | Relative |",
            "|---|---:|---:|",
        ]
        for r in fi_rows[:8]:
            rel = "—" if r.get("relative_increase") is None else f"{r['relative_increase']:.2f}×"
            lines.append(f"| `{r['feature']}` | {r['mae_increase_kw']:.4f} | {rel} |")

    lines += ["", "Notes:"]
    for note in payload.get("notes", []) or []:
        lines.append(f"- {note}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    main_key = payload.get("main_detector") or order[0]
    _plot_comparison(rows, float(payload["target_false_alarms_per_day"]), plot_path, main_key)

    artifacts.update({"json": str(json_path), "csv": str(csv_path), "md": str(md_path), "plot": str(plot_path)})
    if fi_rows:
        fi_csv = json_path.parent / "feature_importance.csv"
        fi_png = json_path.parent / "feature_importance.png"
        pd.DataFrame(fi_rows).to_csv(fi_csv, index=False)
        _plot_feature_importance(fi_rows, fi_png)
        artifacts.update({"feature_importance_csv": str(fi_csv), "feature_importance_plot": str(fi_png)})
    return artifacts


def _plot_comparison(
    rows: Sequence[Mapping[str, Any]],
    budget: float,
    out_path: Path,
    main_detector: str | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [str(r["detector"]) for r in rows]
    recall = [0.0 if r["recall"] is None else float(r["recall"]) * 100.0 for r in rows]
    fa = [float(r["false_alarms_per_day"]) for r in rows]
    colors = ["#2F6F4E" if (main_detector is None and i == 0) or r["detector"] == main_detector else "#9CA3AF"
              for i, r in enumerate(rows)]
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
    ax2.set_xlim(0, max(budget * 2.2, max(fa + [0.0]) * 1.6, 0.5))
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
