"""Freeze attestation and final frozen-model evaluation (M13).

Workflow
--------
1. ``freeze_model(cfg)`` — called BEFORE any holdout evaluation. Records the exact model
   artifact hash, thresholds, config and tune-slice provenance in SQLite ``meta`` and in
   ``reports/freeze_manifest.json``. Refuses if the holdout was already evaluated.
2. (commit + git tag ``v1.0-frozen``)
3. ``run_final_evaluation(cfg)`` — verifies the freeze (artifact hash + config match),
   refuses to run twice, then performs the single final holdout evaluation on House 1
   (60 injected real-appliance surges from ``holdout_manifest.json``) and scores the
   frozen model on unseen REFIT Homes 2 & 5 (fresh deterministic injections per home).
   No threshold or model change is performed anywhere in this module.

Reports: final_results.{json,csv,md}, final_summary.png, real_flag_review.csv.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from energy_anomaly.config import REPO_ROOT, load_config, resolve_path
from energy_anomaly.data import load_1min
from energy_anomaly.detector import trigger_times
from energy_anomaly.evaluation import (
    EvaluationError,
    chronological_slices,
    ensure_tuning_slice,
    metrics_from_triggers,
    prepare_tune_data,
    score_gbm,
    slice_days,
)
from energy_anomaly.injection import (
    InjectionEvent,
    apply_injections,
    build_episode_pool,
    events_from_manifest,
    select_injections,
)
from energy_anomaly.model import load_gradient_boost_model
from energy_anomaly.store import connect, get_meta, init_db, set_meta, ts_to_str, utc_now_iso

FREEZE_TAG_DEFAULT = "v1.0-frozen"
HOUSE1_APPLIANCE_LABELS = {
    1: "Fridge",
    2: "Freezer (1)",
    3: "Freezer (2)",
    4: "Washer Dryer",
    5: "Washing Machine",
    6: "Dishwasher",
    7: "Computer",
    8: "Television Site",
    9: "Electric Heater",
}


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


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _freeze_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("freeze") or {})


# ------------------------------------------------------------------- freeze


def _frozen_snapshot(cfg: Mapping[str, Any], conn: Any) -> dict[str, Any]:
    mcfg = cfg.get("model") or {}
    dcfg = cfg.get("detector") or {}
    ecfg = cfg.get("evaluation") or {}
    icfg = cfg.get("injection") or {}
    artifact = resolve_path(mcfg.get("artifact_path", "artifacts/gbm_model.joblib"))
    if not artifact.exists():
        raise EvaluationError(f"model artifact missing at {artifact}; run scripts/train_gbm.py first")
    profile_artifact = resolve_path((cfg.get("profile") or {}).get("artifact_path", "artifacts/seasonal_profile.json"))
    thresholds = {
        "alert_threshold": get_meta(conn, "detector.alert_threshold", dcfg.get("alert_threshold")),
        "recovery_threshold": get_meta(conn, "detector.recovery_threshold", dcfg.get("recovery_threshold")),
        "recovery_ratio": float(dcfg.get("recovery_ratio", 0.5)),
        "persistence_readings": int(dcfg.get("persistence_readings", 2)),
        "detection_window_minutes": int(dcfg.get("detection_window_minutes", 5)),
    }
    if thresholds["alert_threshold"] is None or thresholds["recovery_threshold"] is None:
        raise EvaluationError("detector thresholds missing in meta/config; run scripts/evaluate.py first")
    thresholds["alert_threshold"] = float(thresholds["alert_threshold"])
    thresholds["recovery_threshold"] = float(thresholds["recovery_threshold"])

    tuning = get_meta(conn, "detector.tuning", {}) or {}
    tune_results = get_meta(conn, "evaluation.results", {}) or {}
    snapshot = {
        "model": {
            "type": mcfg.get("type", "gradient_boosting"),
            "version": str(get_meta(conn, "model.version", mcfg.get("version", "hist-gbm-v1"))),
            "artifact": _rel(artifact),
            "artifact_sha256": file_sha256(artifact),
            "artifact_bytes": artifact.stat().st_size,
            "params": dict(mcfg.get("params") or {}),
            "features": list(mcfg.get("features") or []),
            "spread": dict(mcfg.get("spread") or {}),
            "train_fraction": float(mcfg.get("train_fraction", 0.85)),
            "train_rows": (get_meta(conn, "model.training", {}) or {}).get("train_rows"),
            "calibration_rows": (get_meta(conn, "model.training", {}) or {}).get("calibration_rows"),
        },
        "profile_baseline": {
            "version": "seasonal-profile-v1",
            "artifact": _rel(profile_artifact),
            "artifact_sha256": file_sha256(profile_artifact) if profile_artifact.exists() else None,
        },
        "detector": thresholds,
        "evaluation": {
            "target_false_alarms_per_day": float(ecfg.get("target_false_alarms_per_day", 1.0)),
            "seed": int(icfg.get("seed", 42)),
            "tune_slice": (tune_results or {}).get("tune_slice"),
        },
        "split": {
            "fit_end": str(cfg["split"]["fit_end"]),
            "tune_end": str(cfg["split"]["tune_end"]),
        },
        "data": {
            "primary_home": int(cfg["data"]["primary_home"]),
            "holdout_homes": [int(h) for h in cfg["data"]["holdout_homes"]],
            "holdout_manifest": _rel(resolve_path(icfg["manifest_dir"]) / "holdout_manifest.json"),
        },
        "policy": {
            "holdout_used_for_tuning": False,
            "freeze_before_holdout": True,
            "retune_after_freeze": False,
            "single_final_holdout_run": True,
        },
    }
    return {"snapshot": snapshot, "tuning": tuning, "tune_results": tune_results}


def freeze_model(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Freeze model + thresholds before holdout evaluation (idempotent if unchanged)."""
    cfg = cfg or load_config()
    fcfg = _freeze_cfg(cfg)
    manifest_path = resolve_path(fcfg.get("manifest_path", "reports/freeze_manifest.json"))
    db_path = resolve_path(cfg["data"]["db_path"])
    init_db(db_path)
    conn = connect(db_path)
    try:
        if get_meta(conn, "evaluation.holdout_evaluated") is True:
            raise EvaluationError(
                "holdout evaluation has already run; freezing now would be too late (M13 requires freeze first)"
            )
        if manifest_path.exists() and get_meta(conn, "freeze.frozen") is True:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            current = _frozen_snapshot(cfg, conn)
            if (
                existing.get("model", {}).get("artifact_sha256") == current["snapshot"]["model"]["artifact_sha256"]
                and existing.get("detector") == current["snapshot"]["detector"]
            ):
                return existing
            raise EvaluationError("a different freeze already exists; refusing to overwrite it")

        current = _frozen_snapshot(cfg, conn)
        frozen_at = utc_now_iso()
        manifest = {
            "schema": 1,
            "freeze_tag": str(fcfg.get("freeze_tag", FREEZE_TAG_DEFAULT)),
            "frozen_at": frozen_at,
            "statement": (
                "Model artifact and alert thresholds are frozen BEFORE any holdout evaluation. "
                "No tuning, threshold change or feature change may happen after this point."
            ),
            **current["snapshot"],
            "tune_provenance": {
                "tuned_on": "tune",
                "tuning_summary": current["tuning"],
                "tune_results": current["tune_results"],
            },
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
        with conn:
            set_meta(conn, "freeze.frozen", True)
            set_meta(conn, "freeze.frozen_at", frozen_at)
            set_meta(conn, "freeze.freeze_tag", manifest["freeze_tag"])
            set_meta(conn, "freeze.manifest_path", _rel(manifest_path))
            set_meta(conn, "freeze.alert_threshold", manifest["detector"]["alert_threshold"])
            set_meta(conn, "freeze.recovery_threshold", manifest["detector"]["recovery_threshold"])
            set_meta(conn, "freeze.model_version", manifest["model"]["version"])
            set_meta(conn, "freeze.artifact_sha256", manifest["model"]["artifact_sha256"])
            set_meta(conn, "freeze.holdout_evaluated_before_freeze", False)
            set_meta(conn, "evaluation.holdout_evaluated", False)
        return manifest
    finally:
        conn.close()


def verify_frozen(cfg: Mapping[str, Any] | None = None, conn: Any = None) -> dict[str, Any]:
    """Verify the freeze manifest against SQLite meta and the current config/artifact."""
    cfg = cfg or load_config()
    fcfg = _freeze_cfg(cfg)
    manifest_path = resolve_path(fcfg.get("manifest_path", "reports/freeze_manifest.json"))
    if not manifest_path.exists():
        raise EvaluationError(f"freeze manifest missing at {manifest_path}; run scripts/freeze_model.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    own_conn = conn is None
    if conn is None:
        conn = connect(resolve_path(cfg["data"]["db_path"]))
    try:
        if get_meta(conn, "freeze.frozen") is not True:
            raise EvaluationError("SQLite meta does not record a freeze; run scripts/freeze_model.py first")
        if str(get_meta(conn, "freeze.frozen_at")) != str(manifest.get("frozen_at")):
            raise EvaluationError("freeze.frozen_at in meta does not match the freeze manifest")
        if get_meta(conn, "evaluation.holdout_used") is True and get_meta(conn, "freeze.holdout_evaluated_before_freeze"):
            raise EvaluationError("holdout was used before freeze; frozen evaluation invalid")
        current = _frozen_snapshot(cfg, conn)["snapshot"]
        mismatches: list[str] = []
        if current["model"]["artifact_sha256"] != manifest["model"]["artifact_sha256"]:
            mismatches.append("model artifact sha256 changed")
        if current["model"]["version"] != manifest["model"]["version"]:
            mismatches.append("model version changed")
        for key in ("alert_threshold", "recovery_threshold", "recovery_ratio", "persistence_readings", "detection_window_minutes"):
            if current["detector"].get(key) != manifest["detector"].get(key):
                mismatches.append(f"detector.{key} differs from freeze")
        for key in ("type", "version", "params", "features", "spread", "train_fraction"):
            if current["model"].get(key) != manifest["model"].get(key):
                mismatches.append(f"model.{key} differs from freeze")
        if current["evaluation"].get("target_false_alarms_per_day") != manifest["evaluation"].get("target_false_alarms_per_day"):
            mismatches.append("evaluation.target_false_alarms_per_day differs from freeze")
        if current["split"] != manifest["split"]:
            mismatches.append("split boundaries differ from freeze")
        if current["data"]["holdout_homes"] != manifest["data"]["holdout_homes"]:
            mismatches.append("holdout_homes differ from freeze")
        if mismatches:
            raise EvaluationError("frozen configuration mismatch: " + "; ".join(mismatches))
        return manifest
    finally:
        if own_conn:
            conn.close()


def ensure_holdout_not_evaluated(conn: Any, force: bool = False) -> None:
    """Single final holdout run guard."""
    if get_meta(conn, "evaluation.holdout_evaluated") is True and not force:
        raise EvaluationError(
            "the single final holdout evaluation has already been run; refusing to run it again "
            "(no re-runs / no post-freeze tuning)"
        )


# ------------------------------------------------------------- metrics helpers


def delay_summary(delays: Sequence[float]) -> dict[str, Any]:
    if not delays:
        return {
            "median_delay_min": None, "delay_q1_min": None, "delay_q3_min": None,
            "mean_delay_min": None, "min_delay_min": None, "max_delay_min": None,
        }
    arr = np.asarray(list(delays), dtype="float64")
    return {
        "median_delay_min": float(np.median(arr)),
        "delay_q1_min": float(np.percentile(arr, 25)),
        "delay_q3_min": float(np.percentile(arr, 75)),
        "mean_delay_min": round(float(arr.mean()), 3),
        "min_delay_min": float(arr.min()),
        "max_delay_min": float(arr.max()),
    }


def tier_breakdown(triggers: pd.DatetimeIndex, events: Sequence[InjectionEvent], window_minutes: int = 5) -> dict[str, Any]:
    """Detected/total per magnitude tier, duration tier and combined cell."""
    window = pd.Timedelta(minutes=int(window_minutes))
    trig = pd.DatetimeIndex(triggers).sort_values()
    mag: dict[str, dict[str, Any]] = {}
    dur: dict[str, dict[str, Any]] = {}
    cells: dict[str, dict[str, Any]] = {}
    for ev in events:
        lo = _naive(ev.onset_ts)
        hi = min(lo + window, _naive(ev.end_ts))
        detected = bool(((trig >= lo) & (trig <= hi)).any())
        for bucket, key in (
            (mag, ev.magnitude_tier),
            (dur, ev.duration_tier),
            (cells, f"{ev.magnitude_tier}|{ev.duration_tier}"),
        ):
            entry = bucket.setdefault(key, {"total": 0, "detected": 0})
            entry["total"] += 1
            entry["detected"] += int(detected)
    def _finish(bucket: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {
            k: {**v, "recall": (v["detected"] / v["total"]) if v["total"] else None}
            for k, v in bucket.items()
        }
    return {"magnitude": _finish(mag), "duration": _finish(dur), "cells": _finish(cells)}


# ------------------------------------------------------------ real flag review


def collect_real_flag_rows(
    clean_triggers: pd.DatetimeIndex,
    aggregate: pd.Series,
    clean_scores: pd.Series,
    model: Any,
    injected_events: Sequence[InjectionEvent],
    n_review: int = 20,
) -> pd.DataFrame:
    """Context table for real (clean-series) holdout flags, evenly sampled for review."""
    triggers = pd.DatetimeIndex(clean_triggers).sort_values()
    if len(triggers) == 0:
        return pd.DataFrame(
            columns=[
                "flag_id", "ts", "actual_kw", "expected_kw", "spread_kw", "score",
                "aggregate_prev_kw", "aggregate_next_kw", "local_max_kw", "top_appliances",
                "overlaps_injected_event", "near_gap",
            ]
        )
    k = min(int(n_review), len(triggers))
    picks = np.unique(np.round(np.linspace(0, len(triggers) - 1, k)).astype(int))
    selected = triggers[picks]

    pred = model.predict(aggregate)
    expected = pd.Series(pred["expected_kw"].to_numpy(dtype="float64"), index=pred.index)
    spread = pd.Series(pred["spread_kw"].to_numpy(dtype="float64"), index=pred.index)

    # appliance context comes from the primary home's tracked frame (with appliance columns)
    app_df = load_1min(1)
    app_labels = HOUSE1_APPLIANCE_LABELS
    event_windows = [(_naive(e.onset_ts), _naive(e.end_ts)) for e in injected_events]

    rows = []
    for i, ts in enumerate(selected, start=1):
        actual = float(aggregate.loc[ts]) if ts in aggregate.index else float("nan")
        prev_ts = ts - pd.Timedelta(minutes=1)
        next_ts = ts + pd.Timedelta(minutes=1)
        local = aggregate.loc[ts - pd.Timedelta(minutes=5) : ts + pd.Timedelta(minutes=5)]
        local_max = float(local.max()) if local.notna().any() else float("nan")
        win = app_df.loc[ts - pd.Timedelta(minutes=2) : ts + pd.Timedelta(minutes=2)]
        active = []
        for col in app_df.columns:
            if not col.startswith("appliance"):
                continue
            try:
                num = int(col.replace("appliance", "").replace("_kw", ""))
            except ValueError:
                continue
            if len(win) and win[col].notna().any():
                peak = float(win[col].max())
                if peak >= 0.2:
                    active.append((peak, app_labels.get(num, col)))
        active.sort(reverse=True)
        top_txt = "; ".join(f"{name} {peak:.2f} kW" for peak, name in active[:3]) or "none ≥0.20 kW"
        overlaps = any(lo <= ts <= hi for lo, hi in event_windows)
        near_gap = bool(
            pd.isna(aggregate.get(prev_ts, np.nan)) or pd.isna(aggregate.get(next_ts, np.nan))
        )
        rows.append(
            {
                "flag_id": i,
                "ts": ts_to_str(ts),
                "actual_kw": round(actual, 3),
                "expected_kw": round(float(expected.loc[ts]), 3),
                "spread_kw": round(float(spread.loc[ts]), 3),
                "score": round(float(clean_scores.loc[ts]), 2),
                "aggregate_prev_kw": round(float(aggregate.get(prev_ts, np.nan)), 3),
                "aggregate_next_kw": round(float(aggregate.get(next_ts, np.nan)), 3),
                "local_max_kw": round(local_max, 3),
                "top_appliances": top_txt,
                "overlaps_injected_event": bool(overlaps),
                "near_gap": near_gap,
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------- final evaluation


def run_final_evaluation(cfg: Mapping[str, Any] | None = None, force: bool = False) -> dict[str, Any]:
    """Single frozen evaluation: House 1 holdout + unseen Homes 2 & 5 + real flag sample."""
    cfg = cfg or load_config()
    fcfg = _freeze_cfg(cfg)
    db_path = resolve_path(cfg["data"]["db_path"])
    init_db(db_path)
    conn = connect(db_path)
    try:
        manifest = verify_frozen(cfg, conn)
        ensure_holdout_not_evaluated(conn, force=force)
        T = float(manifest["detector"]["alert_threshold"])
        R = float(manifest["detector"]["recovery_threshold"])
        persistence = int(manifest["detector"]["persistence_readings"])
        window = int(manifest["detector"]["detection_window_minutes"])
        seed = int(manifest["evaluation"]["seed"])
        budget = float(manifest["evaluation"]["target_false_alarms_per_day"])
        mcfg = cfg["model"]
        model = load_gradient_boost_model(resolve_path(mcfg["artifact_path"]))
        if model.model_version != manifest["model"]["version"]:
            raise EvaluationError("loaded model version does not match freeze manifest")
        fit_end = _naive(cfg["split"]["fit_end"])
        tune_end = _naive(cfg["split"]["tune_end"])
        primary = int(cfg["data"]["primary_home"])

        # ---------------- primary home holdout (with 60 injected events)
        aggregate = load_1min(primary)["aggregate_kw"].astype("float64")
        aggregate.index.name = "ts"
        slices = chronological_slices(cfg, aggregate.index.min(), aggregate.index.max())
        hold_start, hold_end_excl = slices["holdout"]
        days_hold = slice_days(hold_start, hold_end_excl)
        hold_mask = (aggregate.index >= hold_start) & (aggregate.index < hold_end_excl)

        manifest_path = resolve_path(cfg["injection"]["manifest_dir"]) / "holdout_manifest.json"
        if not manifest_path.exists():
            raise EvaluationError(f"holdout manifest missing at {manifest_path}; run scripts/inject.py first")
        hold_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if hold_manifest.get("slice") != "holdout":
            raise EvaluationError("holdout manifest has wrong slice label")
        events = events_from_manifest(hold_manifest)
        for ev in events:
            if ev.onset_ts < hold_start or ev.end_ts >= hold_end_excl:
                raise EvaluationError(f"holdout event {ev.event_id} lies outside the holdout slice")
        injected = apply_injections(aggregate, events, fit_end=fit_end)
        scores_inj = score_gbm(model, injected)[hold_mask]
        triggers = trigger_times(scores_inj, T, persistence=persistence)
        events_df = pd.DataFrame(
            {"onset_ts": [e.onset_ts for e in events], "end_ts": [e.end_ts for e in events]}
        )
        metrics = metrics_from_triggers(triggers, events_df, days_hold, window_minutes=window)
        delays = metrics["delays_min"]
        primary_result = {
            "house": primary,
            "slice_start": ts_to_str(hold_start),
            "slice_end_inclusive": ts_to_str(hold_end_excl - pd.Timedelta(minutes=1)),
            "days": round(days_hold, 4),
            "valid_observations": int(aggregate[hold_mask].notna().sum()),
            "n_events": len(events),
            "injection_manifest": _rel(manifest_path),
            "detected": metrics["detected"],
            "missed": metrics["missed"],
            "recall": None if metrics["recall"] is None else round(float(metrics["recall"]), 4),
            "false_alarms": metrics["false_alarms"],
            "false_alarms_per_day": round(float(metrics["false_alarms_per_day"]), 4),
            "triggers_total": metrics["triggers_total"],
            "delays_min": delays,
            **delay_summary(delays),
            "by_tier": tier_breakdown(triggers, events, window_minutes=window),
        }

        # real (non-injected) flags on the clean holdout series
        scores_clean_full = score_gbm(model, aggregate)
        clean_triggers = trigger_times(scores_clean_full[hold_mask], T, persistence=persistence)
        n_review = int(fcfg.get("real_flag_count", 20))
        flag_rows = collect_real_flag_rows(clean_triggers, aggregate, scores_clean_full, model, events, n_review=n_review)
        review_csv = resolve_path(fcfg.get("real_flag_review_csv", "reports/real_flag_review.csv"))
        review_csv.parent.mkdir(parents=True, exist_ok=True)
        flag_rows.to_csv(review_csv, index=False)
        primary_result["clean_slice_flags_total"] = int(len(clean_triggers))
        primary_result["real_flags_sampled"] = int(len(flag_rows))

        # ---------------- unseen homes (2 & 5): frozen model + frozen thresholds
        pool = build_episode_pool(cfg)
        unseen: dict[str, Any] = {}
        unseen_dir = resolve_path(fcfg.get("unseen_manifest_dir", cfg["injection"]["manifest_dir"]))
        unseen_dir.mkdir(parents=True, exist_ok=True)
        for home in [int(h) for h in cfg["data"]["holdout_homes"]]:
            agg_h = load_1min(home)["aggregate_kw"].astype("float64")
            agg_h.index.name = "ts"
            slices_h = chronological_slices(cfg, agg_h.index.min(), agg_h.index.max())
            h_start, h_end_excl = slices_h["holdout"]
            mask_h = (agg_h.index >= h_start) & (agg_h.index < h_end_excl)
            days_h = slice_days(h_start, h_end_excl)
            rng = np.random.default_rng(seed + int(home))
            events_h = select_injections("holdout", agg_h, pool, cfg, rng=rng)
            inj_h = apply_injections(agg_h, events_h, fit_end=fit_end)
            scores_h = score_gbm(model, inj_h)[mask_h]
            triggers_h = trigger_times(scores_h, T, persistence=persistence)
            events_df_h = pd.DataFrame(
                {"onset_ts": [e.onset_ts for e in events_h], "end_ts": [e.end_ts for e in events_h]}
            )
            metrics_h = metrics_from_triggers(triggers_h, events_df_h, days_h, window_minutes=window)
            delays_h = metrics_h["delays_min"]
            # save deterministic manifest for the unseen-home injections (post-freeze evaluation data)
            tier_counts_h: dict[str, Any] = {"magnitude": {}, "duration": {}, "cells": {}}
            for ev in events_h:
                for bucket, key in (
                    (tier_counts_h["magnitude"], ev.magnitude_tier),
                    (tier_counts_h["duration"], ev.duration_tier),
                    (tier_counts_h["cells"], f"{ev.magnitude_tier}|{ev.duration_tier}"),
                ):
                    bucket[key] = bucket.get(key, 0) + 1
            man_h = {
                "slice": "holdout",
                "home": int(home),
                "role": "unseen holdout home",
                "seed": seed + int(home),
                "generated_at": utc_now_iso(),
                "slice_start": ts_to_str(h_start),
                "slice_end": ts_to_str(h_end_excl - pd.Timedelta(minutes=1)),
                "n_events": len(events_h),
                "tier_counts": tier_counts_h,
                "events": [e.to_dict() for e in events_h],
            }
            man_path = unseen_dir / f"unseen_house{home}_manifest.json"
            man_path.write_text(json.dumps(man_h, indent=2) + "\n", encoding="utf-8")
            unseen[str(home)] = {
                "house": int(home),
                "slice_start": ts_to_str(h_start),
                "slice_end_inclusive": ts_to_str(h_end_excl - pd.Timedelta(minutes=1)),
                "days": round(days_h, 4),
                "valid_observations": int(agg_h[mask_h].notna().sum()),
                "n_events": len(events_h),
                "injection_manifest": _rel(man_path),
                "detected": metrics_h["detected"],
                "missed": metrics_h["missed"],
                "recall": None if metrics_h["recall"] is None else round(float(metrics_h["recall"]), 4),
                "false_alarms": metrics_h["false_alarms"],
                "false_alarms_per_day": round(float(metrics_h["false_alarms_per_day"]), 4),
                "triggers_total": metrics_h["triggers_total"],
                "delays_min": delays_h,
                **delay_summary(delays_h),
                "tier_counts": tier_counts_h,
            }

        evaluated_at = utc_now_iso()
        payload: dict[str, Any] = {
            "generated_at": evaluated_at,
            "run": "single final frozen-model evaluation after freeze attestation (no re-tuning)",
            "attestation": {
                "frozen_at": manifest["frozen_at"],
                "freeze_tag": manifest.get("freeze_tag", FREEZE_TAG_DEFAULT),
                "freeze_manifest": _rel(resolve_path(fcfg.get("manifest_path", "reports/freeze_manifest.json"))),
                "model_type": manifest["model"]["type"],
                "model_version": model.model_version,
                "artifact_sha256": manifest["model"]["artifact_sha256"],
                "alert_threshold": T,
                "recovery_threshold": R,
                "persistence_readings": persistence,
                "detection_window_minutes": window,
                "target_false_alarms_per_day": budget,
                "retuned_after_freeze": False,
                "holdout_used_before_freeze": False,
                "single_run": True,
            },
            "primary_holdout": primary_result,
            "unseen_homes": unseen,
            "real_flag_review": {
                "review_csv": _rel(review_csv),
                "reviewed": int(len(flag_rows)),
                "clean_slice_flags_total": int(len(clean_triggers)),
                "note": "Flags are clean-series triggers in the holdout period (no injections applied).",
            },
            "notes": [
                "Thresholds and model artifact were frozen before this evaluation (reports/freeze_manifest.json, tag v1.0-frozen).",
                "No threshold, feature or model tuning was performed in this evaluation.",
                "False alarms = frozen-threshold triggers overlapping no injected event window; FA/day uses calendar days of each evaluated slice.",
                "Unseen homes (2 & 5) were scored with the frozen House-1 model and thresholds, with no domain adaptation.",
            ],
        }
        # merge hand review summary if it already exists (authored after inspecting the CSV)
        review_json_path = resolve_path(fcfg.get("real_flag_review_json", "reports/real_flag_review.json"))
        if review_json_path.exists():
            try:
                review = json.loads(review_json_path.read_text(encoding="utf-8"))
                payload["real_flag_review"].update(
                    {
                        "review_md": _rel(resolve_path(fcfg.get("real_flag_review_md", "reports/real_flag_review.md"))),
                        "reviewed": review.get("reviewed", payload["real_flag_review"]["reviewed"]),
                        "categories": review.get("categories", {}),
                        "summary": review.get("summary", ""),
                    }
                )
            except ValueError:
                pass

        artifacts = render_final_report(payload, cfg)
        payload["artifacts"] = artifacts
        with conn:
            set_meta(conn, "evaluation.holdout_evaluated", True)
            set_meta(conn, "evaluation.holdout_evaluated_at", evaluated_at)
            set_meta(conn, "evaluation.holdout_results", primary_result)
            set_meta(conn, "evaluation.unseen_homes_results", unseen)
            set_meta(conn, "evaluation.final_attestation", payload["attestation"])
        return payload
    finally:
        conn.close()


# ------------------------------------------------------------------- reports


def render_final_report(payload: Mapping[str, Any], cfg: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Write final_results.{json,csv,md} and the final summary plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = cfg or load_config()
    fcfg = _freeze_cfg(cfg)
    json_path = resolve_path(fcfg.get("final_results_json", "reports/final_results.json"))
    csv_path = resolve_path(fcfg.get("final_results_csv", "reports/final_results.csv"))
    md_path = resolve_path(fcfg.get("final_results_md", "reports/final_results.md"))
    plot_path = resolve_path(fcfg.get("final_plot", "reports/final_summary.png"))
    for p in (json_path, csv_path, md_path, plot_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    body = {k: v for k, v in payload.items() if k != "artifacts"}
    json_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

    def _row(set_name: str, group: str, r: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "set": set_name,
            "group": group,
            "house": r["house"],
            "slice_start": r["slice_start"],
            "slice_end_inclusive": r["slice_end_inclusive"],
            "days": r["days"],
            "valid_observations": r["valid_observations"],
            "n_events": r["n_events"],
            "detected": r["detected"],
            "missed": r["missed"],
            "recall": r["recall"],
            "false_alarms": r["false_alarms"],
            "false_alarms_per_day": r["false_alarms_per_day"],
            "median_delay_min": r["median_delay_min"],
            "delay_q1_min": r["delay_q1_min"],
            "delay_q3_min": r["delay_q3_min"],
            "mean_delay_min": r["mean_delay_min"],
            "triggers_total": r["triggers_total"],
        }

    ph = payload["primary_holdout"]
    rows = [_row("primary_holdout", "House 1 (primary, injected holdout)", ph)]
    for home_key in sorted(payload["unseen_homes"], key=lambda k: int(k)):
        rows.append(_row(f"unseen_house_{home_key}", "unseen home (frozen model)", payload["unseen_homes"][home_key]))
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    def _pct(v: Any) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    def _f(v: Any, nd: int = 2) -> str:
        return "—" if v is None else f"{v:.{nd}f}"

    att = payload["attestation"]
    budget = float(att["target_false_alarms_per_day"])
    lines = [
        "# Final frozen-model evaluation (M13)",
        "",
        f"Generated {payload['generated_at']} · single final run after freeze · **no re-tuning after freeze**",
        "",
        "## Freeze attestation",
        "",
        f"- Frozen at **{att['frozen_at']}**, tag `{att['freeze_tag']}`, manifest `{att['freeze_manifest']}`.",
        f"- Model: **{att['model_type']} / {att['model_version']}**, artifact SHA-256 `{att['artifact_sha256'][:16]}…`.",
        f"- Frozen thresholds: alert **{att['alert_threshold']:.2f}**, recovery **{att['recovery_threshold']:.2f}**, "
        f"persistence {att['persistence_readings']}, detection window {att['detection_window_minutes']} min, "
        f"budget ≤ {budget:g} FA/day.",
        f"- Retuned after freeze: **{att['retuned_after_freeze']}** · holdout used before freeze: **{att['holdout_used_before_freeze']}** · single run: **{att['single_run']}**.",
        "",
        "## Headline results",
        "",
        "| Evaluation set | House | Days | Events | Recall | False alarms (/day) | Median delay (min) | IQR (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['group']} | {r['house']} | {r['days']:.1f} | {r['detected']}/{r['n_events']} | "
            f"{_pct(r['recall'])} | {r['false_alarms']} ({r['false_alarms_per_day']:.3f}/day) | "
            f"{_f(r['median_delay_min'], 2)} | {_f(r['delay_q1_min'], 1)}–{_f(r['delay_q3_min'], 1)} |"
        )

    lines += [
        "",
        f"Primary holdout (House {ph['house']}): {ph['slice_start']} → {ph['slice_end_inclusive']} "
        f"({ph['days']:.1f} days, {ph['valid_observations']} valid minutes, {ph['n_events']} injected real-appliance surges "
        f"from `{ph['injection_manifest']}`).",
        "",
        "### Primary holdout recall by tier",
        "",
        "| Magnitude tier | Detected / total | Recall |",
        "|---|---:|---:|",
    ]
    for tier, m in ph["by_tier"]["magnitude"].items():
        lines.append(f"| {tier} | {m['detected']}/{m['total']} | {_pct(m['recall'])} |")
    lines += ["", "| Duration tier | Detected / total | Recall |", "|---|---:|---:|"]
    for tier, m in ph["by_tier"]["duration"].items():
        lines.append(f"| {tier} | {m['detected']}/{m['total']} | {_pct(m['recall'])} |")

    review = payload.get("real_flag_review") or {}
    lines += [
        "",
        "## Real (non-injected) flags — hand review",
        "",
        f"Holdout clean-series flags at the frozen threshold: **{ph.get('clean_slice_flags_total', '—')}** total; "
        f"**{review.get('reviewed', '—')}** evenly sampled and inspected (see `{review.get('review_md', 'reports/real_flag_review.md')}`"
        f"{', raw context `' + str(review.get('review_csv')) + '`' if review.get('review_csv') else ''}).",
    ]
    for cat, count in (review.get("categories") or {}).items():
        lines.append(f"- {cat}: **{count}**")
    if review.get("summary"):
        lines += ["", str(review["summary"])]

    lines += ["", "## Notes", ""]
    for note in payload.get("notes", []) or []:
        lines.append(f"- {note}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # --- summary figure: recall & FA/day per evaluation set
    labels = [f"House {r['house']} — {'holdout' if r['set'] == 'primary_holdout' else 'unseen'}" for r in rows]
    recall = [0.0 if r["recall"] is None else float(r["recall"]) * 100.0 for r in rows]
    fa = [float(r["false_alarms_per_day"]) for r in rows]
    colors = ["#2F6F4E"] + ["#9CA3AF"] * (len(rows) - 1)
    y = np.arange(len(rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 0.9 * len(rows) + 2.2), dpi=130, sharey=True)
    ax1.barh(y, recall, color=colors, height=0.55)
    ax1.set_yticks(y, labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Event recall (%)", fontsize=8.5)
    ax1.set_title("Frozen model — recall of injected surges", fontsize=9.5, loc="left")
    for yi, val, r in zip(y, recall, rows):
        delay = "n/a" if r["median_delay_min"] is None else f"{r['median_delay_min']:.1f} min"
        ax1.text(min(val + 2, 100), yi, f"{val:.1f}% ({r['detected']}/{r['n_events']}) · delay {delay}", va="center", fontsize=7.5)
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
    fig.suptitle(
        f"Final evaluation — frozen {att['model_version']} at thresholds {att['alert_threshold']:.1f} / {att['recovery_threshold']:.1f}",
        fontsize=10, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(plot_path, facecolor="white")
    plt.close(fig)

    return {"json": str(json_path), "csv": str(csv_path), "md": str(md_path), "plot": str(plot_path)}
