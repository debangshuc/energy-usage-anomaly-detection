"""Tests for freeze attestation, guards, tier breakdown and final report rendering (M13)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.config import load_config
from energy_anomaly.evaluation import EvaluationError
from energy_anomaly.final_eval import (
    delay_summary,
    ensure_holdout_not_evaluated,
    file_sha256,
    freeze_model,
    render_final_report,
    tier_breakdown,
    verify_frozen,
)
from energy_anomaly.injection import InjectionEvent
from energy_anomaly.store import connect, get_meta, init_db, set_meta, ts_to_str

BASE = pd.Timestamp("2024-01-01 00:00:00")


def _t(m: int) -> pd.Timestamp:
    return BASE + pd.Timedelta(minutes=m)


def _tmp_cfg(tmp_path: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    db = tmp_path / "main.db"
    init_db(db)
    conn = connect(db)
    with conn:
        set_meta(conn, "detector.alert_threshold", 13.0)
        set_meta(conn, "detector.recovery_threshold", 6.5)
        set_meta(conn, "model.version", "hist-gbm-v1")
        set_meta(conn, "model.training", {"train_rows": 440661, "calibration_rows": 87082})
        set_meta(conn, "evaluation.holdout_used", False)
    conn.close()
    model_file = tmp_path / "gbm.joblib"
    model_file.write_bytes(b"fake-model-bytes")
    profile_file = tmp_path / "profile.json"
    profile_file.write_text("{}", encoding="utf-8")

    cfg["data"]["db_path"] = str(db)
    cfg["model"]["artifact_path"] = str(model_file)
    cfg["profile"]["artifact_path"] = str(profile_file)
    cfg["freeze"]["manifest_path"] = str(tmp_path / "freeze_manifest.json")
    cfg["freeze"]["final_results_json"] = str(tmp_path / "final_results.json")
    cfg["freeze"]["final_results_csv"] = str(tmp_path / "final_results.csv")
    cfg["freeze"]["final_results_md"] = str(tmp_path / "final_results.md")
    cfg["freeze"]["final_plot"] = str(tmp_path / "final_summary.png")
    return cfg


# ---------------------------------------------------------------- freeze


def test_freeze_creates_manifest_meta_and_is_idempotent(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    manifest = freeze_model(cfg)
    path = Path(cfg["freeze"]["manifest_path"])
    assert path.exists()
    assert manifest["model"]["version"] == "hist-gbm-v1"
    assert manifest["model"]["artifact_sha256"] == file_sha256(cfg["model"]["artifact_path"])
    assert manifest["detector"]["alert_threshold"] == 13.0
    assert manifest["detector"]["recovery_threshold"] == 6.5
    assert manifest["detector"]["persistence_readings"] == 2
    assert manifest["detector"]["detection_window_minutes"] == 5
    assert manifest["policy"]["freeze_before_holdout"] is True
    assert manifest["policy"]["retune_after_freeze"] is False
    assert manifest["policy"]["single_final_holdout_run"] is True
    assert manifest["data"]["holdout_homes"] == [2, 5]

    conn = connect(cfg["data"]["db_path"])
    try:
        assert get_meta(conn, "freeze.frozen") is True
        assert get_meta(conn, "freeze.frozen_at") == manifest["frozen_at"]
        assert get_meta(conn, "freeze.alert_threshold") == 13.0
        assert get_meta(conn, "freeze.recovery_threshold") == 6.5
        assert get_meta(conn, "freeze.artifact_sha256") == manifest["model"]["artifact_sha256"]
        assert get_meta(conn, "evaluation.holdout_evaluated") is False
    finally:
        conn.close()

    # idempotent second freeze returns the same manifest
    again = freeze_model(cfg)
    assert again["frozen_at"] == manifest["frozen_at"]
    assert json.loads(path.read_text(encoding="utf-8"))["frozen_at"] == manifest["frozen_at"]


def test_freeze_refuses_after_holdout_evaluated(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    conn = connect(cfg["data"]["db_path"])
    with conn:
        set_meta(conn, "evaluation.holdout_evaluated", True)
    conn.close()
    with pytest.raises(EvaluationError, match="already run"):
        freeze_model(cfg)
    assert not Path(cfg["freeze"]["manifest_path"]).exists()


def test_verify_frozen_passes_then_detects_tampering(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    manifest = freeze_model(cfg)
    conn = connect(cfg["data"]["db_path"])
    try:
        assert verify_frozen(cfg, conn)["frozen_at"] == manifest["frozen_at"]
        # 1) model artifact tampered
        model_file = Path(cfg["model"]["artifact_path"])
        original = model_file.read_bytes()
        model_file.write_bytes(b"tampered")
        with pytest.raises(EvaluationError, match="sha256 changed"):
            verify_frozen(cfg, conn)
        model_file.write_bytes(original)

        # 2) config hyperparameters changed after freeze
        cfg2 = copy.deepcopy(cfg)
        cfg2["model"]["params"]["max_iter"] = 81
        with pytest.raises(EvaluationError, match="params differs"):
            verify_frozen(cfg2, conn)

        # 3) thresholds changed in meta after freeze
        with conn:
            set_meta(conn, "detector.alert_threshold", 99.0)
        with pytest.raises(EvaluationError, match="alert_threshold differs"):
            verify_frozen(cfg, conn)
        with conn:
            set_meta(conn, "detector.alert_threshold", 13.0)

        # 4) missing freeze manifest
        Path(cfg["freeze"]["manifest_path"]).unlink()
        with pytest.raises(EvaluationError, match="manifest missing"):
            verify_frozen(cfg, conn)
    finally:
        conn.close()


def test_holdout_single_run_guard(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    conn = connect(cfg["data"]["db_path"])
    try:
        ensure_holdout_not_evaluated(conn)  # not evaluated yet -> ok
        with conn:
            set_meta(conn, "evaluation.holdout_evaluated", True)
        with pytest.raises(EvaluationError, match="single final holdout"):
            ensure_holdout_not_evaluated(conn)
        ensure_holdout_not_evaluated(conn, force=True)  # explicit override only
    finally:
        conn.close()


# ------------------------------------------------------------- helpers


def test_delay_summary_handles_values_and_empty():
    s = delay_summary([1.0, 2.0, 3.0, 4.0])
    assert s["median_delay_min"] == pytest.approx(2.5)
    assert s["delay_q1_min"] == pytest.approx(1.75)
    assert s["delay_q3_min"] == pytest.approx(3.25)
    assert s["mean_delay_min"] == pytest.approx(2.5)
    assert s["min_delay_min"] == 1.0 and s["max_delay_min"] == 4.0
    empty = delay_summary([])
    assert all(v is None for v in empty.values())


def _ev(eid, onset_min, dur, mag, dur_tier):
    return InjectionEvent(
        event_id=eid, slice="holdout", onset_ts=_t(onset_min), end_ts=_t(onset_min + dur - 1),
        duration_min=dur, source_home=1, source_appliance=4, appliance_label="Washer Dryer",
        source_episode_onset_ts="x", added_mean_kw=1.5, added_peak_kw=2.0,
        magnitude_tier=mag, duration_tier=dur_tier, profile_kw=tuple([1.5] * dur),
    )


def test_tier_breakdown_counts_detected_per_tier():
    events = [
        _ev(1, 10, 3, "small", "short"),    # detected (trigger onset+1)
        _ev(2, 40, 8, "medium", "medium"),  # missed (late trigger at onset+6, outside 5-min window)
        _ev(3, 80, 20, "large", "long"),    # detected (trigger onset+2)
    ]
    triggers = pd.DatetimeIndex([_t(11), _t(46), _t(82)])
    tb = tier_breakdown(triggers, events, window_minutes=5)
    assert tb["magnitude"]["small"] == {"total": 1, "detected": 1, "recall": 1.0}
    assert tb["magnitude"]["medium"] == {"total": 1, "detected": 0, "recall": 0.0}
    assert tb["magnitude"]["large"] == {"total": 1, "detected": 1, "recall": 1.0}
    assert tb["duration"]["short"]["detected"] == 1
    assert tb["duration"]["medium"]["detected"] == 0
    assert tb["duration"]["long"]["detected"] == 1
    assert tb["cells"]["small|short"]["recall"] == 1.0
    assert tb["cells"]["medium|medium"]["recall"] == 0.0
    assert tb["cells"]["large|long"]["recall"] == 1.0


# ------------------------------------------------------------- reports


def _synthetic_final_payload():
    base_ph = {
        "house": 1, "slice_start": "2015-02-01 00:00:00", "slice_end_inclusive": "2015-07-10 11:56:00",
        "days": 159.5, "valid_observations": 180000, "n_events": 60, "injection_manifest": "reports/injections/holdout_manifest.json",
        "detected": 12, "missed": 48, "recall": 0.2, "false_alarms": 120, "false_alarms_per_day": 0.752,
        "triggers_total": 130, "median_delay_min": 1.0, "delay_q1_min": 1.0, "delay_q3_min": 2.0,
        "mean_delay_min": 1.4, "min_delay_min": 1.0, "max_delay_min": 4.0, "delays_min": [1.0, 2.0],
        "by_tier": {
            "magnitude": {"small": {"total": 20, "detected": 1, "recall": 0.05},
                          "medium": {"total": 20, "detected": 4, "recall": 0.2},
                          "large": {"total": 20, "detected": 7, "recall": 0.35}},
            "duration": {"short": {"total": 20, "detected": 3, "recall": 0.15},
                         "medium": {"total": 20, "detected": 4, "recall": 0.2},
                         "long": {"total": 20, "detected": 5, "recall": 0.25}},
            "cells": {},
        },
        "clean_slice_flags_total": 140, "real_flags_sampled": 20,
    }
    unseen = {}
    for home, det, n, days in ((2, 3, 60, 116.3), (5, 9, 60, 155.7)):
        unseen[str(home)] = {
            "house": home, "slice_start": "2015-02-01 00:00:00", "slice_end_inclusive": "x",
            "days": days, "valid_observations": 100000, "n_events": n,
            "injection_manifest": f"reports/injections/unseen_house{home}_manifest.json",
            "detected": det, "missed": n - det, "recall": det / n, "false_alarms": 50,
            "false_alarms_per_day": 50 / days, "triggers_total": 50 + det,
            "median_delay_min": 1.0, "delay_q1_min": 1.0, "delay_q3_min": 1.5,
            "mean_delay_min": 1.2, "min_delay_min": 1.0, "max_delay_min": 2.0,
            "delays_min": [1.0], "tier_counts": {},
        }
    return {
        "generated_at": "2027-01-01T10:00:00Z",
        "run": "single final frozen-model evaluation after freeze attestation (no re-tuning)",
        "attestation": {
            "frozen_at": "2027-01-01T09:30:00Z", "freeze_tag": "v1.0-frozen",
            "freeze_manifest": "reports/freeze_manifest.json", "model_type": "gradient_boosting",
            "model_version": "hist-gbm-v1", "artifact_sha256": "a" * 64,
            "alert_threshold": 13.0, "recovery_threshold": 6.5, "persistence_readings": 2,
            "detection_window_minutes": 5, "target_false_alarms_per_day": 1.0,
            "retuned_after_freeze": False, "holdout_used_before_freeze": False, "single_run": True,
        },
        "primary_holdout": base_ph,
        "unseen_homes": unseen,
        "real_flag_review": {
            "review_csv": "reports/real_flag_review.csv", "reviewed": 20,
            "clean_slice_flags_total": 140, "review_md": "reports/real_flag_review.md",
            "categories": {"plausible appliance use": 14, "unexplained surge": 4, "data artefact": 2},
            "summary": "Most flags coincide with monitored high-power appliances.",
        },
        "notes": ["Note one.", "Note two."],
    }


def test_render_final_report_writes_json_csv_md_and_plot(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    payload = _synthetic_final_payload()
    artifacts = render_final_report(payload, cfg)
    for key in ("json", "csv", "md", "plot"):
        assert Path(artifacts[key]).exists(), key
    assert json.loads(Path(artifacts["json"]).read_text(encoding="utf-8"))["primary_holdout"]["detected"] == 12
    df = pd.read_csv(artifacts["csv"])
    assert len(df) == 3
    assert list(df["set"]) == ["primary_holdout", "unseen_house_2", "unseen_house_5"]
    assert {"recall", "false_alarms_per_day", "median_delay_min"} <= set(df.columns)
    assert df.loc[df["set"] == "primary_holdout", "recall"].iloc[0] == pytest.approx(0.2)
    md = Path(artifacts["md"]).read_text(encoding="utf-8")
    assert "Final frozen-model evaluation" in md
    assert "Freeze attestation" in md
    assert "Retuned after freeze: **False**" in md
    assert "Headline results" in md
    assert "unseen home (frozen model)" in md
    assert "12/60" in md and "20.0%" in md
    assert "plausible appliance use: **14**" in md
    assert "Most flags coincide with monitored high-power appliances." in md
    png = Path(artifacts["plot"]).read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000
