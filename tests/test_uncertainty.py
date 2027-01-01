"""Tests for bootstrap uncertainty statistics and the v1 supplementary report (M19)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from energy_anomaly.config import REPO_ROOT, load_config
from energy_anomaly.uncertainty import (
    NOISE_NOTE,
    bootstrap_median_ci,
    bootstrap_rate_ci,
    bootstrap_recall_ci,
    build_uncertainty_report,
    render_uncertainty_markdown,
    write_uncertainty_report,
)


def test_bootstrap_recall_ci_hand_crafted():
    ci = bootstrap_recall_ci(60, 17, n_boot=4000, seed=1)
    est = 17 / 60
    assert ci["estimate"] == pytest.approx(est)
    assert 0.10 < ci["ci_low"] < est < ci["ci_high"] < 0.50
    assert ci["n_events"] == 60 and ci["detected"] == 17 and ci["n_boot"] == 4000
    assert ci["level"] == 0.95
    # deterministic for a fixed seed (percentile bounds may coincide across seeds because
    # the binomial counts are discrete; only the recorded seed differs)
    assert bootstrap_recall_ci(60, 17, n_boot=4000, seed=1) == ci
    other = bootstrap_recall_ci(60, 17, n_boot=4000, seed=2)
    assert other["seed"] == 2 and other["estimate"] == ci["estimate"]
    assert 0.10 < other["ci_low"] <= other["ci_high"] < 0.50

    # edges collapse to point intervals
    zero = bootstrap_recall_ci(60, 0, n_boot=500, seed=1)
    assert zero["estimate"] == 0.0 and zero["ci_low"] == 0.0 and zero["ci_high"] == 0.0
    full = bootstrap_recall_ci(60, 60, n_boot=500, seed=1)
    assert full["estimate"] == 1.0 and full["ci_low"] == 1.0 and full["ci_high"] == 1.0

    with pytest.raises(ValueError):
        bootstrap_recall_ci(0, 0)
    with pytest.raises(ValueError):
        bootstrap_recall_ci(60, 61)
    with pytest.raises(ValueError):
        bootstrap_recall_ci(60, -1)
    with pytest.raises(ValueError):
        bootstrap_recall_ci(60, 10, n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_recall_ci(60, 10, level=1.0)


def test_bootstrap_rate_ci_hand_crafted():
    days = 159.4979
    ci = bootstrap_rate_ci(150, days, n_boot=5000, seed=3)
    est = 150 / days
    assert ci["estimate"] == pytest.approx(est)
    assert 0.75 < ci["ci_low"] < est < ci["ci_high"] < 1.15
    assert ci["false_alarms"] == 150 and ci["days"] == pytest.approx(days)
    assert bootstrap_rate_ci(150, days, n_boot=5000, seed=3) == ci
    other = bootstrap_rate_ci(150, days, n_boot=5000, seed=4)
    assert other["seed"] == 4 and other["estimate"] == ci["estimate"]
    assert 0.70 < other["ci_low"] <= other["ci_high"] < 1.20

    zero = bootstrap_rate_ci(0, 10.0, n_boot=500, seed=1)
    assert zero["estimate"] == 0.0 and zero["ci_low"] == 0.0 and zero["ci_high"] == 0.0
    with pytest.raises(ValueError):
        bootstrap_rate_ci(-1, 10.0)
    with pytest.raises(ValueError):
        bootstrap_rate_ci(5, 0.0)


def test_bootstrap_median_ci_hand_crafted():
    ci = bootstrap_median_ci([1, 2, 3, 4, 5], n_boot=3000, seed=7)
    assert ci["estimate"] == 3.0
    assert 1.0 <= ci["ci_low"] <= 3.0 <= ci["ci_high"] <= 5.0
    assert ci["n"] == 5
    assert ci["ci_low"] < ci["ci_high"]
    assert bootstrap_median_ci([1, 2, 3, 4, 5], n_boot=3000, seed=7) == ci

    # all-identical delays legitimately collapse to a point interval
    point = bootstrap_median_ci([1.0] * 17, n_boot=500, seed=1)
    assert point["estimate"] == point["ci_low"] == point["ci_high"] == 1.0
    assert point["n"] == 17

    empty = bootstrap_median_ci([], n_boot=500, seed=1)
    assert empty["estimate"] is None and empty["ci_low"] is None and empty["ci_high"] is None and empty["n"] == 0
    with pytest.raises(ValueError):
        bootstrap_median_ci([1.0, float("nan")])


def _synthetic_source():
    return {
        "generated_at": "2027-01-01T10:00:00Z",
        "attestation": {
            "freeze_tag": "v1.0-frozen", "frozen_at": "2027-01-01T09:30:00Z",
            "model_type": "gradient_boosting", "model_version": "hist-gbm-v1",
            "artifact_sha256": "a" * 64, "alert_threshold": 13.0, "recovery_threshold": 6.5,
        },
        "primary_holdout": {
            "house": 1, "days": 100.0, "n_events": 60, "detected": 12, "false_alarms": 80,
            "delays_min": [1.0, 2.0, 1.0, 3.0],
        },
        "unseen_homes": {
            "2": {"house": 2, "days": 50.0, "n_events": 60, "detected": 6, "false_alarms": 40, "delays_min": [1.0]},
            "5": {"house": 5, "days": 75.0, "n_events": 60, "detected": 9, "false_alarms": 60, "delays_min": []},
        },
    }


def test_build_report_and_render_markdown():
    report = build_uncertainty_report(_synthetic_source(), n_boot=800, seed=11, source_path="reports/final_results.json")
    assert report["holdout_rescored"] is False and report["retuned"] is False
    assert report["computed_from"] == "reports/final_results.json"
    assert report["frozen_attestation"]["model_version"] == "hist-gbm-v1"
    assert [s["label"] for s in report["sets"]] == ["House 1 holdout (primary)", "House 2 (unseen)", "House 5 (unseen)"]

    h1 = report["sets"][0]
    assert h1["recall"]["estimate"] == pytest.approx(12 / 60)
    assert h1["recall"]["ci_low"] < 0.2 < h1["recall"]["ci_high"]
    assert h1["false_alarms_per_day"]["estimate"] == pytest.approx(0.8)
    assert h1["delay_median_min"]["estimate"] == 1.5
    assert h1["delay_median_min"]["n"] == 4
    h2 = report["sets"][1]
    assert h2["recall"]["estimate"] == pytest.approx(0.1) and h2["false_alarms_per_day"]["estimate"] == pytest.approx(0.8)
    h5 = report["sets"][2]
    assert h5["delay_median_min"]["estimate"] is None  # no detected delays

    json.dumps(report)  # serialisable
    md = render_uncertainty_markdown(report)
    assert "v1 supplementary uncertainty statistics" in md
    assert "holdout not re-scored" in md
    assert NOISE_NOTE.split(":")[0] in md  # "±1–2 events" phrase present
    assert "±1–2 events" in md and "within sampling noise" in md
    assert "House 1 holdout (primary)" in md and "House 2 (unseen)" in md
    assert "12/60" in md and "20.0% [" in md
    assert "95 %" in md
    assert "collapses to [1.0, 1.0]" in md


def test_write_report_from_real_frozen_results_into_tmp(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["uncertainty"]["output_json"] = str(tmp_path / "v1_uncertainty.json")
    cfg["uncertainty"]["output_md"] = str(tmp_path / "v1_uncertainty.md")
    cfg["uncertainty"]["n_boot"] = 2000
    report = write_uncertainty_report(cfg)

    assert Path(cfg["uncertainty"]["output_json"]).exists()
    assert Path(cfg["uncertainty"]["output_md"]).exists()
    assert report["holdout_rescored"] is False
    h1, h2, h5 = report["sets"]
    assert h1["recall"]["estimate"] == pytest.approx(17 / 60)
    assert h1["false_alarms_per_day"]["estimate"] == pytest.approx(150 / 159.4979)
    assert h1["delay_median_min"]["estimate"] == 1.0
    assert h1["delay_median_min"]["ci_low"] == 1.0 == h1["delay_median_min"]["ci_high"]
    assert h2["recall"]["estimate"] == pytest.approx(9 / 60)
    assert h2["false_alarms_per_day"]["estimate"] == pytest.approx(92 / 116.3375)
    assert h5["recall"]["estimate"] == pytest.approx(16 / 60)
    assert h5["false_alarms_per_day"]["estimate"] == pytest.approx(145 / 155.7424)
    for s in report["sets"]:
        assert s["recall"]["ci_low"] < s["recall"]["estimate"] < s["recall"]["ci_high"]
        assert s["false_alarms_per_day"]["ci_low"] < s["false_alarms_per_day"]["estimate"] < s["false_alarms_per_day"]["ci_high"]
    md = Path(cfg["uncertainty"]["output_md"]).read_text(encoding="utf-8")
    assert "House 1 holdout (primary)" in md and "±1–2 events" in md
    # deterministic with the configured seed
    again = write_uncertainty_report(cfg)
    assert again == report


def test_published_uncertainty_report_matches_frozen_v1_results():
    report_path = REPO_ROOT / "reports" / "v1_uncertainty.json"
    if not report_path.exists():
        pytest.skip("reports/v1_uncertainty.json not generated yet")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    frozen = json.loads((REPO_ROOT / "reports" / "final_results.json").read_text(encoding="utf-8"))
    assert report["holdout_rescored"] is False and report["retuned"] is False
    assert report["frozen_attestation"]["freeze_tag"] == frozen["attestation"]["freeze_tag"]
    assert report["frozen_attestation"]["artifact_sha256"] == frozen["attestation"]["artifact_sha256"]
    by_set = {s["set"]: s for s in report["sets"]}
    assert set(by_set) == {"primary_holdout", "unseen_house_2", "unseen_house_5"}
    for key, src in (("primary_holdout", frozen["primary_holdout"]), ("unseen_house_2", frozen["unseen_homes"]["2"]), ("unseen_house_5", frozen["unseen_homes"]["5"])):
        s = by_set[key]
        assert s["n_events"] == src["n_events"] and s["detected"] == src["detected"]
        assert s["recall"]["estimate"] == pytest.approx(src["detected"] / src["n_events"])
        assert s["false_alarms_per_day"]["estimate"] == pytest.approx(src["false_alarms"] / src["days"])
        assert s["recall"]["ci_low"] <= s["recall"]["estimate"] <= s["recall"]["ci_high"]
        assert s["false_alarms_per_day"]["ci_low"] <= s["false_alarms_per_day"]["estimate"] <= s["false_alarms_per_day"]["ci_high"]
    md = (REPO_ROOT / "reports" / "v1_uncertainty.md").read_text(encoding="utf-8")
    assert "±1–2 events is within sampling noise" in md
