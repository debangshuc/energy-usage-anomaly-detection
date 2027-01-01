"""Tests for the evaluation harness: split guard, metrics, scoring, reports (M11 gates)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.config import REPO_ROOT, load_config
from energy_anomaly.evaluation import (
    EvaluationError,
    chronological_slices,
    ensure_tuning_slice,
    evaluate_scores,
    metrics_from_triggers,
    score_rolling_zscore,
    slice_days,
    write_results_reports,
)

BASE = pd.Timestamp("2024-01-01 00:00:00")


def _t(minutes: int) -> pd.Timestamp:
    return BASE + pd.Timedelta(minutes=minutes)


# ------------------------------------------------------------- split guard


def test_chronological_slices_cover_data_without_overlap():
    cfg = load_config()
    start = pd.Timestamp("2013-10-09 13:06:00")
    last = pd.Timestamp("2015-07-10 11:56:00")
    slices = chronological_slices(cfg, start, last)
    fit, tune, hold = slices["fit"], slices["tune"], slices["holdout"]

    assert fit == (start, pd.Timestamp("2014-12-01 00:00:00"))
    assert tune == (pd.Timestamp("2014-12-01 00:00:00"), pd.Timestamp("2015-02-01 00:00:00"))
    assert hold == (pd.Timestamp("2015-02-01 00:00:00"), last + pd.Timedelta(minutes=1))
    # contiguous, ordered, non-overlapping
    assert fit[1] == tune[0] and tune[1] == hold[0]
    assert fit[0] < fit[1] < tune[1] < hold[1]
    assert slice_days(*tune) == pytest.approx(62.0)
    assert slice_days(*hold) == pytest.approx((hold[1] - hold[0]).total_seconds() / 86400.0)


def test_chronological_slices_reject_bad_config():
    cfg = load_config()
    start, last = pd.Timestamp("2013-10-09"), pd.Timestamp("2015-07-10")
    bad1 = copy.deepcopy(cfg)
    bad1["split"]["tune_end"] = "2014-01-01"  # before fit_end
    with pytest.raises(EvaluationError):
        chronological_slices(bad1, start, last)
    bad2 = copy.deepcopy(cfg)
    bad2["split"]["tune_end"] = "2016-01-01"  # after data end
    with pytest.raises(EvaluationError):
        chronological_slices(bad2, start, last)
    with pytest.raises(EvaluationError):
        chronological_slices(cfg, pd.Timestamp("2015-01-01"), last)  # data starts after fit_end


def test_holdout_and_fit_cannot_be_tuned_or_evaluated():
    ensure_tuning_slice("tune")  # allowed
    with pytest.raises(EvaluationError, match="frozen"):
        ensure_tuning_slice("holdout")
    with pytest.raises(EvaluationError):
        ensure_tuning_slice("fit")
    with pytest.raises(EvaluationError):
        ensure_tuning_slice("validation")


# ---------------------------------------------------------------- metrics


def test_metrics_hand_crafted_miss_late_false_alarm_long_event():
    """One fixture covering: detected long event + late trigger, detected normal event,
    missed event, and a false alarm; slice = 2 days."""
    events = pd.DataFrame(
        {
            "onset_ts": [_t(10), _t(40), _t(60)],
            "end_ts": [_t(24), _t(45), _t(65)],  # A is a 15-min long event, B 6 min, C 6 min
        }
    )
    idx = pd.date_range(BASE, periods=180, freq="1min")
    triggers = pd.DatetimeIndex([idx[12], idx[20], idx[41], idx[120]])
    #   idx[12]: A onset+2  -> detected, delay 2
    #   idx[20]: inside A window but 10 min after onset -> overlaps event, so NOT a false alarm
    #   idx[41]: B onset+1  -> detected, delay 1
    #   idx[120]: far from all events -> false alarm
    #   C gets no trigger -> missed
    m = metrics_from_triggers(triggers, events, days=2.0, window_minutes=5)

    assert m["n_events"] == 3
    assert m["detected"] == 2 and m["missed"] == 1
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["false_alarms"] == 1
    assert m["false_alarms_per_day"] == pytest.approx(0.5)
    assert m["delays_min"] == [2.0, 1.0]
    assert m["median_delay_min"] == pytest.approx(1.5)
    assert m["triggers_total"] == 4


def test_metrics_detection_window_boundaries():
    events = pd.DataFrame({"onset_ts": [_t(10)], "end_ts": [_t(29)]})  # 20-min window

    # trigger exactly at onset + K (5) is detected (inclusive)
    m = metrics_from_triggers(pd.DatetimeIndex([_t(15)]), events, days=1.0, window_minutes=5)
    assert m["detected"] == 1 and m["delays_min"] == [5.0] and m["false_alarms"] == 0

    # trigger at onset + K + 1: late (not detected) but overlaps the long window -> not FA
    m = metrics_from_triggers(pd.DatetimeIndex([_t(16)]), events, days=1.0, window_minutes=5)
    assert m["detected"] == 0 and m["recall"] == 0.0 and m["false_alarms"] == 0

    # trigger 1 minute before onset: overlaps nothing -> false alarm, event missed
    m = metrics_from_triggers(pd.DatetimeIndex([_t(9)]), events, days=4.0, window_minutes=5)
    assert m["detected"] == 0 and m["false_alarms"] == 1
    assert m["false_alarms_per_day"] == pytest.approx(0.25)

    # two triggers inside the same event: only the first counts for detection, zero FA
    m = metrics_from_triggers(pd.DatetimeIndex([_t(12), _t(14), _t(13)]), events, days=1.0, window_minutes=5)
    assert m["detected"] == 1 and m["delays_min"] == [2.0] and m["false_alarms"] == 0


def test_metrics_no_events_and_empty_triggers():
    empty_events = pd.DataFrame({"onset_ts": [], "end_ts": []})
    m = metrics_from_triggers(pd.DatetimeIndex([]), empty_events, days=2.0)
    assert m["n_events"] == 0 and m["recall"] is None and m["false_alarms"] == 0
    m2 = metrics_from_triggers(pd.DatetimeIndex([_t(5), _t(6)]), empty_events, days=2.0)
    assert m2["recall"] is None and m2["false_alarms"] == 2 and m2["false_alarms_per_day"] == pytest.approx(1.0)
    with pytest.raises(EvaluationError):
        metrics_from_triggers(pd.DatetimeIndex([]), empty_events, days=0.0)


# ------------------------------------------------------ rolling baseline


def test_rolling_zscore_hand_computed_and_causal():
    idx = pd.date_range(BASE, periods=20, freq="1min")
    vals = np.array([0.5] * 10 + [1.5] * 10, dtype="float64")
    s = pd.Series(vals, index=idx)
    z = score_rolling_zscore(s, window_minutes=5, min_periods=3, std_floor_kw=0.02)

    # first 3 minutes: fewer than min_periods past values -> NaN
    assert z.iloc[:3].isna().all()
    # minute 3: past [0.5,0.5,0.5] mean 0.5 std 0 -> clipped denominator -> score 0
    assert z.iloc[3] == pytest.approx(0.0)
    # minute 9 still flat
    assert z.iloc[9] == pytest.approx(0.0)
    # minute 10: reading jumps to 1.5, past window all 0.5 -> std 0 -> denom floor 0.02
    assert z.iloc[10] == pytest.approx((1.5 - 0.5) / 0.02)
    # minute 11: past minutes 6..10 = [.5,.5,.5,.5,1.5] -> mean .7, population std .4
    assert z.iloc[11] == pytest.approx((1.5 - 0.7) / 0.4)
    # minute 12: past minutes 7..11 = [.5,.5,.5,1.5,1.5] -> mean .9, population std .4899
    assert z.iloc[12] == pytest.approx((1.5 - 0.9) / np.sqrt(0.24))

    # missing readings stay NaN and break nothing else
    s2 = s.copy()
    s2.iloc[10] = np.nan
    z2 = score_rolling_zscore(s2, window_minutes=5, min_periods=3, std_floor_kw=0.02)
    assert np.isnan(z2.iloc[10])
    # minute 11: reading is 1.5; past window 6..10 has four 0.5 values + NaN -> mean .5, std 0
    assert z2.iloc[11] == pytest.approx((1.5 - 0.5) / 0.02)

    # negative score when usage is below its recent average
    s3 = pd.Series([1.0] * 10 + [0.2] * 5, index=pd.date_range(BASE, periods=15, freq="1min"))
    z3 = score_rolling_zscore(s3, window_minutes=5, min_periods=3, std_floor_kw=0.02)
    assert z3.iloc[10] < 0


def test_rolling_zscore_uses_config_and_rejects_bad_params():
    cfg = load_config()
    idx = pd.date_range(BASE, periods=80, freq="1min")
    rng = np.random.default_rng(0)
    s = pd.Series(0.5 + rng.normal(0, 0.1, len(idx)), index=idx)
    from_cfg = score_rolling_zscore(s, cfg)
    explicit = score_rolling_zscore(
        s, window_minutes=cfg["baselines"]["rolling"]["window_minutes"],
        min_periods=cfg["baselines"]["rolling"]["min_periods"],
        std_floor_kw=cfg["baselines"]["rolling"]["std_floor_kw"],
    )
    pd.testing.assert_series_equal(from_cfg, explicit)
    assert from_cfg.iloc[:30].isna().all()  # min_periods 30 (shift(1) -> first valid at index 30)
    assert from_cfg.iloc[30:].notna().all()
    with pytest.raises(EvaluationError):
        score_rolling_zscore(s, window_minutes=5, min_periods=3, std_floor_kw=0.0)


# -------------------------------------------------------- evaluate_scores


def test_evaluate_scores_tunes_and_reports_consistent_metrics():
    idx = pd.date_range(BASE, periods=240, freq="1min")
    scores = pd.Series(0.5, index=idx)
    events = pd.DataFrame({"onset_ts": [_t(60), _t(120), _t(180)], "end_ts": [_t(62), _t(124), _t(186)]})
    scores.iloc[60:63] = 20.0  # event 1 (trigger at 61, delay 1)
    scores.iloc[121:125] = 40.0  # event 2 (trigger at 122, delay 2)
    # event 3 missed (scores stay 0.5)
    scores.iloc[20:22] = 30.0  # clean false alarm at 20/21 -> trigger at 21
    days = 240 / 1440.0
    res = evaluate_scores(
        scores, events, days=days, target_fa_per_day=1.0, persistence=2, window_minutes=5,
        candidates=[1.0, 5.0, 10.0, 15.0, 25.0, 35.0, 50.0],
    )
    # T=15: catches events 1 & 2, not 3; false alarm 1 -> 6 FA/day > 1 -> infeasible
    # T=25: catches only event 2 (score 40), FA 1 (30>=25? no: 30 >= 25 -> trigger at 21 => FA 1) -> 6/day > 1
    # T=35: catches event 2 only, false alarm 30 < 35 -> 0 FA -> feasible best recall 1/3
    assert res["budget_met"] is True
    assert res["alert_threshold"] == 35.0
    m = res["metrics"]
    assert m["n_events"] == 3 and m["detected"] == 1 and m["missed"] == 2
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["false_alarms"] == 0 and m["false_alarms_per_day"] == 0.0
    assert m["delays_min"] == [2.0] and m["median_delay_min"] == 2.0
    # doing the trigger/matching by hand agrees exactly
    from energy_anomaly.detector import trigger_times

    manual = metrics_from_triggers(trigger_times(scores, 35.0, persistence=2), events, days)
    assert m == manual


# ----------------------------------------------------------- report files


def _sample_payload():
    rows = {
        "seasonal_profile": {
            "detector": "seasonal_profile", "role": "main detector", "alert_threshold": 310.45,
            "recovery_threshold": 155.22, "budget_met": True, "n_events": 60, "detected": 0,
            "missed": 60, "recall": 0.0, "false_alarms": 0, "false_alarms_per_day": 0.0,
            "median_delay_min": None, "triggers_total": 0,
        },
        "baseline_rolling_zscore": {
            "detector": "baseline_rolling_zscore", "role": "baseline", "alert_threshold": 15.5,
            "recovery_threshold": 7.75, "budget_met": True, "n_events": 60, "detected": 8,
            "missed": 52, "recall": 0.1333, "false_alarms": 56, "false_alarms_per_day": 0.903,
            "median_delay_min": 1.0, "triggers_total": 64,
        },
        "baseline_seasonal_profile": {
            "detector": "baseline_seasonal_profile", "role": "baseline (profile)", "alert_threshold": 310.45,
            "recovery_threshold": 155.22, "budget_met": True, "n_events": 60, "detected": 0,
            "missed": 60, "recall": 0.0, "false_alarms": 0, "false_alarms_per_day": 0.0,
            "median_delay_min": None, "triggers_total": 0,
        },
    }
    return {
        "generated_at": "2027-01-01T00:00:00Z",
        "tuned_on": "tune",
        "holdout_used": False,
        "target_false_alarms_per_day": 1.0,
        "persistence_readings": 2,
        "detection_window_minutes": 5,
        "tune_slice": {
            "start": "2014-12-01 00:00:00", "end_inclusive": "2015-01-31 23:59:00",
            "days": 62.0, "valid_observations": 87695, "n_injected_events": 60,
            "injection_manifest": "reports/injections/tune_manifest.json", "tier_counts": {},
        },
        "profile_version": "seasonal-profile-v1",
        "scores": rows,
        "detectors": rows,
        "threshold_curves": {"seasonal_profile": [], "baseline_rolling_zscore": []},
        "notes": ["Holdout is untouched in M11."],
    }


def test_write_results_reports_writes_json_csv_md_plot(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["evaluation"]["results_json"] = str(tmp_path / "results.json")
    cfg["evaluation"]["results_csv"] = str(tmp_path / "results.csv")
    cfg["evaluation"]["results_md"] = str(tmp_path / "results.md")
    cfg["evaluation"]["comparison_plot"] = str(tmp_path / "comparison.png")
    payload = _sample_payload()

    written = write_results_reports(payload, cfg)

    assert json.loads(Path(written["json"]).read_text(encoding="utf-8")) == payload
    df = pd.read_csv(written["csv"])
    assert list(df["detector"]) == ["seasonal_profile", "baseline_rolling_zscore", "baseline_seasonal_profile"]
    assert df.loc[df["detector"] == "baseline_rolling_zscore", "detected"].iloc[0] == 8
    assert {"alert_threshold", "recall", "false_alarms_per_day", "median_delay_min"} <= set(df.columns)
    md = Path(written["md"]).read_text(encoding="utf-8")
    assert "holdout used: **False**" in md
    assert "tuned on **tune** slice only" in md
    assert "baseline_rolling_zscore" in md and "13.3%" in md
    assert "Holdout is untouched in M11." in md
    plot = Path(written["plot"])
    assert plot.exists() and plot.stat().st_size > 5000
    assert plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_published_results_respect_holdout_guard():
    """The committed tune-slice results must come from the tune slice only."""
    res_path = REPO_ROOT / "reports" / "results.json"
    if not res_path.exists():
        pytest.skip("reports/results.json not generated yet")
    cfg = load_config()
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["tuned_on"] == "tune"
    assert payload["holdout_used"] is False
    assert "holdout" in payload["holdout_note"].lower()
    # tune slice bounds agree with the config split and exclude holdout
    assert payload["tune_slice"]["start"] == f"{cfg['split']['fit_end']} 00:00:00"
    assert payload["tune_slice"]["end_inclusive"] == "2015-01-31 23:59:00"
    assert payload["tune_slice"]["injection_manifest"].endswith("tune_manifest.json")
    assert payload["tune_slice"]["n_injected_events"] >= cfg["evaluation"]["injection_min_events_per_slice"]
    # every detector row has tuned its own threshold to the same budget
    expected_detectors = {"gradient_boosting", "baseline_rolling_zscore", "baseline_seasonal_profile"}
    if "seasonal_profile" in payload["scores"] and "gradient_boosting" not in payload["scores"]:
        # pre-M12 fallback shape (no GBM artifact yet)
        expected_detectors = {"seasonal_profile", "baseline_rolling_zscore", "baseline_seasonal_profile"}
    assert set(payload["scores"]) == expected_detectors
    assert set(payload["detector_order"]) == expected_detectors
    assert payload["main_detector"] in expected_detectors
    for row in payload["scores"].values():
        assert row["alert_threshold"] > 0
        assert row["budget_met"] is True
        assert row["false_alarms_per_day"] <= payload["target_false_alarms_per_day"] + 1e-9
    assert payload["target_false_alarms_per_day"] == cfg["evaluation"]["target_false_alarms_per_day"]
    # M12: the GBM is evaluated, has feature importance + expected-quality diagnostics,
    # and the decision text is recorded
    assert "gradient_boosting" in payload["scores"]
    assert payload["model"]["type"] in {"gradient_boosting", "seasonal_profile"}
    assert payload["model"]["decision"]
    assert payload["expected_model_quality"] is not None
    assert payload["feature_importance"] is not None
    assert {r["feature"] for r in payload["feature_importance"]} == set(cfg["model"]["features"])
    assert (REPO_ROOT / "reports" / "feature_importance.csv").exists()
    assert (REPO_ROOT / "reports" / "feature_importance.png").exists()
