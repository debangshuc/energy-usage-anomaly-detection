"""Tests for normalised residual scoring and threshold tuning (M5 gates)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.detector import (
    compute_scores,
    detect_triggers,
    evaluate_triggers,
    trigger_times,
    tune_threshold,
)


def _idx(minutes: int = 30, start: str = "2024-01-01 00:00") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=minutes, freq="1min")


# ----------------------------------------------------------------- scoring


def test_score_is_residual_over_spread_hand_computed():
    idx = _idx(3)
    actual = pd.Series([5.0, 1.0, 0.5], index=idx)
    expected = pd.Series([1.0, 1.0, 1.0], index=idx)
    spread = pd.Series([2.0, 0.5, 0.25], index=idx)
    s = compute_scores(actual, expected, spread)
    assert s.iloc[0] == pytest.approx(2.0)  # (5-1)/2
    assert s.iloc[1] == pytest.approx(0.0)
    assert s.iloc[2] == pytest.approx(-2.0)  # negative residual -> negative score


def test_missing_reading_gives_nan_score_and_never_alerts():
    idx = _idx(5)
    actual = pd.Series([0.2, np.nan, np.nan, 0.2, 0.2], index=idx)
    expected = pd.Series([0.2] * 5, index=idx)
    spread = pd.Series([0.1] * 5, index=idx)
    s = compute_scores(actual, expected, spread)
    assert s.isna().tolist() == [False, True, True, False, False]
    # huge scores on both sides of the gap cannot form 2 consecutive readings
    high = pd.Series([50.0, np.nan, np.nan, 50.0, 50.0], index=idx)
    trig = detect_triggers(high, threshold=10.0, persistence=2)
    assert trig.sum() == 1
    assert bool(trig.iloc[4]) is True  # confirmation at the second high reading (t=4)
    assert not bool(trig.iloc[3])


def test_zero_or_negative_spread_raises():
    idx = _idx(2)
    actual = pd.Series([1.0, 1.0], index=idx)
    expected = pd.Series([0.5, 0.5], index=idx)
    with pytest.raises(ValueError):
        compute_scores(actual, expected, pd.Series([0.0, 0.1], index=idx))
    with pytest.raises(ValueError):
        compute_scores(actual, expected, pd.Series([0.1, -0.2], index=idx))


def test_negative_scores_never_alert_even_with_low_threshold():
    idx = _idx(10)
    scores = pd.Series([-50.0, -50.0, -1.0, -1.0, -0.1, -0.1, 0.0, 0.0, -3.0, -3.0], index=idx)
    trig = detect_triggers(scores, threshold=-100.0, persistence=2)
    assert trig.sum() == 0
    # threshold 0 also cannot let negative or zero scores through
    assert detect_triggers(scores, threshold=0.0, persistence=2).sum() == 0


# ---------------------------------------------------------------- triggers


def test_persistence_two_needs_two_consecutive_and_one_trigger_per_run():
    idx = _idx(10)
    vals = [1.0, 20.0, 1.0, 20.0, 25.0, 30.0, 35.0, 1.0, 20.0, 20.0]
    s = pd.Series(vals, index=idx)
    trig = detect_triggers(s, threshold=10.0, persistence=2)
    # t1 alone -> no; t3 alone -> no; t4,t5,t6 high -> confirm at t5 (one trigger for the run);
    # t7 low; t8,t9 high -> confirm at t9
    assert trig.tolist() == [False, False, False, False, True, False, False, False, False, True]

    vals2 = [20.0, 20.0, 20.0, 20.0, 1.0, 1.0, 20.0, 20.0, 20.0, 1.0]
    trig2 = detect_triggers(pd.Series(vals2, index=idx), threshold=10.0, persistence=2)
    assert trig2.sum() == 2
    assert trig2[trig2].index.tolist() == [idx[1], idx[7]]


def test_persistence_three_confirms_at_third_reading():
    idx = _idx(6)
    s = pd.Series([20.0, 20.0, 20.0, 20.0, 1.0, 20.0], index=idx)
    trig = detect_triggers(s, threshold=10.0, persistence=3)
    assert trig.sum() == 1
    assert bool(trig.iloc[2]) is True


def test_trigger_threshold_boundary_is_inclusive():
    idx = _idx(4)
    s = pd.Series([5.0, 5.0, 4.999, 5.0], index=idx)
    trig = detect_triggers(s, threshold=5.0, persistence=2)
    assert trig[trig].index.tolist() == [idx[1]]


def test_detect_triggers_requires_strict_1minute_grid():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:02", "2024-01-01 00:03"])
    s = pd.Series([20.0, 20.0, 20.0], index=idx)
    with pytest.raises(ValueError):
        detect_triggers(s, threshold=10.0, persistence=2)
    with pytest.raises(ValueError):
        detect_triggers(s, threshold=10.0, persistence=0)


# ---------------------------------------------------------------- matching


def test_evaluate_triggers_recall_delay_and_false_alarms():
    idx = _idx(90)
    events = pd.DataFrame(
        {
            "onset_ts": [idx[10], idx[30], idx[50]],
            "end_ts": [idx[14], idx[36], idx[56]],
        }
    )
    # event 0: trigger at onset+0 -> detected, delay 0
    # event 1: trigger at onset+6 (end is onset+6) -> overlaps window but outside K=5 -> not detected, not FA
    # event 2: no trigger -> missed
    # trigger at idx[70] -> no overlap -> false alarm
    triggers = pd.DatetimeIndex([idx[10], idx[36], idx[70]])
    res = evaluate_triggers(triggers, events, window_minutes=5)
    assert res["n_events"] == 3
    assert res["detected"] == 1
    assert res["recall"] == pytest.approx(1 / 3)
    assert res["false_alarms"] == 1
    assert res["delays_min"] == [0.0]
    assert res["median_delay_min"] == pytest.approx(0.0)


def test_trigger_before_onset_is_not_a_false_alarm_only_if_it_overlaps():
    idx = _idx(60)
    events = pd.DataFrame({"onset_ts": [idx[20]], "end_ts": [idx[30]]})
    # trigger inside window but 3 min after onset -> detected with delay 3
    res = evaluate_triggers(pd.DatetimeIndex([idx[23]]), events, window_minutes=5)
    assert res["detected"] == 1 and res["false_alarms"] == 0
    assert res["median_delay_min"] == pytest.approx(3.0)
    # trigger inside window but 8 min after onset -> overlaps so not FA, but event missed
    res2 = evaluate_triggers(pd.DatetimeIndex([idx[28]]), events, window_minutes=5)
    assert res2["detected"] == 0 and res2["false_alarms"] == 0
    # trigger 1 min before onset -> overlaps nothing -> false alarm
    res3 = evaluate_triggers(pd.DatetimeIndex([idx[19]]), events, window_minutes=5)
    assert res3["false_alarms"] == 1


def test_evaluate_triggers_no_events_counts_all_as_false_alarms():
    idx = _idx(20)
    empty = pd.DataFrame({"onset_ts": [], "end_ts": []})
    res = evaluate_triggers(pd.DatetimeIndex([idx[5], idx[10]]), empty, window_minutes=5)
    assert res["n_events"] == 0 and res["recall"] is None
    assert res["false_alarms"] == 2


# ------------------------------------------------------------------ tuning


def _tuning_fixture():
    """60 minutes: two injected events, one recurring clean spike, hand-made scores."""
    idx = _idx(60)
    events = pd.DataFrame({"onset_ts": [idx[10], idx[35]], "end_ts": [idx[13], idx[38]]})
    scores = np.ones(60, dtype="float64")
    # clean false-alarm spike at t=50,51 (score 10.5, 2 consecutive -> trigger at 51)
    scores[50] = scores[51] = 10.5
    # event 0 (t=10..13): strong -> scores 12 (trigger at t=11, delay 1 min)
    scores[10:14] = 12.0
    # event 1 (t=35..38): medium -> scores 9.5 (trigger at t=36, delay 1 min)
    scores[35:39] = 9.5
    return idx, pd.Series(scores, index=idx), events


def test_tune_threshold_maximises_recall_under_budget():
    idx, scores, events = _tuning_fixture()
    # slice days = 1.0 -> budget 1 FA/day = 1 false alarm allowed
    res = tune_threshold(
        scores, events, slice_days=1.0, target_false_alarms_per_day=1.0,
        persistence=2, window_minutes=5, candidates=[5.0, 7.0, 9.0, 11.0],
    )
    assert res["budget_met"] is True
    sel = res["selected"]
    # T=11: event 0 only (recall .5, 0 FA).
    # T=9: both events (12 and 9.5) + clean spike 10.5 -> recall 1.0, 1 FA <= budget.
    # T=7 / T=5: same recall and same single clean trigger -> tie.
    assert sel["recall"] == pytest.approx(1.0)
    assert sel["false_alarms"] == 1
    assert sel["fa_per_day"] == pytest.approx(1.0)
    assert sel["median_delay_min"] == pytest.approx(1.0)
    # tie between T=5,7,9 -> higher (more conservative) threshold wins
    assert sel["threshold"] == 9.0

    # tighter budget (0 FA/day): T=9 is infeasible; T=11 is the best feasible point
    res2 = tune_threshold(
        scores, events, slice_days=1.0, target_false_alarms_per_day=0.0,
        persistence=2, window_minutes=5, candidates=[5.0, 7.0, 9.0, 11.0],
    )
    assert res2["budget_met"] is True
    assert res2["selected"]["threshold"] == 11.0
    assert res2["selected"]["recall"] == pytest.approx(0.5)
    assert res2["selected"]["false_alarms"] == 0


def test_tune_threshold_unreachable_budget_reports_closest_point():
    idx, scores, events = _tuning_fixture()
    # only an aggressive threshold is offered -> its FA/day exceeds the budget
    res = tune_threshold(
        scores, events, slice_days=1.0, target_false_alarms_per_day=0.0,
        persistence=2, window_minutes=5, candidates=[5.0],
    )
    assert res["budget_met"] is False
    assert res["selected"]["threshold"] == 5.0
    assert res["selected"]["fa_per_day"] > 0.0


def test_tune_threshold_handles_unreachable_events():
    idx = _idx(60)
    scores = pd.Series(1.0, index=idx)
    events = pd.DataFrame({"onset_ts": [idx[10]], "end_ts": [idx[12]]})
    res = tune_threshold(
        scores, events, slice_days=2.0, target_false_alarms_per_day=1.0,
        candidates=[0.5, 2.0, 10.0],
    )
    assert res["budget_met"] is True
    # no candidate detects the event; threshold above the data gives 0 FA and 0 recall
    assert res["selected"]["recall"] == pytest.approx(0.0)
    assert res["selected"]["false_alarms"] == 0
    assert res["selected"]["threshold"] == 10.0


def test_tuning_detects_trigger_with_persistence_across_candidate():
    idx = _idx(30)
    scores = pd.Series(1.0, index=idx)
    scores.iloc[10] = 20.0  # single reading -> should never trigger with persistence=2
    events = pd.DataFrame({"onset_ts": [idx[10]], "end_ts": [idx[12]]})
    res = tune_threshold(scores, events, slice_days=1.0, candidates=[5.0], persistence=2)
    assert res["selected"]["detected"] == 0
    assert res["selected"]["false_alarms"] == 0
    assert len(trigger_times(scores, 5.0, persistence=2)) == 0
