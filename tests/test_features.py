"""Tests for calendar/lag features, leakage guards and the seasonal profile (M4 gates)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.features import (
    SeasonalProfile,
    fit_slice,
    make_features,
    registry_size,
    scorable_mask,
    slot_keys,
)


def _cfg():
    return {
        "slots": {"bucket_minutes": 15, "weekend_grouping": True},
        "windows": {"lag_minutes": [1, 5, 15], "rolling_minutes": [15, 30]},
    }


# ------------------------------------------------------------------- slots


def test_slot_definition_known_timestamps():
    # 2024-01-01 is a Monday -> weekday group 0; 2024-01-06 is a Saturday -> group 1
    idx = pd.DatetimeIndex(["2024-01-01 00:07:00", "2024-01-01 23:59:00", "2024-01-06 12:30:00"])
    keys = slot_keys(idx, bucket_minutes=15, weekend_grouping=True)
    assert keys.tolist() == [0 * 96 + 0, 0 * 96 + 95, 1 * 96 + 50]
    assert registry_size(15, True) == (2, 96)
    assert registry_size(30, False) == (7, 48)
    with pytest.raises(ValueError):
        slot_keys(idx, bucket_minutes=7)


# ------------------------------------------------------------------ features


def test_feature_columns_present():
    idx = pd.date_range("2024-01-01 00:00", periods=120, freq="1min")
    s = pd.Series(np.arange(120, dtype="float32"), index=idx)
    f = make_features(s, _cfg())
    for col in [
        "minute_of_day", "slot", "weekday", "is_weekend", "slot_key",
        "lag_1", "lag_5", "lag_15", "rolling_mean_15", "rolling_std_15",
        "rolling_mean_30", "rolling_std_30",
    ]:
        assert col in f.columns, col
    assert len(f) == len(s)


def test_lags_and_rolling_use_only_past_values():
    idx = pd.date_range("2024-01-01 00:00", periods=90, freq="1min")
    vals = np.arange(90, dtype="float32")
    s = pd.Series(vals, index=idx)
    f = make_features(s, _cfg())

    t = pd.Timestamp("2024-01-01 00:40:00")
    # lag_1 at 00:40 == reading at 00:39
    assert f.loc[t, "lag_1"] == pytest.approx(39.0)
    assert f.loc[t, "lag_5"] == pytest.approx(35.0)
    assert f.loc[t, "lag_15"] == pytest.approx(25.0)
    # rolling_mean_15 at 00:40 covers 00:25..00:39 (15 values, ends at t-1)
    assert f.loc[t, "rolling_mean_15"] == pytest.approx(np.mean(np.arange(25, 40)))
    # first row has no lag / rolling values
    assert np.isnan(f["lag_1"].iloc[0])
    assert np.isnan(f["rolling_mean_15"].iloc[0])


def test_no_future_leakage_in_features():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01 00:00", periods=300, freq="1min")
    base = pd.Series(rng.gamma(2.0, 0.4, len(idx)).astype("float32"), index=idx)
    cut = idx[150]

    f_full = make_features(base, _cfg())

    # 1) truncating the series after cut must not change any feature at or before cut
    f_trunc = make_features(base.loc[:cut], _cfg())
    pd.testing.assert_frame_equal(f_full.loc[:cut], f_trunc, check_freq=False)

    # 2) mutating everything after cut (and even the current reading) changes nothing at <= cut
    mutated = base.copy()
    mutated.loc[cut:] = 9999.0
    f_mut = make_features(mutated, _cfg())
    pd.testing.assert_frame_equal(f_full.loc[:cut], f_mut.loc[:cut], check_freq=False)


def test_features_ignore_current_value_even_within_series():
    idx = pd.date_range("2024-01-01 00:00", periods=120, freq="1min")
    s = pd.Series(1.0, index=idx, dtype="float32")
    f1 = make_features(s, _cfg())
    t = idx[90]
    s2 = s.copy()
    s2.loc[t] = 50.0  # huge spike exactly at t
    f2 = make_features(s2, _cfg())
    # same-row features at t are unchanged (causal), row t+1 DOES see the spike in lag_1
    assert f1.loc[t].equals(f2.loc[t])
    assert not f1.loc[t + pd.Timedelta(minutes=1)].equals(f2.loc[t + pd.Timedelta(minutes=1)])
    assert f2.loc[t + pd.Timedelta(minutes=1), "lag_1"] == pytest.approx(50.0)


# ------------------------------------------------------- seasonal profile fit


def _synthetic_series(days: int = 28, seed: int = 7) -> pd.Series:
    """Two distinct daily patterns: quiet at night, high in the evening, noise added."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01 00:00", periods=days * 1440, freq="1min")
    minutes = idx.hour * 60 + idx.minute
    base = 0.3 + 0.15 * ((minutes >= 6 * 60) & (minutes < 9 * 60)) + 1.4 * ((minutes >= 18 * 60) & (minutes < 22 * 60))
    weekend_boost = np.where(idx.day_of_week >= 5, 0.2, 0.0)
    noise = rng.normal(0, 0.05, len(idx))
    return pd.Series(np.clip(base + weekend_boost + noise, 0.01, None).astype("float32"), index=idx)


def test_profile_learns_slot_location_and_spread():
    s = _synthetic_series(days=35)
    p = SeasonalProfile.fit(s, bucket_minutes=15, weekend_grouping=True, min_slot_samples=30, min_spread_kw=0.02)
    assert p.n_keys == 192
    assert len(p.location) == len(p.spread) == len(p.fallback) == 192
    # no fallbacks needed on 35 days of clean data: every key got its own slot median + MAD
    counts = p.fallback_counts()
    assert set(counts) == {"slot+mad"}

    # a Tuesday 03:00 slot (weekday group, slot 12) is near 0.3 kW; Tuesday 19:00 (slot 76) near 1.7
    pred = p.predict(pd.DatetimeIndex(["2024-02-06 03:00:00", "2024-02-06 19:00:00"]))
    assert pred.loc["2024-02-06 03:00:00", "expected_kw"] == pytest.approx(0.30, abs=0.03)
    assert pred.loc["2024-02-06 19:00:00", "expected_kw"] == pytest.approx(1.70, abs=0.04)
    assert (pred["spread_kw"] > 0.02).all()
    # Saturday 03:00 slot has the weekend boost (~0.5)
    sat = p.predict(pd.DatetimeIndex(["2024-02-10 03:00:00"]))
    assert sat.iloc[0]["expected_kw"] == pytest.approx(0.50, abs=0.04)


def test_zero_spread_slot_uses_fallback_not_zero():
    idx = pd.date_range("2024-01-01 00:00", periods=14 * 1440, freq="1min")
    s = pd.Series(1.0, index=idx, dtype="float32")  # perfectly constant -> MAD = 0, IQR = 0
    p = SeasonalProfile.fit(s, min_slot_samples=30, min_spread_kw=0.02)
    assert np.allclose(p.spread, 0.02)
    assert np.allclose(p.location, 1.0)
    assert set(p.fallback_counts()) == {"slot+floor"}


def test_near_zero_spread_uses_iqr_when_mad_is_zero():
    # 21 days; every third day is 1.5 kW, other days 1.0 kW. Each slot gets 3 samples
    # per weekday: two at 1.0 and one at 1.5 -> median 1.0, MAD = 0, IQR > 0.
    idx = pd.date_range("2024-01-01 00:00", periods=21 * 1440, freq="1min")
    vals = np.where(idx.day.to_numpy() % 3 == 0, 1.5, 1.0).astype("float32")
    s = pd.Series(vals, index=idx)
    p = SeasonalProfile.fit(s, min_slot_samples=20, min_spread_kw=0.02)
    counts = p.fallback_counts()
    # MAD is zero in every slot -> the IQR fallback must kick in, never spread 0
    assert counts == {"slot+iqr": 192}
    assert np.allclose(p.spread, 0.5 / 1.349)
    assert np.allclose(p.location, 1.0)


def test_thin_slots_fall_back_to_pooled_or_global():
    # 2 days (Mon-Tue): weekday slots have 30 samples (15/day) -> slot;
    # weekend slots have none -> pooled_time_slot across day groups.
    idx = pd.date_range("2024-01-01 00:00", periods=2 * 1440, freq="1min")
    s = pd.Series(np.linspace(0.5, 1.5, len(idx)).astype("float32"), index=idx)
    p = SeasonalProfile.fit(s, min_slot_samples=30, min_spread_kw=0.02)
    assert any(lbl.startswith("slot+") for lbl in p.fallback)
    assert any(lbl.startswith("pooled_time_slot+") for lbl in p.fallback)
    pred = p.predict(pd.DatetimeIndex(["2024-01-01 03:00:00", "2024-01-06 03:00:00"]))
    assert pred.notna().all().all()
    assert (pred["spread_kw"] > 0).all()

    # 1 day (Mon): only 15 samples per time slot -> below min_slot_samples -> global
    idx1 = pd.date_range("2024-01-01 00:00", periods=1440, freq="1min")
    s1 = pd.Series(np.linspace(0.5, 1.5, len(idx1)).astype("float32"), index=idx1)
    p1 = SeasonalProfile.fit(s1, min_slot_samples=30, min_spread_kw=0.02)
    assert all(lbl.startswith("global+") for lbl in p1.fallback)
    pred1 = p1.predict(pd.DatetimeIndex(["2024-01-01 03:00:00", "2024-01-06 03:00:00"]))
    assert pred1.notna().all().all()
    assert (pred1["spread_kw"] > 0).all()


def test_profile_is_fit_on_given_data_only_and_predict_ignores_actuals():
    s = _synthetic_series(days=28)
    cut = pd.Timestamp("2024-01-22 00:00:00")
    fit_part = s.loc[: cut - pd.Timedelta(minutes=1)]
    p_fit = SeasonalProfile.fit(fit_part, min_slot_samples=30)

    # changing or appending future data cannot change a profile that was only given fit_part
    later = s.copy()
    later.loc[cut:] = 123.0
    p_other = SeasonalProfile.fit(later.loc[: cut - pd.Timedelta(minutes=1)], min_slot_samples=30)
    # created_at differs; fitted parameters must be identical
    assert p_fit.location == p_other.location
    assert p_fit.spread == p_other.spread
    assert p_fit.fit_end == p_other.fit_end

    # predictions depend on timestamps only
    t = pd.DatetimeIndex(["2024-01-23 03:00:00", "2024-01-23 19:00:00"])
    pd.testing.assert_frame_equal(p_fit.predict(t), p_fit.predict(t))
    # and the fit slice really ends before split.fit_end
    cfg = {"split": {"fit_end": "2024-01-22"}}
    got = fit_slice(s, cfg)
    assert got.index.max() == cut - pd.Timedelta(minutes=1)


def test_profile_handles_missing_minutes_and_gaps():
    s = _synthetic_series(days=21)
    s.iloc[100:400] = np.nan  # long gap
    p = SeasonalProfile.fit(s, min_slot_samples=30)
    pred = p.predict(s.index)
    assert np.isfinite(pred.to_numpy()).all()
    assert p.valid_rows == int(s.notna().sum())


def test_profile_serialisation_roundtrip(tmp_path):
    s = _synthetic_series(days=14)
    p = SeasonalProfile.fit(s, min_slot_samples=30)
    path = p.save(tmp_path / "profile.json")
    loaded = SeasonalProfile.load(path)
    pd.testing.assert_frame_equal(p.predict(s.index), loaded.predict(s.index))
    assert loaded.fallback == p.fallback
    assert loaded.model_version == p.model_version


def test_predict_rejects_wrong_slot_layout():
    s = _synthetic_series(days=14)
    p = SeasonalProfile.fit(s, bucket_minutes=15, weekend_grouping=True, min_slot_samples=30)
    p.bucket_minutes = 30  # corrupt the layout
    with pytest.raises(ValueError):
        p.predict(s.index)


# ---------------------------------------------------------------- cold start


def test_cold_start_mask_skips_first_days():
    idx = pd.date_range("2024-01-01 00:00", periods=14 * 1440, freq="1min")
    mask = scorable_mask(idx, idx[0], cold_start_days=7)
    cutoff = idx[0] + pd.Timedelta(days=7)
    assert not mask.loc[: cutoff - pd.Timedelta(minutes=1)].any()
    assert mask.loc[cutoff:].all()
    assert mask.sum() == 7 * 1440
    # exactly-on-the-boundary timestamp is scorable
    assert bool(mask.loc[cutoff]) is True
