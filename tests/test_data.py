"""Unit tests for 1-min resampling and gap handling (M2 gates)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_anomaly.data import resample_1min


def _raw_frame(minutes: int = 90, watts: float = 1000.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01 00:00:00", periods=minutes * 60 // 8, freq="8s", name="ts")
    n = len(idx)
    data = {
        "Aggregate": np.full(n, watts, dtype="float32"),
        **{f"Appliance{i}": np.full(n, 100.0, dtype="float32") for i in range(1, 10)},
    }
    return pd.DataFrame(data, index=idx)


def test_strict_1min_grid_and_kw_conversion():
    raw = _raw_frame(minutes=20, watts=1500.0)
    clean, stats = resample_1min(raw, gap_interpolate_max_minutes=5)
    assert list(clean.columns) == ["aggregate_kw"] + [f"appliance{i}_kw" for i in range(1, 10)] + ["interpolated"]
    assert clean.index.freq is not None or pd.infer_freq(clean.index) == "min"
    assert stats["rows_1min"] == 20
    # 1500 W mean over each minute = 1.5 kW
    assert np.allclose(clean["aggregate_kw"].dropna().to_numpy(), 1.5, atol=1e-4)
    assert stats["coverage_pct"] == 100.0
    assert clean["interpolated"].sum() == 0


def test_short_gap_is_interpolated_and_flagged():
    raw = _raw_frame(minutes=30, watts=2000.0)
    # remove all samples in minutes 10, 11, 12 -> 3-minute gap
    gap = raw.loc["2024-01-01 00:10:00":"2024-01-01 00:12:59"].index
    raw = raw.drop(index=gap)
    clean, stats = resample_1min(raw, gap_interpolate_max_minutes=5)
    assert clean["aggregate_kw"].notna().all()
    assert int(clean["interpolated"].sum()) == 3
    assert clean.loc["2024-01-01 00:10:00":"2024-01-01 00:12:00", "interpolated"].eq(1).all()
    assert stats["missing_minutes"] == 0
    assert stats["interpolated_minutes"] == 3
    # linear interpolation between equal neighbours stays at 2.0 kW
    assert np.allclose(clean["aggregate_kw"].loc["2024-01-01 00:10:00":"2024-01-01 00:12:00"], 2.0)


def test_long_gap_stays_missing_and_is_not_interpolated():
    raw = _raw_frame(minutes=40, watts=1000.0)
    gap = raw.loc["2024-01-01 00:10:00":"2024-01-01 00:24:59"].index  # 15 minutes
    raw = raw.drop(index=gap)
    clean, stats = resample_1min(raw, gap_interpolate_max_minutes=5)
    missing = clean.loc["2024-01-01 00:10:00":"2024-01-01 00:24:00"]
    assert missing["aggregate_kw"].isna().all()
    assert missing["interpolated"].eq(0).all()
    assert stats["longest_gap_minutes"] == 15
    assert stats["missing_minutes"] == 15
    assert stats["interpolated_minutes"] == 0


def test_edge_gaps_not_interpolated():
    raw = _raw_frame(minutes=30, watts=1000.0)
    raw = raw.iloc[5 * 7 :]  # drop first ~35 s -> first partial minute, no leading NaN
    gap = raw.loc["2024-01-01 00:27:00":].index  # trailing 3 minutes missing
    raw = raw.drop(index=gap)
    clean, _ = resample_1min(raw, gap_interpolate_max_minutes=5)
    assert clean["aggregate_kw"].loc["2024-01-01 00:27:00":].isna().all()
    assert clean["interpolated"].sum() == 0


def test_resampling_is_deterministic():
    raw = _raw_frame(minutes=25, watts=800.0)
    a, _ = resample_1min(raw)
    b, _ = resample_1min(raw)
    pd.testing.assert_frame_equal(a, b)
