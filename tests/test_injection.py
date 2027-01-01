"""Tests for the anomaly injection engine (M10 gates)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.config import load_config
from energy_anomaly.data import load_1min
from energy_anomaly.injection import (
    InjectionError,
    InjectionEvent,
    _tier_for,
    apply_injections,
    assert_injectable_slice,
    build_episode_pool,
    build_injection_manifests,
    events_from_manifest,
    extract_episodes,
    group_pool_by_cell,
    select_injections,
    write_injection_artifacts,
)

BASE = pd.Timestamp("2024-01-01 00:00:00")


def _idx(n: int, start=BASE) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="1min")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def real_data(cfg):
    pool = build_episode_pool(cfg)
    aggregate = load_1min(int(cfg["data"]["primary_home"]))["aggregate_kw"].astype("float64")
    return pool, aggregate


@pytest.fixture(scope="module")
def manifests(cfg):
    # write=False -> pure in-memory build (no filesystem side effects)
    return build_injection_manifests(cfg, write=False)


# ------------------------------------------------------------- extraction


def test_extract_episodes_merge_gap_filters_and_nan(cfg):
    idx = _idx(95)
    vals = np.zeros(len(idx))
    # A: 3 min at 2.0, 1-minute pause, 2 min at 2.0 -> merged 6-min episode (mean 1.667)
    vals[10:13] = 2.0
    vals[14:16] = 2.0
    # B: single-minute 3 kW spike -> too short
    vals[25] = 3.0
    # C: 51-minute run -> longer than episode_max_minutes
    vals[30:81] = 1.0
    # D: 5-minute run with mean 0.2 kW -> below episode_min_mean_kw
    vals[83:88] = 0.2
    # E: active run containing a missing value (NaN breaks and merging pulls it back in) -> skipped
    vals[88] = 1.5
    vals[89] = 1.5
    vals[90] = np.nan
    vals[91] = 1.5
    s = pd.Series(vals, index=idx, name="appliance8_kw")

    episodes = extract_episodes(s, home=2, appliance=8, cfg=cfg)

    assert len(episodes) == 1
    ep = episodes[0]
    assert ep.home == 2 and ep.appliance == 8 and ep.label == "Kettle"
    assert ep.duration_min == 6
    assert ep.mean_kw == pytest.approx(10.0 / 6.0, abs=1e-3)
    assert ep.peak_kw == pytest.approx(2.0)
    assert ep.values == tuple(round(float(v), 4) for v in vals[10:16])
    assert ep.source_onset_ts == "2024-01-01 00:10:00"
    assert ep.magnitude_tier == "medium" and ep.duration_tier == "medium"


def test_tier_boundaries():
    tiers_mag = {"small": [0.5, 1.0], "medium": [1.0, 2.0], "large": [2.0, 3.5]}
    assert _tier_for(0.499, tiers_mag) is None
    assert _tier_for(0.5, tiers_mag) == "small"
    assert _tier_for(0.999, tiers_mag) == "small"
    assert _tier_for(1.0, tiers_mag) == "medium"
    assert _tier_for(2.0, tiers_mag) == "large"
    assert _tier_for(3.5, tiers_mag) is None
    tiers_dur = {"short": [2, 5], "medium": [6, 15], "long": [16, 45]}
    assert _tier_for(1, tiers_dur, inclusive_hi=True) is None
    assert _tier_for(2, tiers_dur, inclusive_hi=True) == "short"
    assert _tier_for(5, tiers_dur, inclusive_hi=True) == "short"
    assert _tier_for(6, tiers_dur, inclusive_hi=True) == "medium"
    assert _tier_for(15, tiers_dur, inclusive_hi=True) == "medium"
    assert _tier_for(16, tiers_dur, inclusive_hi=True) == "long"
    assert _tier_for(45, tiers_dur, inclusive_hi=True) == "long"
    assert _tier_for(46, tiers_dur, inclusive_hi=True) is None


# ---------------------------------------------------------------- real pool


def test_real_episode_pool_covers_all_tiers_and_sources(cfg, real_data):
    pool, _ = real_data
    assert len(pool) > 1000  # real REFIT data yields thousands of usable episodes
    cells = group_pool_by_cell(pool, cfg)
    assert len(cells) == 9
    for cell, ids in cells.items():
        assert len(ids) >= 50, f"thin tier cell {cell}: {len(ids)}"
    labels = {ep.label for ep in pool}
    assert {"Kettle", "Tumble Dryer", "Dishwasher", "Washing Machine", "Washer Dryer", "Electric Heater"} <= labels
    assert {ep.home for ep in pool} == {1, 2, 5}
    for ep in pool[:500]:
        assert len(ep.values) == ep.duration_min >= 2
        arr = np.asarray(ep.values)
        assert np.isfinite(arr).all() and (arr >= 0).all()
        assert ep.mean_kw == pytest.approx(arr.mean(), abs=1e-3)
        assert ep.peak_kw == pytest.approx(arr.max(), abs=1e-3)
        # tier labels agree with the configured bounds
        assert _tier_for(ep.mean_kw, cfg["injection"]["magnitude_tiers_kw"]) == ep.magnitude_tier
        assert _tier_for(float(ep.duration_min), cfg["injection"]["duration_tiers_min"], inclusive_hi=True) == ep.duration_tier


# ---------------------------------------------------------------- selection


def _check_slice(cfg, aggregate, events, slice_name):
    icfg = cfg["injection"]
    assert len(events) == int(icfg["events_per_slice"]) >= int(cfg["evaluation"]["injection_min_events_per_slice"])
    assert [e.event_id for e in events] == list(range(1, len(events) + 1))
    onsets = [e.onset_ts for e in events]
    assert onsets == sorted(onsets)

    fit_end = pd.Timestamp(cfg["split"]["fit_end"])
    tune_end = pd.Timestamp(cfg["split"]["tune_end"])
    if slice_name == "tune":
        lo, hi = fit_end, tune_end
    else:
        lo, hi = tune_end, aggregate.index.max() + pd.Timedelta(minutes=1)
    unusual = set(icfg["unusual_hours"])
    spacing = pd.Timedelta(minutes=int(icfg["min_spacing_minutes"]))

    # tier coverage: all 9 cells populated
    cells_present = {(e.magnitude_tier, e.duration_tier) for e in events}
    expected_cells = {(str(m), str(d)) for m in icfg["magnitude_tiers_kw"] for d in icfg["duration_tiers_min"]}
    assert cells_present == expected_cells

    for i, ev in enumerate(events):
        assert lo <= ev.onset_ts < hi
        assert ev.onset_ts.hour in unusual
        assert ev.end_ts == ev.onset_ts + pd.Timedelta(minutes=ev.duration_min - 1)
        assert ev.end_ts < hi
        assert ev.slice == slice_name
        assert len(ev.profile_kw) == ev.duration_min
        assert ev.added_mean_kw == pytest.approx(float(np.mean(ev.profile_kw)), abs=1e-3)
        assert ev.added_peak_kw == pytest.approx(float(np.max(ev.profile_kw)), abs=1e-3)
        # baseline context: valid and quiet during the whole episode window
        window = aggregate.loc[ev.onset_ts : ev.end_ts]
        assert len(window) == ev.duration_min
        assert window.notna().all()
        assert float(window.max()) < float(icfg["max_baseline_kw"])
        # spacing / no overlap with buffer against previous event
        if i > 0:
            prev = events[i - 1]
            gap = ev.onset_ts - prev.onset_ts - pd.Timedelta(minutes=prev.duration_min)
            assert gap >= spacing


def test_select_injections_tune_and_holdout_meet_all_constraints(cfg, real_data):
    pool, aggregate = real_data
    rng = np.random.default_rng(int(cfg["injection"]["seed"]))
    tune = select_injections("tune", aggregate, pool, cfg, rng=rng)
    holdout = select_injections("holdout", aggregate, pool, cfg, rng=rng)
    _check_slice(cfg, aggregate, tune, "tune")
    _check_slice(cfg, aggregate, holdout, "holdout")
    # holdout events never fall in the tune slice and vice versa
    assert min(e.onset_ts for e in holdout) >= pd.Timestamp(cfg["split"]["tune_end"])
    assert max(e.end_ts for e in tune) < pd.Timestamp(cfg["split"]["tune_end"])


def test_selection_is_deterministic_with_fixed_seed(cfg, real_data, manifests):
    pool, aggregate = real_data
    rng_a = np.random.default_rng(int(cfg["injection"]["seed"]))
    tune_a = select_injections("tune", aggregate, pool, cfg, rng=rng_a)
    rng_b = np.random.default_rng(int(cfg["injection"]["seed"]))
    tune_b = select_injections("tune", aggregate, pool, cfg, rng=rng_b)
    assert [e.to_dict() for e in tune_a] == [e.to_dict() for e in tune_b]
    # and identical to what build_injection_manifests produced
    assert [e.to_dict() for e in tune_a] == manifests["tune"]["events"]


def test_fit_slice_injections_are_forbidden(cfg, real_data):
    pool, aggregate = real_data
    assert_injectable_slice("tune", cfg)
    assert_injectable_slice("holdout", cfg)
    with pytest.raises(InjectionError):
        assert_injectable_slice("fit", cfg)
    with pytest.raises(InjectionError):
        assert_injectable_slice("train", cfg)
    with pytest.raises(InjectionError):
        select_injections("fit", aggregate, pool, cfg)
    with pytest.raises(InjectionError):
        select_injections("all", aggregate, pool, cfg)


# ------------------------------------------------------------------ apply


def test_apply_adds_profiles_exactly_and_never_touches_fit_slice(cfg, real_data, manifests):
    _, aggregate = real_data
    fit_end = pd.Timestamp(cfg["split"]["fit_end"])
    tune = events_from_manifest(manifests["tune"])

    injected = apply_injections(aggregate, tune, fit_end=fit_end)
    assert len(injected) == len(aggregate)
    assert injected.index.equals(aggregate.index)

    # NOTE: the 2014-12-01 boundary is end-exclusive: minutes strictly before fit_end are fit.
    # (NaN gaps compare unequal with ==, so use array_equal(equal_nan=True) for the check.)
    fit_mask = aggregate.index < fit_end
    pd.testing.assert_series_equal(injected[fit_mask], aggregate[fit_mask], check_names=False)
    assert np.array_equal(injected[fit_mask].to_numpy(), aggregate[fit_mask].to_numpy(), equal_nan=True)

    # only event windows change, by exactly the profile values
    mask = np.zeros(len(aggregate), dtype=bool)
    for ev in tune:
        pos = int(aggregate.index.get_loc(ev.onset_ts))
        stop = pos + ev.duration_min
        mask[pos:stop] = True
        expected = aggregate.iloc[pos:stop].to_numpy() + np.asarray(ev.profile_kw)
        np.testing.assert_allclose(injected.iloc[pos:stop].to_numpy(), expected, rtol=0, atol=1e-9)
    untouched = ~mask & aggregate.index.isin(aggregate.index[aggregate.notna()])
    pd.testing.assert_series_equal(injected[untouched], aggregate[untouched], check_names=False)


def test_apply_guard_rejects_bad_events():
    idx = _idx(200)
    aggregate = pd.Series(0.3, index=idx, dtype="float64")
    aggregate.iloc[150] = np.nan
    fit_end = idx[100]

    good = InjectionEvent(
        event_id=1, slice="tune", onset_ts=idx[120], end_ts=idx[122], duration_min=3,
        source_home=2, source_appliance=8, appliance_label="Kettle", source_episode_onset_ts="x",
        added_mean_kw=1.5, added_peak_kw=2.0, magnitude_tier="medium", duration_tier="short",
        profile_kw=(1.0, 2.0, 0.5),
    )
    out = apply_injections(aggregate, [good], fit_end=fit_end)
    np.testing.assert_allclose(out.iloc[120:123].to_numpy(), [1.3, 2.3, 0.8])
    np.testing.assert_allclose(out.iloc[0:120].to_numpy(), aggregate.iloc[0:120].to_numpy())

    # fit-slice guard (onset before fit_end)
    bad_fit = InjectionEvent(**{**good.__dict__, "onset_ts": idx[50], "end_ts": idx[52]})
    with pytest.raises(InjectionError, match="fit slice"):
        apply_injections(aggregate, [bad_fit], fit_end=fit_end)
    # boundary: onset exactly at fit_end is allowed (tune starts at fit_end)
    boundary = InjectionEvent(**{**good.__dict__, "onset_ts": idx[100], "end_ts": idx[102]})
    out_b = apply_injections(aggregate, [boundary], fit_end=fit_end)
    assert out_b.iloc[100] == pytest.approx(1.3)

    # window with a missing reading
    over_gap = InjectionEvent(**{**good.__dict__, "onset_ts": idx[149], "end_ts": idx[151]})
    with pytest.raises(InjectionError, match="missing"):
        apply_injections(aggregate, [over_gap], fit_end=fit_end)
    # onset not on the index
    off_grid = InjectionEvent(**{**good.__dict__, "onset_ts": idx[120] + pd.Timedelta(seconds=30), "end_ts": idx[122]})
    with pytest.raises(InjectionError, match="index"):
        apply_injections(aggregate, [off_grid], fit_end=fit_end)
    # profile length mismatch
    short_profile = InjectionEvent(**{**good.__dict__, "profile_kw": (1.0, 2.0)})
    with pytest.raises(InjectionError, match="profile length"):
        apply_injections(aggregate, [short_profile], fit_end=fit_end)
    # window runs past the end of the series
    past_end = InjectionEvent(**{**good.__dict__, "onset_ts": idx[198], "end_ts": idx[199], "duration_min": 3})
    with pytest.raises(InjectionError, match="past the end"):
        apply_injections(aggregate, [past_end], fit_end=fit_end)


# ---------------------------------------------------------------- manifests


def test_manifests_have_required_fields_and_volume(cfg, manifests):
    for slice_name in ("tune", "holdout"):
        m = manifests[slice_name]
        assert m["slice"] == slice_name and m["seed"] == int(cfg["injection"]["seed"])
        assert m["n_events"] == len(m["events"]) >= int(cfg["evaluation"]["injection_min_events_per_slice"])
        assert m["n_events"] == 60
        assert m["tier_counts"]["magnitude"] == {"small": 20, "medium": 20, "large": 20} or all(
            v >= 1 for v in m["tier_counts"]["magnitude"].values()
        )
        for key in ("magnitude", "duration"):
            assert all(v >= 1 for v in m["tier_counts"][key].values())
        assert all(v >= 1 for v in m["tier_counts"]["cells"].values())
        required = {
            "event_id", "slice", "onset_ts", "end_ts", "duration_min", "source_home",
            "source_appliance", "appliance_label", "source_episode_onset_ts",
            "added_mean_kw", "added_peak_kw", "magnitude_tier", "duration_tier", "profile_kw",
        }
        for ev in m["events"]:
            assert required <= set(ev.keys())
            assert ev["added_mean_kw"] > 0 and ev["added_peak_kw"] >= ev["added_mean_kw"]
            assert len(ev["profile_kw"]) == ev["duration_min"]


def test_write_artifacts_manifest_csv_summary_and_plot(cfg, real_data, manifests, tmp_path):
    pool, _ = real_data
    cfg2 = copy.deepcopy(cfg)
    cfg2["injection"]["manifest_dir"] = str(tmp_path / "injections")
    cfg2["injection"]["sanity_plot"] = str(tmp_path / "injection_sanity.png")

    written = write_injection_artifacts(manifests, cfg=cfg2, pool=pool)

    out_dir = tmp_path / "injections"
    for slice_name in ("tune", "holdout"):
        manifest_path = out_dir / f"{slice_name}_manifest.json"
        csv_path = out_dir / f"{slice_name}_events.csv"
        assert manifest_path.exists() and csv_path.exists()
        reloaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert reloaded["events"] == manifests[slice_name]["events"]
        assert reloaded["seed"] == manifests[slice_name]["seed"]
        df = pd.read_csv(csv_path)
        assert len(df) == 60
        assert {"onset_ts", "end_ts", "source_home", "appliance_label", "added_mean_kw", "magnitude_tier", "duration_tier"} <= set(df.columns)
        # rebuilt events from the saved manifest apply identically
        events = events_from_manifest(reloaded)
        assert len(events) == 60
        assert events[0].profile_kw == tuple(round(v, 4) for v in manifests[slice_name]["events"][0]["profile_kw"])

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["episode_pool"]["total_episodes"] == len(pool)
    assert summary["slices"]["tune"]["n_events"] == 60
    assert summary["slices"]["holdout"]["n_events"] == 60
    assert summary["slices"]["tune"]["tier_counts"] == manifests["tune"]["tier_counts"]
    assert set(summary["slices"]["tune"]["source_mix"]) >= {"house2:Kettle", "house5:Tumble Dryer"}

    plot = tmp_path / "injection_sanity.png"
    assert plot.exists() and plot.stat().st_size > 5000
    assert written["sanity_plot"].endswith("injection_sanity.png")
