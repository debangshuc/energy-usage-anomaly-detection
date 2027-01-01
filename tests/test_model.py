"""Tests for the gradient-boosted expected-usage model (M12 gates)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_anomaly.config import load_config
from energy_anomaly.data import load_1min
from energy_anomaly.detector import EventEngine
from energy_anomaly.evaluation import compute_feature_importance, expected_quality
from energy_anomaly.model import (
    GradientBoostExpectedModel,
    load_gradient_boost_model,
    save_gradient_boost_model,
    train_gradient_boost_model,
)
from energy_anomaly.pipeline import FixedClock, Pipeline
from energy_anomaly.store import (
    connect,
    get_meta,
    init_db,
    insert_readings,
    set_meta,
    ts_to_str,
)

SAMPLE_START = pd.Timestamp("2015-01-06 08:00:00")


def _small_cfg(tmp_path: Path) -> dict:
    """Real config with tiny GBM params and temp artifact paths (fast tests)."""
    cfg = copy.deepcopy(load_config())
    cfg["model"]["params"]["max_iter"] = 10
    cfg["model"]["params"]["learning_rate"] = 0.2
    cfg["model"]["artifact_path"] = str(tmp_path / "artifacts" / "gbm.joblib")
    cfg["model"]["meta_path"] = str(tmp_path / "artifacts" / "gbm_meta.json")
    cfg["pipeline"]["model"] = "gradient_boosting"
    return cfg


@pytest.fixture(scope="module")
def aggregate() -> pd.Series:
    return load_1min(1)["aggregate_kw"].astype("float64")


@pytest.fixture(scope="module")
def sample_series(aggregate) -> pd.Series:
    return aggregate.loc[SAMPLE_START : SAMPLE_START + pd.Timedelta(minutes=179)]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gbm")
    cfg = _small_cfg(tmp)
    model, metadata = train_gradient_boost_model(cfg, save=True)
    return cfg, model, metadata


# -------------------------------------------------------------- training


def test_train_uses_fit_slice_only_and_saves_artifacts(trained):
    cfg, model, metadata = trained
    assert isinstance(model, GradientBoostExpectedModel)
    assert model.model_version == "hist-gbm-v1"
    fit_end = pd.Timestamp(cfg["split"]["fit_end"])
    assert pd.Timestamp(metadata["fit_start"]) < pd.Timestamp(metadata["fit_end"]) < fit_end
    assert pd.Timestamp(metadata["train_end"]) < pd.Timestamp(metadata["calibration_start"])
    assert pd.Timestamp(metadata["calibration_end"]) < fit_end
    assert metadata["train_rows"] > 100_000 and metadata["calibration_rows"] > 10_000
    assert metadata["train_rows"] + metadata["calibration_rows"] <= metadata["train_rows"] + 87_500
    assert metadata["features"] == cfg["model"]["features"]
    assert metadata["residual_calibration"]["mae_kw"] > 0
    assert metadata["spread"]["mode"] == "max_slot_and_trailing_std"

    artifact = Path(cfg["model"]["artifact_path"])
    meta_path = Path(cfg["model"]["meta_path"])
    assert artifact.exists() and artifact.stat().st_size > 1000
    side = json.loads(meta_path.read_text(encoding="utf-8"))
    assert side["model_version"] == "hist-gbm-v1"
    assert side["features"] == cfg["model"]["features"]
    assert side["artifact_file"] == "gbm.joblib"


def test_training_is_reproducible_with_fixed_seed(tmp_path, sample_series):
    cfg1 = _small_cfg(tmp_path / "a")
    cfg2 = _small_cfg(tmp_path / "b")
    m1, meta1 = train_gradient_boost_model(cfg1, save=False)
    m2, meta2 = train_gradient_boost_model(cfg2, save=False)
    p1 = m1.predict(sample_series)
    p2 = m2.predict(sample_series)
    assert np.array_equal(p1["expected_kw"].to_numpy(), p2["expected_kw"].to_numpy())
    assert np.array_equal(p1["spread_kw"].to_numpy(), p2["spread_kw"].to_numpy())
    assert meta1["train_rows"] == meta2["train_rows"]
    assert meta1["residual_calibration"] == meta2["residual_calibration"]


# --------------------------------------------------------------- predict


def test_predict_returns_expected_and_max_slot_trailing_spread(trained, sample_series):
    cfg, model, _ = trained
    pred = model.predict(sample_series)
    assert list(pred.columns) == ["expected_kw", "spread_kw"]
    assert pred.index.equals(sample_series.index)
    assert np.isfinite(pred["expected_kw"].to_numpy()).all()
    assert np.isfinite(pred["spread_kw"].to_numpy()).all()
    floor = float(cfg["model"]["spread"]["floor_kw"])
    assert (pred["spread_kw"] >= floor - 1e-12).all()

    # spread == max(slot spread, trailing 60-min std) clipped at floor
    w = int(cfg["model"]["spread"]["trailing_window_minutes"])
    mp = int(cfg["model"]["spread"]["trailing_min_periods"])
    slot = pd.Series(model.spread_profile.predict(sample_series.index)["spread_kw"].to_numpy(), index=sample_series.index)
    trail = sample_series.shift(1).rolling(w, min_periods=mp).std(ddof=0)
    expected_spread = slot.copy()
    has_trail = trail.notna()
    expected_spread[has_trail] = np.maximum(slot[has_trail], trail[has_trail])
    expected_spread = expected_spread.clip(lower=floor)
    np.testing.assert_allclose(pred["spread_kw"].to_numpy(), expected_spread.to_numpy(), rtol=0, atol=1e-12)
    # first rows before min_periods have no trailing std -> plain slot spread (>= floor)
    assert not has_trail.iloc[0]
    assert pred["spread_kw"].iloc[0] == pytest.approx(slot.iloc[0])


def test_predict_is_causal_no_future_leakage(trained, sample_series):
    _, model, _ = trained
    s = sample_series.iloc[:120].copy()
    pred_full = model.predict(s)

    # mutate everything after cut -> predictions at <= cut unchanged
    cut = s.index[90]
    s_future = s.copy()
    s_future.loc[s.index > cut] = 99.0
    pred_future = model.predict(s_future)
    pd.testing.assert_frame_equal(pred_full.loc[:cut], pred_future.loc[:cut], check_freq=False)

    # mutate the current reading at cut -> same-row expected & spread unchanged
    s_now = s.copy()
    s_now.loc[cut] = 50.0
    pred_now = model.predict(s_now)
    assert pred_now.loc[cut, "expected_kw"] == pred_full.loc[cut, "expected_kw"]
    assert pred_now.loc[cut, "spread_kw"] == pred_full.loc[cut, "spread_kw"]
    # ... but the next minute's spread (trailing std) and expected (lag/rolling) do change
    next_ts = s.index[91]
    assert pred_now.loc[next_ts, "spread_kw"] != pred_full.loc[next_ts, "spread_kw"]


def test_save_load_roundtrip(trained, sample_series, tmp_path):
    cfg, model, _ = trained
    loaded = load_gradient_boost_model(cfg["model"]["artifact_path"])
    assert loaded.model_version == model.model_version
    assert loaded.feature_cols == model.feature_cols
    p1 = model.predict(sample_series)
    p2 = loaded.predict(sample_series)
    assert np.array_equal(p1["expected_kw"].to_numpy(), p2["expected_kw"].to_numpy())
    assert np.array_equal(p1["spread_kw"].to_numpy(), p2["spread_kw"].to_numpy())

    # save/load into a new location also works
    other = save_gradient_boost_model(model, tmp_path / "copy.joblib", tmp_path / "copy.json")
    assert other.exists()
    assert json.loads((tmp_path / "copy.json").read_text(encoding="utf-8"))["model_version"] == "hist-gbm-v1"
    assert np.array_equal(load_gradient_boost_model(other).predict(sample_series)["expected_kw"].to_numpy(),
                          p1["expected_kw"].to_numpy())


def test_predict_rejects_non_series(trained):
    _, model, _ = trained
    with pytest.raises(TypeError):
        model.predict(pd.date_range("2024-01-01", periods=5, freq="1min"))


# ------------------------------------------------------------- pipeline


def test_pipeline_uses_gbm_with_history_from_db(trained, sample_series, tmp_path):
    cfg, model, _ = trained
    cfg2 = copy.deepcopy(cfg)
    cfg2["min_history"]["cold_start_days"] = 0
    db = tmp_path / "pipe_gbm.db"
    init_db(db)
    conn = connect(db)
    try:
        series = sample_series.iloc[:150]
        with conn:
            insert_readings(conn, [(ts_to_str(t), float(v), 0) for t, v in series.items()])
            set_meta(conn, "pipeline.history_start", ts_to_str(series.index[0]))
        engine = EventEngine(conn, alert_threshold=50.0, recovery_threshold=25.0, persistence=2,
                             make_chart=False, chart_dir=tmp_path / "charts")
        pipe = Pipeline(conn, cfg2, clock=FixedClock(series.index[-1]), engine=engine, dry_run=True)
        assert isinstance(pipe.model, GradientBoostExpectedModel)
        stats = pipe.run_once()
        assert stats["scored"] == 150 and stats["processed"] == 150
        assert stats["cursor_after"] == ts_to_str(series.index[-1])

        # stored expected/spread == offline model predictions on the same series window
        offline = model.predict(series)
        rows = conn.execute("SELECT ts, expected_kw, spread_kw, model_version FROM scores ORDER BY ts").fetchall()
        assert len(rows) == 150
        assert {r["model_version"] for r in rows} == {model.model_version}
        np.testing.assert_allclose(np.array([r["expected_kw"] for r in rows]),
                                   offline["expected_kw"].to_numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.array([r["spread_kw"] for r in rows]),
                                   offline["spread_kw"].to_numpy(), rtol=0, atol=1e-12)
    finally:
        conn.close()


# ------------------------------------------------------------ diagnostics


def test_expected_quality_and_feature_importance(trained, aggregate):
    cfg, model, _ = trained
    # expected_quality on a small window around the tune slice start
    tune_slice = aggregate.loc["2014-12-10":"2014-12-12"]
    preds = {
        "gbm": model.predict(tune_slice),
        "profile": model.spread_profile.predict(tune_slice.index)[["expected_kw", "spread_kw"]],
    }
    eq = expected_quality(tune_slice, preds, "2014-12-10", "2014-12-13")
    assert set(eq) == {"gbm", "profile"}
    for m in eq.values():
        assert m["n"] > 1000 and m["mae_kw"] > 0 and m["rmse_kw"] >= m["mae_kw"] - 1e-9

    fi = compute_feature_importance(model, tune_slice, cfg, sample_rows=300, n_repeats=2, seed=7)
    assert list(fi.columns) == ["feature", "mae_increase_kw", "relative_increase"]
    assert len(fi) == len(cfg["model"]["features"])
    assert set(fi["feature"]) == set(cfg["model"]["features"])
    assert np.isfinite(fi["mae_increase_kw"].to_numpy()).all()
    # sorted descending by importance
    assert fi["mae_increase_kw"].is_monotonic_decreasing
