"""Gradient-boosted expected-usage model (M12).

Design (selected on the tune slice, holdout untouched)
------------------------------------------------------
* Model: ``HistGradientBoostingRegressor`` (L1 / absolute-error loss) predicting the
  aggregate power at time t from **calendar + 60-minute context** features:
  ``minute_of_day, slot, weekday, is_weekend, slot_key, lag_60, rolling_mean_60,
  rolling_std_60``. Short lags (1, 5 min) are deliberately excluded: with a 1-minute
  persistence/step-like series the model predicts the current spike from the previous
  minute, so a confirmed (2-reading) surge never accumulates signal.
* Training data: fit slice only (timestamps < split.fit_end). Chronological
  fit-train / fit-calibration split (85 % / 15 %) inside the fit slice.
* Spread for scoring: ``max(slot_spread, trailing_std_60)``, where ``slot_spread`` is the
  robust residual scale per time-of-day x weekday/weekend slot fitted on the fit
  calibration residuals (SeasonalProfile fallback chain), and ``trailing_std_60`` is the
  std of the previous 60 readings (shifted by 1, min_periods 30), floored at 0.02 kW.
  This lets the score adapt to quiet night periods and volatile daytime periods.
* Artifact: joblib bundle (regressor + spread profile + metadata) plus a JSON sidecar.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from energy_anomaly.config import load_config, resolve_path
from energy_anomaly.data import load_1min
from energy_anomaly.features import SeasonalProfile, make_features
from energy_anomaly.store import ts_to_str, utc_now_iso

MODEL_VERSION = "hist-gbm-v1"

DEFAULT_FEATURES = [
    "minute_of_day",
    "slot",
    "weekday",
    "is_weekend",
    "slot_key",
    "lag_60",
    "rolling_mean_60",
    "rolling_std_60",
]


@dataclass
class GradientBoostExpectedModel:
    """Fitted GBM expected-usage model with its calibrated spread rule.

    ``predict(series)`` expects the 1-minute aggregate series (kW, strict grid or
    reindexable by minute) and returns ``expected_kw`` + ``spread_kw`` per timestamp.
    Only past readings feed the lag/rolling features (``features.make_features`` uses
    shifts), so predictions are causal.
    """

    regressor: Any
    feature_cols: list[str]
    spread_profile: SeasonalProfile
    trailing_window_minutes: int
    trailing_min_periods: int
    spread_floor_kw: float
    model_version: str
    metadata: dict[str, Any] = field(default_factory=dict)
    feature_cfg: dict[str, Any] = field(default_factory=dict)  # slots/windows for make_features
    lookback_minutes: int = 90
    requires_history: bool = True

    def predict(self, series: pd.Series) -> pd.DataFrame:
        """Expected kW and spread kW for every timestamp in ``series`` (Series of kW)."""
        if not isinstance(series, pd.Series):
            raise TypeError(
                "GradientBoostExpectedModel.predict expects the 1-minute aggregate Series "
                "(past readings) so lag/rolling features can be built"
            )
        s = series.astype("float64")
        feats = make_features(s, self.feature_cfg)
        missing = [c for c in self.feature_cols if c not in feats.columns]
        if missing:
            raise ValueError(f"feature columns missing from make_features output: {missing}")
        expected = self.regressor.predict(feats[self.feature_cols].to_numpy(dtype="float64"))
        expected_s = pd.Series(np.asarray(expected, dtype="float64"), index=feats.index)

        slot_spread = pd.Series(
            self.spread_profile.predict(feats.index)["spread_kw"].to_numpy(dtype="float64"),
            index=feats.index,
        )
        trailing_std = (
            s.shift(1)
            .rolling(self.trailing_window_minutes, min_periods=self.trailing_min_periods)
            .std(ddof=0)
        ).reindex(feats.index)
        spread = slot_spread.copy()
        has_trail = trailing_std.notna()
        if has_trail.any():
            spread = spread.mask(has_trail, np.maximum(slot_spread, trailing_std.fillna(0.0)))
        spread = spread.clip(lower=float(self.spread_floor_kw))

        return pd.DataFrame(
            {"expected_kw": expected_s.to_numpy(dtype="float64"), "spread_kw": spread.to_numpy(dtype="float64")},
            index=feats.index,
        )


def _model_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("model") or {})


def _spread_settings(mcfg: Mapping[str, Any]) -> dict[str, Any]:
    s = dict(mcfg.get("spread") or {})
    return {
        "mode": str(s.get("mode", "max_slot_and_trailing_std")),
        "trailing_window_minutes": int(s.get("trailing_window_minutes", 60)),
        "trailing_min_periods": int(s.get("trailing_min_periods", 30)),
        "floor_kw": float(s.get("floor_kw", 0.02)),
        "min_slot_samples": int(s.get("min_slot_samples", 30)),
    }


def train_gradient_boost_model(
    cfg: Mapping[str, Any] | None = None,
    save: bool = True,
) -> tuple[GradientBoostExpectedModel, dict[str, Any]]:
    """Train the GBM on the fit slice only; calibrate spread on the fit-calibration part."""
    cfg = cfg or load_config()
    mcfg = _model_cfg(cfg)
    if not mcfg:
        raise ValueError("config.yaml is missing the `model:` block")
    seed = int(mcfg.get("seed", 42))
    params = dict(mcfg.get("params") or {})
    params.setdefault("random_state", seed)
    feature_cols = list(mcfg.get("features") or DEFAULT_FEATURES)
    train_fraction = float(mcfg.get("train_fraction", 0.85))
    if not (0.5 <= train_fraction < 1.0):
        raise ValueError("model.train_fraction must be in [0.5, 1.0)")
    spread_cfg = _spread_settings(mcfg)
    if spread_cfg["mode"] != "max_slot_and_trailing_std":
        raise ValueError(f"unsupported model.spread.mode: {spread_cfg['mode']!r}")
    version = str(mcfg.get("version", MODEL_VERSION))

    primary = int(cfg["data"]["primary_home"])
    aggregate = load_1min(primary)["aggregate_kw"].astype("float64")
    aggregate.index.name = "ts"
    fit_end = pd.Timestamp(cfg["split"]["fit_end"])
    if pd.Timestamp(cfg["split"]["fit_end"]).tzinfo is not None:
        fit_end = fit_end.tz_convert("UTC").tz_localize(None)
    fit = aggregate.loc[aggregate.index < fit_end]
    if fit.empty:
        raise ValueError("fit slice is empty; check split.fit_end and data")

    feats = make_features(fit, cfg)
    missing = [c for c in feature_cols if c not in feats.columns]
    if missing:
        raise ValueError(f"configured model features not produced by make_features: {missing}")

    split_pos = int(len(fit) * train_fraction)
    calib_start = fit.index[split_pos]
    train_series = fit.loc[fit.index < calib_start]
    calib_series = fit.loc[fit.index >= calib_start]
    X_train = feats.loc[train_series.index, feature_cols]
    y_train = train_series
    ok = y_train.notna()
    X_train, y_train = X_train[ok], y_train[ok]
    if len(X_train) < 100:
        raise ValueError("too few valid training rows in the fit slice")

    regressor = HistGradientBoostingRegressor(**params)
    # fit/predict on numpy arrays so permutation importance and prediction call the same way
    regressor.fit(X_train.to_numpy(dtype="float64"), y_train.to_numpy(dtype="float64"))

    # residuals on the fit-calibration part (chronologically after training, still inside fit)
    pred_fit = pd.Series(regressor.predict(feats[feature_cols].to_numpy(dtype="float64")), index=fit.index)
    calib_residuals = (fit - pred_fit).loc[calib_series.index].dropna()
    if len(calib_residuals) < 100:
        raise ValueError("too few valid calibration residuals in the fit slice")
    spread_profile = SeasonalProfile.fit(
        calib_residuals,
        bucket_minutes=int(cfg["slots"]["bucket_minutes"]),
        weekend_grouping=bool(cfg["slots"]["weekend_grouping"]),
        min_slot_samples=spread_cfg["min_slot_samples"],
        min_spread_kw=spread_cfg["floor_kw"],
    )

    metadata: dict[str, Any] = {
        "model_version": version,
        "created_at": utc_now_iso(),
        "primary_home": primary,
        "fit_start": ts_to_str(fit.index.min()),
        "fit_end": ts_to_str(fit.index.max()),
        "train_start": ts_to_str(train_series.index.min()),
        "train_end": ts_to_str(train_series.index.max()),
        "train_rows": int(len(X_train)),
        "calibration_start": ts_to_str(calib_series.index.min()),
        "calibration_end": ts_to_str(calib_series.index.max()),
        "calibration_rows": int(len(calib_residuals)),
        "train_fraction": train_fraction,
        "features": feature_cols,
        "feature_cfg": {"slots": dict(cfg["slots"]), "windows": dict(cfg["windows"])},
        "params": params,
        "seed": seed,
        "residual_calibration": {
            "mae_kw": round(float(calib_residuals.abs().mean()), 4),
            "median_abs_kw": round(float(calib_residuals.abs().median()), 4),
            "rmse_kw": round(float(np.sqrt(np.mean(np.square(calib_residuals)))), 4),
        },
        "spread": {
            **spread_cfg,
            "fallback_counts": spread_profile.fallback_counts(),
        },
        "lookback_minutes": int(mcfg.get("lookback_minutes", 90)),
        "config": {"artifact_path": mcfg.get("artifact_path"), "meta_path": mcfg.get("meta_path")},
    }
    model = GradientBoostExpectedModel(
        regressor=regressor,
        feature_cols=feature_cols,
        spread_profile=spread_profile,
        trailing_window_minutes=spread_cfg["trailing_window_minutes"],
        trailing_min_periods=spread_cfg["trailing_min_periods"],
        spread_floor_kw=spread_cfg["floor_kw"],
        model_version=version,
        metadata=metadata,
        feature_cfg={"slots": dict(cfg["slots"]), "windows": dict(cfg["windows"])},
        lookback_minutes=int(mcfg.get("lookback_minutes", 90)),
    )
    if save:
        artifact = resolve_path(mcfg.get("artifact_path", "artifacts/gbm_model.joblib"))
        meta_path = resolve_path(mcfg.get("meta_path", "artifacts/gbm_model_meta.json"))
        save_gradient_boost_model(model, artifact, meta_path)
    return model, metadata


def save_gradient_boost_model(
    model: GradientBoostExpectedModel,
    artifact_path: str | Path,
    meta_path: str | Path | None = None,
) -> Path:
    """Persist the fitted model (joblib) and a human-readable JSON metadata sidecar."""
    artifact = Path(artifact_path)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact, compress=3)
    meta = dict(model.metadata)
    meta["artifact_bytes"] = artifact.stat().st_size
    meta["artifact_file"] = artifact.name
    if meta_path is not None:
        mp = Path(meta_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    model.metadata["artifact_bytes"] = meta["artifact_bytes"]
    model.metadata["artifact_file"] = meta["artifact_file"]
    return artifact


def load_gradient_boost_model(artifact_path: str | Path) -> GradientBoostExpectedModel:
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"GBM artifact missing at {path}; run scripts/train_gbm.py first")
    model = joblib.load(path)
    if not isinstance(model, GradientBoostExpectedModel):
        raise TypeError(f"unexpected object in {path}: {type(model)!r}")
    return model
