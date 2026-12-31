"""Calendar/lag features and the robust seasonal-profile expected-usage baseline.

Slot definition (M4)
--------------------
A *slot* is a time-of-day bucket crossed with a day group:

    slot        = minute_of_day // bucket_minutes            (default 15 min -> 96 slots)
    day_group   = weekend (Sat/Sun) vs weekday (Mon-Fri)     if weekend_grouping=True
                = weekday index 0..6                         otherwise
    slot_key    = day_group * n_slots + slot

With the defaults there are 2 x 96 = 192 slots. The same key is used by the profile
and stored alongside the calendar features for the GBM.

Leakage rules
-------------
* Lag features at time t use readings from t - N minutes (strictly in the past).
* Rolling features are computed on ``series.shift(1)``, i.e. the window ends at t-1.
* Calendar features are known in advance.
* The seasonal profile is fitted ONLY on the data passed to ``SeasonalProfile.fit``
  (the fit slice); ``predict`` needs nothing but the timestamps.

Cold start
----------
No reading is scored until ``cold_start_days`` (default 7) have elapsed since the first
reading of the series: see ``scorable_mask``. The profile also requires a minimum number
of samples per slot; thin slots fall back to the pooled time slot, then to global stats.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from energy_anomaly.config import load_config, resolve_path

PROFILE_MODEL_VERSION = "seasonal-profile-v1"
MAD_SCALE = 1.4826  # 1 / Phi^-1(0.75): makes MAD comparable to a std for normal data
IQR_SCALE = 1.349  # makes IQR comparable to a std for normal data


def _as_minute_grid(series: pd.Series) -> pd.Series:
    """Validate and (if needed) reindex a series to a strict 1-minute grid."""
    if not isinstance(series, pd.Series):
        raise TypeError("expected a pandas Series indexed by timestamps")
    s = series.copy()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        raise ValueError("series index must be naive UTC (tz-naive)")
    if not idx.is_monotonic_increasing:
        raise ValueError("series index must be sorted ascending")
    if idx.has_duplicates:
        raise ValueError("series index has duplicate timestamps")
    if len(idx) == 0:
        return s
    full = pd.date_range(idx.min(), idx.max(), freq="1min")
    if not idx.equals(full):
        s = s.reindex(full)
    s.index.name = "ts"
    return s


def slot_keys(
    index: pd.DatetimeIndex,
    bucket_minutes: int = 15,
    weekend_grouping: bool = True,
) -> np.ndarray:
    """Integer slot key for each timestamp (day_group * n_slots + time-slot)."""
    if bucket_minutes <= 0 or 1440 % bucket_minutes != 0:
        raise ValueError("bucket_minutes must divide 1440 evenly")
    idx = pd.DatetimeIndex(index)
    n_slots = 1440 // bucket_minutes
    minutes = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
    slot = minutes // bucket_minutes
    weekday = idx.day_of_week.to_numpy()
    day_group = (weekday >= 5).astype(np.int64) if weekend_grouping else weekday.astype(np.int64)
    return day_group * n_slots + slot


def registry_size(bucket_minutes: int = 15, weekend_grouping: bool = True) -> tuple[int, int]:
    """Return (n_day_groups, n_slots) for the given configuration."""
    if bucket_minutes <= 0 or 1440 % bucket_minutes != 0:
        raise ValueError("bucket_minutes must divide 1440 evenly")
    return (2 if weekend_grouping else 7), 1440 // bucket_minutes


def scorable_mask(
    index: pd.DatetimeIndex,
    history_start: Any,
    cold_start_days: int = 7,
) -> pd.Series:
    """Boolean mask: True for timestamps at/after ``history_start + cold_start_days``.

    Readings before that are warm-up and must not be scored (no alerts).
    """
    idx = pd.DatetimeIndex(index)
    start = pd.Timestamp(history_start)
    if start.tzinfo is not None:
        start = start.tz_convert("UTC").tz_localize(None)
    cutoff = start + pd.Timedelta(days=int(cold_start_days))
    return pd.Series(idx >= cutoff, index=idx, name="scorable")


# ----------------------------------------------------------------------- features


def make_features(series: pd.Series, cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Build calendar + lag/rolling features that only look backwards in time.

    ``series`` is 1-minute power in kW (NaN inside long gaps is fine). Returns a frame
    aligned to the strict 1-minute grid of the series.
    """
    cfg = cfg or load_config()
    bucket = int(cfg["slots"]["bucket_minutes"])
    weekend_grouping = bool(cfg["slots"]["weekend_grouping"])
    lag_minutes = [int(v) for v in cfg["windows"]["lag_minutes"]]
    rolling_minutes = [int(v) for v in cfg["windows"]["rolling_minutes"]]

    s = _as_minute_grid(series)
    idx = s.index
    n_groups, n_slots = registry_size(bucket, weekend_grouping)

    feats = pd.DataFrame(index=idx)
    minutes = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
    feats["minute_of_day"] = minutes.astype("int16")
    feats["slot"] = (minutes // bucket).astype("int16")
    feats["weekday"] = idx.day_of_week.to_numpy().astype("int8")
    feats["is_weekend"] = (idx.day_of_week.to_numpy() >= 5).astype("int8")
    feats["slot_key"] = slot_keys(idx, bucket, weekend_grouping).astype("int16")

    for lag in lag_minutes:
        feats[f"lag_{lag}"] = s.shift(lag).astype("float32")

    past = s.shift(1)  # exclude the current reading from every rolling window
    for w in rolling_minutes:
        min_periods = max(1, w // 2)
        roll = past.rolling(window=w, min_periods=min_periods)
        feats[f"rolling_mean_{w}"] = roll.mean().astype("float32")
        feats[f"rolling_std_{w}"] = roll.std(ddof=0).astype("float32")

    assert n_groups in (2, 7) and n_slots > 0
    return feats


# --------------------------------------------------------------- seasonal profile


@dataclass
class SeasonalProfile:
    """Robust expected usage + spread per (day_group, time_of_day_slot).

    Location is the slot median. Spread is a robust scale of the fit values in the slot,
    chosen in this order:
      1. MAD-based sigma  (1.4826 * median(|x - median|))
      2. IQR-based sigma  ((q75 - q25) / 1.349)
      3. pooled global residual sigma (1.4826 * MAD of actual - slot_location)
      4. absolute floor ``min_spread_kw``
    A slot with fewer than ``min_slot_samples`` valid fit values pools the same time slot
    across all day groups; if that is still thin it uses the global median, then the
    spread fallback chain above.
    """

    bucket_minutes: int = 15
    weekend_grouping: bool = True
    n_day_groups: int = 2
    n_slots: int = 96
    location: list[float] = field(default_factory=list)  # expected kW per slot key
    spread: list[float] = field(default_factory=list)  # scale kW per slot key
    fallback: list[str] = field(default_factory=list)  # per-slot source label
    fit_start: str | None = None
    fit_end: str | None = None
    fit_rows: int = 0
    valid_rows: int = 0
    min_slot_samples: int = 30
    min_spread_kw: float = 0.02
    global_median: float = 0.0
    global_spread: float = 0.0
    model_version: str = PROFILE_MODEL_VERSION
    created_at: str | None = None

    # -- helpers -------------------------------------------------------------
    @property
    def n_keys(self) -> int:
        return self.n_day_groups * self.n_slots

    def _check_bucket(self, bucket_minutes: int, weekend_grouping: bool) -> int:
        n_groups, n_slots = registry_size(bucket_minutes, weekend_grouping)
        if n_groups != self.n_day_groups or n_slots != self.n_slots:
            raise ValueError("timestamps/config do not match the fitted profile slot layout")
        return n_groups

    # -- fit -----------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        series: pd.Series,
        bucket_minutes: int = 15,
        weekend_grouping: bool = True,
        min_slot_samples: int = 30,
        min_spread_kw: float = 0.02,
    ) -> "SeasonalProfile":
        """Fit the profile on the given (fit-slice) 1-minute series."""
        s = _as_minute_grid(series)
        n_groups, n_slots = registry_size(bucket_minutes, weekend_grouping)
        n_keys = n_groups * n_slots

        values = s.to_numpy(dtype="float64")
        valid = np.isfinite(values)
        idx = s.index
        keys = slot_keys(idx, bucket_minutes, weekend_grouping)
        valid_keys = keys[valid]
        valid_vals = values[valid]

        if valid_vals.size == 0:
            raise ValueError("cannot fit a seasonal profile on an all-NaN series")

        global_median = float(np.median(valid_vals))

        # time slot index (0..n_slots-1) for pooling across day groups
        slot_part = valid_keys % n_slots

        location = np.full(n_keys, global_median, dtype="float64")
        source = ["global"] * n_keys

        # pass 1: location (median) for every key
        for key in range(n_keys):
            vals = valid_vals[valid_keys == key]
            if vals.size >= min_slot_samples:
                location[key] = float(np.median(vals))
                source[key] = "slot"
                continue
            pooled = valid_vals[slot_part == (key % n_slots)]
            if pooled.size >= min_slot_samples:
                location[key] = float(np.median(pooled))
                source[key] = "pooled_time_slot"

        # global residual spread across all valid fit rows
        residuals = valid_vals - location[valid_keys]
        mad_global = 1.4826 * float(np.median(np.abs(residuals - np.median(residuals))))
        global_spread = float(max(mad_global, min_spread_kw))

        # pass 2: spread per key with explicit fallback chain
        spread = np.full(n_keys, global_spread, dtype="float64")
        fallback = [f"{source[k]}" for k in range(n_keys)]
        for key in range(n_keys):
            if source[key] == "slot":
                sample = valid_vals[valid_keys == key]
            elif source[key] == "pooled_time_slot":
                sample = valid_vals[slot_part == (key % n_slots)]
            else:
                sample = valid_vals

            med = float(np.median(sample)) if sample.size else global_median
            mad = 1.4826 * float(np.median(np.abs(sample - med))) if sample.size else 0.0
            if mad >= min_spread_kw:
                spread[key] = mad
                fallback[key] = f"{source[key]}+mad"
                continue
            if sample.size >= 2:
                q75, q25 = np.percentile(sample, [75, 25])
                iqr_sigma = float(q75 - q25) / 1.349
            else:
                iqr_sigma = 0.0
            if iqr_sigma >= min_spread_kw:
                spread[key] = iqr_sigma
                fallback[key] = f"{source[key]}+iqr"
                continue
            if global_spread > min_spread_kw:
                spread[key] = global_spread
                fallback[key] = f"{source[key]}+global"
            else:
                spread[key] = min_spread_kw
                fallback[key] = f"{source[key]}+floor"

        return cls(
            bucket_minutes=int(bucket_minutes),
            weekend_grouping=bool(weekend_grouping),
            n_day_groups=n_groups,
            n_slots=n_slots,
            location=[float(v) for v in location],
            spread=[float(v) for v in spread],
            fallback=fallback,
            fit_start=str(idx.min()),
            fit_end=str(idx.max()),
            fit_rows=int(len(idx)),
            valid_rows=int(valid_vals.size),
            min_slot_samples=int(min_slot_samples),
            min_spread_kw=float(min_spread_kw),
            global_median=global_median,
            global_spread=global_spread,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    # -- predict -------------------------------------------------------------
    def predict(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        """Expected usage (kW) and spread (kW) for each timestamp; uses timestamps only."""
        idx = pd.DatetimeIndex(index)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        self._check_bucket(self.bucket_minutes, self.weekend_grouping)
        keys = slot_keys(idx, self.bucket_minutes, self.weekend_grouping)
        loc = np.asarray(self.location, dtype="float64")[keys]
        spr = np.asarray(self.spread, dtype="float64")[keys]
        return pd.DataFrame({"expected_kw": loc, "spread_kw": spr}, index=idx)

    def predict_series(self, series: pd.Series) -> pd.DataFrame:
        """Predict on the strict 1-minute grid of ``series`` (values are ignored)."""
        s = _as_minute_grid(series)
        return self.predict(s.index)

    # -- persistence ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SeasonalProfile":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SeasonalProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def fallback_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for label in self.fallback:
            counts[label] = counts.get(label, 0) + 1
        return counts


# ------------------------------------------------------------------ config glue


def fit_slice(series: pd.Series, cfg: Mapping[str, Any] | None = None) -> pd.Series:
    """Return the fit slice of ``series`` (timestamps strictly before split.fit_end)."""
    cfg = cfg or load_config()
    fit_end = cfg["split"]["fit_end"]
    if fit_end is None:
        raise ValueError("config split.fit_end is not set")
    cut = pd.Timestamp(fit_end)
    s = _as_minute_grid(series)
    return s[s.index < cut]


def fit_profile_from_config(
    cfg: Mapping[str, Any] | None = None,
    home: int | None = None,
    save: bool = True,
) -> SeasonalProfile:
    """Load the tracked 1-min data, fit the profile on the fit slice, save the artifact."""
    from energy_anomaly.data import load_1min

    cfg = cfg or load_config()
    home = int(home if home is not None else cfg["data"]["primary_home"])
    df = load_1min(home)
    fit_series = fit_slice(df["aggregate_kw"], cfg)
    profile = SeasonalProfile.fit(
        fit_series,
        bucket_minutes=int(cfg["slots"]["bucket_minutes"]),
        weekend_grouping=bool(cfg["slots"]["weekend_grouping"]),
        min_slot_samples=int(cfg["profile"]["min_slot_samples"]),
        min_spread_kw=float(cfg["profile"]["min_spread_kw"]),
    )
    if save:
        path = resolve_path(cfg["profile"]["artifact_path"])
        profile.save(path)
    return profile
