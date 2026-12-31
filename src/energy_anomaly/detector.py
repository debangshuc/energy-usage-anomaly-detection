"""Normalised residual scoring, persistence triggering and threshold selection (M5).

Score
-----
    score[t] = (actual[t] - expected[t]) / spread[t]

* Negative scores can never trigger an alert (``detect_triggers`` requires score > 0).
* Missing readings (NaN actual) produce a NaN score, which breaks a run and never alerts.
* ``spread`` must be strictly positive wherever it is provided; a zero/negative spread is
  a configuration/fit error and raises ValueError (the profile guarantees a floor).

Triggers
--------
A *trigger* is the first timestamp at which ``persistence`` consecutive 1-minute readings
all have ``score >= threshold`` (and > 0). One sustained run of high scores produces
exactly one trigger, at the confirmation reading. A NaN reading breaks the run.
Inputs must sit on a strict 1-minute grid (the tracked REFIT grid already does).

Evaluation matching (used by threshold tuning here and by M11)
---------------------------------------------------------------
An injected event with window [onset, end] is *detected* if a trigger falls in
[onset, min(onset + detection_window, end)]. A trigger that overlaps no event window
(onset <= t <= end) is a *false alarm*.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_PERSISTENCE = 2
DEFAULT_WINDOW_MINUTES = 5


# ----------------------------------------------------------------------- scoring


def compute_scores(actual: pd.Series, expected: pd.Series, spread: pd.Series) -> pd.Series:
    """Return the normalised residual score series aligned to ``actual.index``."""
    if not isinstance(actual, pd.Series):
        raise TypeError("actual must be a pandas Series")
    idx = actual.index
    a = actual.astype("float64")
    e = pd.Series(expected, index=expected.index).reindex(idx).astype("float64") if isinstance(expected, pd.Series) else pd.Series(expected, index=idx, dtype="float64")
    s = pd.Series(spread, index=spread.index).reindex(idx).astype("float64") if isinstance(spread, pd.Series) else pd.Series(spread, index=idx, dtype="float64")

    if (s.notna() & (s <= 0)).any():
        bad = int((s.notna() & (s <= 0)).sum())
        raise ValueError(f"spread must be strictly positive ({bad} non-positive values)")

    out = (a - e) / s
    out = out.where(a.notna() & e.notna() & s.notna())
    out.name = "score"
    return out


def _check_grid(index: pd.DatetimeIndex) -> None:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        raise ValueError("scores index must be naive UTC")
    if not idx.is_monotonic_increasing:
        raise ValueError("scores index must be sorted ascending")
    if idx.has_duplicates:
        raise ValueError("scores index has duplicate timestamps")
    if len(idx) > 1:
        step = idx[1] - idx[0]
        if step != pd.Timedelta(minutes=1):
            raise ValueError("scores must be on a strict 1-minute grid")
        if not ((idx[1:] - idx[:-1]) == pd.Timedelta(minutes=1)).all():
            raise ValueError("scores must be on a strict 1-minute grid")


def detect_triggers(
    scores: pd.Series,
    threshold: float,
    persistence: int = DEFAULT_PERSISTENCE,
) -> pd.Series:
    """Boolean series, True at the confirmation reading of each high-score run.

    Only the first timestamp of each run (the ``persistence``-th consecutive reading above
    the threshold) is True, so one sustained run yields exactly one trigger.
    Scores <= 0 never count, even when ``threshold`` is zero or negative.
    """
    if persistence < 1:
        raise ValueError("persistence must be >= 1")
    _check_grid(pd.DatetimeIndex(scores.index))
    arr = scores.to_numpy(dtype="float64")
    n = arr.size
    above = np.isfinite(arr) & (arr > 0) & (arr >= float(threshold))

    confirmed = np.ones(n, dtype=bool)
    for k in range(persistence):
        shifted = np.zeros(n, dtype=bool)
        if k == 0:
            shifted = above
        elif k < n:
            shifted[k:] = above[:-k]
        confirmed &= shifted
    prev = np.zeros(n, dtype=bool)
    if n > 1:
        prev[1:] = confirmed[:-1]
    trig = confirmed & ~prev
    return pd.Series(trig, index=scores.index, name="trigger")


def trigger_times(
    scores: pd.Series,
    threshold: float,
    persistence: int = DEFAULT_PERSISTENCE,
) -> pd.DatetimeIndex:
    """Timestamps at which confirmed triggers fire."""
    mask = detect_triggers(scores, threshold, persistence)
    return pd.DatetimeIndex(mask.index[mask.to_numpy()])


# ---------------------------------------------------------------------- matching


def evaluate_triggers(
    triggers: pd.DatetimeIndex | Sequence[Any],
    events: pd.DataFrame,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
) -> dict[str, Any]:
    """Match triggers against injected event windows.

    ``events`` needs columns ``onset_ts`` and ``end_ts`` (inclusive minute of the event).
    Returns counts, recall, false alarms and detection delays (minutes from onset).
    """
    trig = pd.DatetimeIndex(pd.to_datetime(pd.Series(triggers, dtype="object"))).sort_values()
    trig = trig.unique()
    n_events = int(len(events))
    if n_events:
        onsets = pd.DatetimeIndex(pd.to_datetime(events["onset_ts"]))
        ends = pd.DatetimeIndex(pd.to_datetime(events["end_ts"]))
    else:
        onsets = pd.DatetimeIndex([])
        ends = pd.DatetimeIndex([])

    window = pd.Timedelta(minutes=int(window_minutes))
    delays: list[float] = []
    detected_flags: list[bool] = []
    for i in range(n_events):
        onset = onsets[i]
        end = ends[i]
        latest = min(onset + window, end)
        cand = trig[(trig >= onset) & (trig <= latest)]
        if len(cand):
            detected_flags.append(True)
            delays.append((cand[0] - onset).total_seconds() / 60.0)
        else:
            detected_flags.append(False)

    # false alarms: triggers overlapping no event window [onset, end]
    fa = 0
    if len(trig):
        if n_events == 0:
            fa = int(len(trig))
        else:
            for t in trig:
                overlaps = bool(np.any((onsets <= t) & (t <= ends)))
                if not overlaps:
                    fa += 1

    detected = int(sum(detected_flags))
    return {
        "n_events": n_events,
        "detected": detected,
        "recall": (detected / n_events) if n_events else None,
        "false_alarms": int(fa),
        "triggers_total": int(len(trig)),
        "delays_min": delays,
        "median_delay_min": float(np.median(delays)) if delays else None,
    }


# ---------------------------------------------------------------------- tuning


def default_candidate_thresholds(scores: pd.Series) -> np.ndarray:
    """Reasonable positive threshold grid built from the score distribution."""
    arr = scores.to_numpy(dtype="float64")
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return np.array([1.0, 5.0, 10.0], dtype="float64")
    qs = np.quantile(arr, np.linspace(0.50, 0.9995, 250))
    ints = np.arange(0.5, 30.01, 0.5)
    above_max = np.array([float(arr.max()) * 1.05, float(arr.max()) + 1.0])
    grid = np.concatenate([qs, ints, above_max])
    grid = np.round(grid.astype("float64"), 6)
    return np.unique(grid[grid > 0])


def tune_threshold(
    scores_with_events: pd.Series,
    events: pd.DataFrame,
    slice_days: float,
    target_false_alarms_per_day: float = 1.0,
    persistence: int = DEFAULT_PERSISTENCE,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
    candidates: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Grid-search the alert threshold on the tune slice.

    Selection rule: among thresholds whose false alarms/day <= target, maximise event
    recall; break ties by fewer false alarms, then by the higher (more conservative)
    threshold. If the budget is unreachable the closest point (lowest FA/day, then highest
    recall) is returned with ``budget_met=False``.

    ``slice_days`` is the number of calendar days in the evaluated slice.
    """
    if slice_days <= 0:
        raise ValueError("slice_days must be positive")
    cand = np.asarray(list(candidates) if candidates is not None else default_candidate_thresholds(scores_with_events), dtype="float64")
    cand = np.unique(cand)

    rows: list[dict[str, Any]] = []
    for t in cand:
        trig = trigger_times(scores_with_events, float(t), persistence=persistence)
        res = evaluate_triggers(trig, events, window_minutes=window_minutes)
        fa_per_day = res["false_alarms"] / float(slice_days)
        rows.append(
            {
                "threshold": float(t),
                "recall": res["recall"],
                "detected": res["detected"],
                "n_events": res["n_events"],
                "false_alarms": res["false_alarms"],
                "fa_per_day": float(fa_per_day),
                "triggers_total": res["triggers_total"],
                "median_delay_min": res["median_delay_min"],
            }
        )

    eps = 1e-9
    feasible = [r for r in rows if r["fa_per_day"] <= float(target_false_alarms_per_day) + eps]
    if feasible:
        selected = max(
            feasible,
            key=lambda r: (r["recall"] if r["recall"] is not None else -1.0, -r["fa_per_day"], r["threshold"]),
        )
        budget_met = True
    else:
        selected = min(
            rows,
            key=lambda r: (r["fa_per_day"], -(r["recall"] if r["recall"] is not None else -1.0)),
        )
        budget_met = False

    return {
        "selected": selected,
        "budget_met": budget_met,
        "target_false_alarms_per_day": float(target_false_alarms_per_day),
        "slice_days": float(slice_days),
        "persistence": int(persistence),
        "window_minutes": int(window_minutes),
        "candidates": rows,
    }
