"""Score the tune slice and choose the initial alert threshold (M5).

Pipeline:
  1. load the seasonal-profile artifact (fit on the fit slice only);
  2. score the tune slice  [split.fit_end, split.tune_end);
  3. inject a deterministic set of *provisional* parametric spikes (M5 stopgap; M10
     replaces this with real appliance-profile replays);
  4. grid-search the threshold: max event recall subject to false alarms/day <= budget
     (tie-break: fewer false alarms, then higher threshold);
  5. persist thresholds + evidence in SQLite meta, write observed tune-slice scores to
     the `scores` table, and save reports/threshold_tuning.{json,png}.

Usage:
    python scripts/fit_profile.py      # once, produces the artifact
    python scripts/tune_threshold.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energy_anomaly.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from energy_anomaly.data import load_1min  # noqa: E402
from energy_anomaly.detector import (  # noqa: E402
    compute_scores,
    evaluate_triggers,
    trigger_times,
    tune_threshold,
)
from energy_anomaly.features import PROFILE_MODEL_VERSION, SeasonalProfile, fit_profile_from_config  # noqa: E402
from energy_anomaly.store import connect, get_meta, init_db, set_meta, upsert_scores, utc_now_iso  # noqa: E402


def slice_bounds(cfg) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(cfg["split"]["fit_end"])
    end = pd.Timestamp(cfg["split"]["tune_end"])
    if end <= start:
        raise ValueError("split.tune_end must be after split.fit_end")
    return start, end


def make_provisional_injections(
    actual: pd.Series,
    cfg,
    rng: np.random.Generator,
) -> tuple[pd.Series, pd.DataFrame]:
    """Add deterministic rectangular kW bumps to valid stretch of the tune series.

    PROVISIONAL (M5): parametrically drawn magnitudes/durations. These are only a
    stopgap so threshold selection can run before the real appliance-profile injection
    engine (M10) exists. Returns (modified_actual, events frame).
    """
    tcfg = cfg["tuning"]
    n_target = int(tcfg["provisional_event_count"])
    magnitudes = [float(v) for v in tcfg["magnitudes_kw"]]
    durations = [int(v) for v in tcfg["durations_min"]]
    spacing = pd.Timedelta(minutes=int(tcfg["min_spacing_minutes"]))
    max_dur = max(durations)

    arr = actual.to_numpy(dtype="float64")
    idx = actual.index
    valid = np.isfinite(arr)
    n = len(arr)

    # candidate onsets: start of a fully valid stretch of at least max_dur minutes
    ok_window = np.ones(n, dtype=bool)
    for d in range(max_dur):
        ok_window[: n - d] &= valid[d:]
    ok_window[n - max_dur + 1 :] = False
    cand_pos = np.flatnonzero(ok_window)
    rng.shuffle(cand_pos)

    chosen: list[int] = []
    for pos in cand_pos:
        if len(chosen) >= n_target:
            break
        if all(abs(idx[pos] - idx[c]) >= spacing for c in chosen):
            chosen.append(int(pos))
    chosen.sort()

    added = arr.copy()
    events = []
    for pos in chosen:
        mag = float(rng.choice(magnitudes))
        dur = int(rng.choice(durations))
        end_pos = min(pos + dur - 1, n - 1)
        added[pos : end_pos + 1] += mag
        events.append(
            {
                "event_id": len(events),
                "onset_ts": idx[pos],
                "end_ts": idx[end_pos],
                "duration_min": int(end_pos - pos + 1),
                "added_kw": mag,
            }
        )
    events_df = pd.DataFrame(events)
    return pd.Series(added, index=actual.index, name=actual.name), events_df


def _plot_curve(rows: list[dict], selected: dict, budget: float, out_path: Path) -> None:
    df = pd.DataFrame(rows).sort_values("threshold")
    # collapse many near-identical thresholds: keep thresholds up to the max useful score
    x = df["threshold"].to_numpy()
    recall = np.array([r if r is not None else np.nan for r in df["recall"]], dtype="float64") * 100.0
    fa = df["fa_per_day"].to_numpy()

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    ax.plot(x, recall, color="#2F6F4E", linewidth=1.6, label="event recall (%)")
    ax.set_xlabel("Alert threshold (score units)", fontsize=9)
    ax.set_ylabel("Event recall (%)", fontsize=9, color="#2F6F4E")
    ax.tick_params(labelsize=8)
    ax.grid(True, color="#E5E7EB", linewidth=0.6)
    ax.set_ylim(-3, 103)
    ax.set_xscale("log")

    ax2 = ax.twinx()
    ax2.plot(x, fa, color="#B45309", linewidth=1.2, linestyle="--", label="false alarms / day")
    ax2.axhline(budget, color="#6B7280", linewidth=0.9, linestyle=":")
    ax2.text(x.min(), budget * 1.15, f"budget = {budget:g} FA/day", fontsize=7.5, color="#6B7280")
    ax2.set_ylabel("False alarms / day", fontsize=9, color="#B45309")
    ax2.set_ylim(0, max(3.0, float(np.nanpercentile(fa, 99)) * 1.2))
    ax2.tick_params(labelsize=8)

    ax.axvline(selected["threshold"], color="#1F2328", linewidth=0.9, linestyle="-.", alpha=0.6)
    ax.annotate(
        f"selected T={selected['threshold']:.2f}\nrecall {selected['recall']*100:.1f}%\n{selected['fa_per_day']:.2f} FA/day",
        xy=(selected["threshold"], min(100.0, (selected["recall"] or 0) * 100.0)),
        xytext=(8, -36),
        textcoords="offset points",
        fontsize=8,
        color="#1F2328",
    )
    for spine in ("top",):
        ax.spines[spine].set_visible(False)
        ax2.spines[spine].set_visible(False)
    ax.set_title("Threshold tuning on tune slice (provisional parametric spikes)", fontsize=10, loc="left")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=7.5, frameon=False, loc="center right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    home = int(cfg["data"]["primary_home"])
    det_cfg = cfg["detector"]
    persistence = int(det_cfg["persistence_readings"])
    window_minutes = int(det_cfg["detection_window_minutes"])
    budget = float(cfg["evaluation"]["target_false_alarms_per_day"])
    recovery_ratio = float(det_cfg.get("recovery_ratio", 0.5))

    # 1. profile artifact (fit slice only)
    artifact_path = resolve_path(cfg["profile"]["artifact_path"])
    if artifact_path.exists():
        profile = SeasonalProfile.load(artifact_path)
    else:
        print("profile artifact missing; fitting it now")
        profile = fit_profile_from_config(cfg, home=home, save=True)

    # 2. tune slice
    start, end = slice_bounds(cfg)
    df = load_1min(home)
    actual = df["aggregate_kw"].loc[start : end - pd.Timedelta(minutes=1)].astype("float64")
    pred = profile.predict(actual.index)
    observed_scores = compute_scores(actual, pred["expected_kw"], pred["spread_kw"])
    tune_days = (end - start).total_seconds() / 86400.0

    # 3. provisional injections + scores on injected series
    rng = np.random.default_rng(int(cfg["tuning"]["seed"]))
    injected_actual, events = make_provisional_injections(actual, cfg, rng)
    injected_scores = compute_scores(injected_actual, pred["expected_kw"], pred["spread_kw"])

    # 4. threshold grid search (best recall subject to FA/day <= budget)
    tune_res = tune_threshold(
        injected_scores,
        events,
        slice_days=tune_days,
        target_false_alarms_per_day=budget,
        persistence=persistence,
        window_minutes=window_minutes,
    )
    selected = tune_res["selected"]
    alert_threshold = float(selected["threshold"])
    recovery_threshold = round(alert_threshold * recovery_ratio, 4)

    # observed (clean) slice behaviour at the selected threshold
    clean_triggers = trigger_times(observed_scores, alert_threshold, persistence=persistence)
    clean_fa_per_day = len(clean_triggers) / tune_days

    tuned_at = utc_now_iso()
    summary = {
        "tuned_at": tuned_at,
        "provisional": True,
        "provisional_note": (
            "Threshold chosen against provisional parametric spikes (M5). "
            "M10-M11 replace them with real appliance-profile replays and re-tune; M13 freezes."
        ),
        "home": home,
        "profile_version": profile.model_version or PROFILE_MODEL_VERSION,
        "tune_start": str(start),
        "tune_end": str(end),
        "tune_days": round(tune_days, 3),
        "valid_observations": int(observed_scores.notna().sum()),
        "persistence_readings": persistence,
        "detection_window_minutes": window_minutes,
        "target_false_alarms_per_day": budget,
        "budget_met": bool(tune_res["budget_met"]),
        "selected": {
            "threshold": alert_threshold,
            "recovery_threshold": recovery_threshold,
            "recovery_ratio": recovery_ratio,
            "recall": selected["recall"],
            "detected": selected["detected"],
            "n_events": selected["n_events"],
            "false_alarms": selected["false_alarms"],
            "fa_per_day": selected["fa_per_day"],
            "median_delay_min": selected["median_delay_min"],
        },
        "clean_tune_slice": {
            "triggers": int(len(clean_triggers)),
            "triggers_per_day": round(clean_fa_per_day, 4),
            "first_triggers": [str(t) for t in clean_triggers[:10]],
        },
        "injected_events": {
            "count": int(len(events)),
            "magnitudes_kw": sorted(float(v) for v in events["added_kw"].unique()),
            "durations_min": sorted(int(v) for v in events["duration_min"].unique()),
            "first_onset": str(events["onset_ts"].iloc[0]) if len(events) else None,
            "last_onset": str(events["onset_ts"].iloc[-1]) if len(events) else None,
        },
        "score_distribution": {
            "positive_median": round(float(np.nanmedian(observed_scores[observed_scores > 0])), 4),
            "p99": round(float(np.nanpercentile(observed_scores.dropna(), 99)), 4),
            "p99_9": round(float(np.nanpercentile(observed_scores.dropna(), 99.9)), 4),
            "max": round(float(observed_scores.max()), 4),
        },
    }

    # 5a. reports
    report_path = resolve_path(cfg["tuning"]["report_json"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    curve = [
        {
            "threshold": r["threshold"],
            "recall": None if r["recall"] is None else round(r["recall"], 4),
            "detected": r["detected"],
            "false_alarms": r["false_alarms"],
            "fa_per_day": round(r["fa_per_day"], 4),
            "median_delay_min": r["median_delay_min"],
        }
        for r in tune_res["candidates"]
    ]
    report_payload = {
        **summary,
        "n_candidate_thresholds": len(curve),
        "candidates": curve,
    }
    report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    _plot_curve(tune_res["candidates"], selected, budget, resolve_path(cfg["tuning"]["report_plot"]))

    # 5b. DB meta + observed tune-slice scores
    db_path = resolve_path(cfg["data"]["db_path"])
    init_db(db_path)
    conn = connect(db_path)
    try:
        with conn:
            set_meta(conn, "detector.alert_threshold", alert_threshold)
            set_meta(conn, "detector.recovery_threshold", recovery_threshold)
            set_meta(conn, "detector.tuned_at", tuned_at)
            set_meta(conn, "detector.provisional", True)
            set_meta(conn, "detector.tuning", summary)
            set_meta(conn, "evaluation.target_false_alarms_per_day", budget)
        score_frame = pd.DataFrame(
            {
                "actual_kw": actual.to_numpy(dtype="float64"),
                "expected_kw": pred["expected_kw"].to_numpy(dtype="float64"),
                "spread_kw": pred["spread_kw"].to_numpy(dtype="float64"),
                "score": observed_scores.to_numpy(dtype="float64"),
            },
            index=actual.index,
        )
        written = upsert_scores(conn, score_frame, model_version=summary["profile_version"])
        stored = get_meta(conn, "detector.alert_threshold")
    finally:
        conn.close()

    print(
        json.dumps(
            {
                "selected": summary["selected"],
                "budget_met": summary["budget_met"],
                "injected_events": summary["injected_events"]["count"],
                "clean_tune_slice": summary["clean_tune_slice"],
                "scores_written_to_db": written,
                "threshold_in_meta": stored,
                "report": str(report_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
