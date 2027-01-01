"""Anomaly injection engine: replay real REFIT appliance episodes as labelled surges (M10).

Pipeline
--------
1. ``extract_episodes``   real activation episodes from a 1-min appliance channel
   (contiguous active runs >= floor, short pauses <= merge gap merged, duration/mean
   filters, all-NaN windows skipped), labelled with magnitude and duration tiers.
2. ``build_episode_pool`` pools episodes from the configured high-power appliance
   channels of Houses 1, 2 and 5 (see docs/data-card.md).
3. ``select_injections``  places ``events_per_slice`` episodes on the primary home's
   aggregate in the **tune** or **holdout** slice only:
     * onset hour in ``unusual_hours`` (23:00-04:59 by default);
     * baseline aggregate below ``max_baseline_kw`` for the whole episode window and no
       missing values in it;
     * at least ``min_spacing_minutes`` between neighbouring event windows;
     * stratified across all 9 (magnitude tier x duration tier) cells, deterministic seed.
4. ``apply_injections``   adds the episode profiles (kW) to the aggregate (kW) — units
   preserved, no scaling. **Raises InjectionError if any onset lies before fit_end**
   (the fit slice is never touched).
5. ``write_injection_artifacts`` saves manifests (JSON + CSV), a summary and a sanity plot.

The manifest carries the full per-minute ``profile_kw`` of every event, so the evaluation
harness (M11) can reconstruct the injected series with ``events_from_manifest`` +
``apply_injections`` without re-running extraction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from energy_anomaly.config import load_config, resolve_path
from energy_anomaly.data import load_1min
from energy_anomaly.store import ts_to_str

ALLOWED_SLICES = ("tune", "holdout")

# From CLEAN_READ_ME_081116.txt / docs/data-card.md (only the channels configured for injection).
APPLIANCE_LABELS: dict[int, dict[int, str]] = {
    1: {4: "Washer Dryer", 5: "Washing Machine", 6: "Dishwasher", 9: "Electric Heater"},
    2: {2: "Washing Machine", 3: "Dishwasher", 8: "Kettle"},
    5: {2: "Tumble Dryer", 3: "Washing Machine", 4: "Dishwasher", 8: "Kettle"},
}


class InjectionError(ValueError):
    """Raised for invalid injection requests (e.g. trying to touch the fit slice)."""


def _naive(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


# --------------------------------------------------------------------- episodes


@dataclass(frozen=True)
class Episode:
    home: int
    appliance: int
    label: str
    values: tuple[float, ...]  # kW per minute
    mean_kw: float
    peak_kw: float
    duration_min: int
    source_onset_ts: str
    magnitude_tier: str
    duration_tier: str


@dataclass(frozen=True)
class InjectionEvent:
    event_id: int
    slice: str
    onset_ts: pd.Timestamp
    end_ts: pd.Timestamp
    duration_min: int
    source_home: int
    source_appliance: int
    appliance_label: str
    source_episode_onset_ts: str
    added_mean_kw: float
    added_peak_kw: float
    magnitude_tier: str
    duration_tier: str
    profile_kw: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": int(self.event_id),
            "slice": self.slice,
            "onset_ts": ts_to_str(self.onset_ts),
            "end_ts": ts_to_str(self.end_ts),
            "duration_min": int(self.duration_min),
            "source_home": int(self.source_home),
            "source_appliance": int(self.source_appliance),
            "appliance_label": self.appliance_label,
            "source_episode_onset_ts": self.source_episode_onset_ts,
            "added_mean_kw": round(float(self.added_mean_kw), 4),
            "added_peak_kw": round(float(self.added_peak_kw), 4),
            "magnitude_tier": self.magnitude_tier,
            "duration_tier": self.duration_tier,
            "profile_kw": [round(float(v), 4) for v in self.profile_kw],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InjectionEvent":
        onset = _naive(data["onset_ts"])
        end = _naive(data["end_ts"])
        profile = tuple(float(v) for v in data["profile_kw"])
        if len(profile) != int(data["duration_min"]):
            raise InjectionError(f"event {data.get('event_id')}: profile length != duration_min")
        return cls(
            event_id=int(data["event_id"]),
            slice=str(data["slice"]),
            onset_ts=onset,
            end_ts=end,
            duration_min=int(data["duration_min"]),
            source_home=int(data["source_home"]),
            source_appliance=int(data["source_appliance"]),
            appliance_label=str(data["appliance_label"]),
            source_episode_onset_ts=str(data["source_episode_onset_ts"]),
            added_mean_kw=float(data["added_mean_kw"]),
            added_peak_kw=float(data["added_peak_kw"]),
            magnitude_tier=str(data["magnitude_tier"]),
            duration_tier=str(data["duration_tier"]),
            profile_kw=profile,
        )


def _tier_for(value: float, tiers: Mapping[str, Sequence[float]], inclusive_hi: bool = False) -> str | None:
    """Tier lookup. Magnitude tiers are [lo, hi); duration tiers are [lo, hi] inclusive."""
    for name, bounds in tiers.items():
        lo, hi = float(bounds[0]), float(bounds[1])
        if lo <= value < hi or (inclusive_hi and value == hi):
            return str(name)
    return None


def extract_episodes(
    series: pd.Series,
    home: int,
    appliance: int,
    cfg: Mapping[str, Any] | None = None,
    label: str | None = None,
) -> list[Episode]:
    """Extract real activation episodes from one 1-min appliance channel (kW)."""
    cfg = cfg or load_config()
    icfg = cfg["injection"]
    floor = float(icfg["episode_floor_kw"])
    merge_gap = int(icfg["episode_merge_gap_minutes"])
    dmin = int(icfg["episode_min_minutes"])
    dmax = int(icfg["episode_max_minutes"])
    min_mean = float(icfg["episode_min_mean_kw"])
    mag_tiers = icfg["magnitude_tiers_kw"]
    dur_tiers = icfg["duration_tiers_min"]

    vals = series.to_numpy(dtype="float64")
    idx = pd.DatetimeIndex(series.index)
    active = np.isfinite(vals) & (vals >= floor)
    edges = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1

    merged: list[list[int]] = []
    for a, b in zip(starts.tolist(), ends.tolist()):
        if merged and (a - merged[-1][1] - 1) <= merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    ep_label = label or APPLIANCE_LABELS.get(int(home), {}).get(int(appliance), f"Appliance{appliance}")
    out: list[Episode] = []
    for a, b in merged:
        duration = b - a + 1
        if duration < dmin or duration > dmax:
            continue
        seg = vals[a : b + 1]
        if not np.isfinite(seg).all():  # never extract an episode spanning a data gap
            continue
        mean_kw = float(seg.mean())
        peak_kw = float(seg.max())
        if mean_kw < min_mean:
            continue
        mag = _tier_for(mean_kw, mag_tiers)
        dur = _tier_for(float(duration), dur_tiers, inclusive_hi=True)
        if mag is None or dur is None:
            continue
        out.append(
            Episode(
                home=int(home),
                appliance=int(appliance),
                label=ep_label,
                values=tuple(round(float(v), 4) for v in seg),
                mean_kw=round(mean_kw, 4),
                peak_kw=round(peak_kw, 4),
                duration_min=duration,
                source_onset_ts=ts_to_str(idx[a]),
                magnitude_tier=mag,
                duration_tier=dur,
            )
        )
    return out


def build_episode_pool(cfg: Mapping[str, Any] | None = None) -> list[Episode]:
    """Extract episodes from every configured high-power appliance channel."""
    cfg = cfg or load_config()
    icfg = cfg["injection"]
    channels = {int(h): [int(a) for a in apps] for h, apps in icfg["source_channels"].items()}
    pool: list[Episode] = []
    frames: dict[int, pd.DataFrame] = {}
    for home, appliances in channels.items():
        if home not in frames:
            frames[home] = load_1min(home)
        df = frames[home]
        for appliance in appliances:
            col = f"appliance{appliance}_kw"
            if col not in df.columns:
                raise InjectionError(f"missing column {col} for house {home}")
            pool.extend(extract_episodes(df[col], home, appliance, cfg))
    if not pool:
        raise InjectionError("no appliance episodes extracted; check injection config/data")
    return pool


def group_pool_by_cell(pool: Sequence[Episode], cfg: Mapping[str, Any] | None = None) -> dict[tuple[str, str], list[int]]:
    """Indices of episodes per (magnitude_tier, duration_tier) cell."""
    cfg = cfg or load_config()
    icfg = cfg["injection"]
    cells: dict[tuple[str, str], list[int]] = {}
    for mag in icfg["magnitude_tiers_kw"]:
        for dur in icfg["duration_tiers_min"]:
            cells[(str(mag), str(dur))] = []
    for i, ep in enumerate(pool):
        cells.setdefault((ep.magnitude_tier, ep.duration_tier), []).append(i)
    return cells


# ------------------------------------------------------------------- slices


def _slice_bounds(cfg: Mapping[str, Any], slice_name: str, last_ts: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    fit_end = _naive(cfg["split"]["fit_end"])
    tune_end = _naive(cfg["split"]["tune_end"])
    if slice_name == "tune":
        return fit_end, tune_end
    if slice_name == "holdout":
        return tune_end, _naive(last_ts) + pd.Timedelta(minutes=1)
    raise InjectionError(
        f"injections are forbidden on slice {slice_name!r}; only {ALLOWED_SLICES} may be injected"
    )


def assert_injectable_slice(slice_name: str, cfg: Mapping[str, Any] | None = None) -> None:
    """Hard guard: the fit slice (and unknown slices) can never receive injections."""
    if slice_name not in ALLOWED_SLICES:
        raise InjectionError(
            f"injections are forbidden on slice {slice_name!r}; only {ALLOWED_SLICES} may be injected"
        )


# --------------------------------------------------------------- selection


def select_injections(
    slice_name: str,
    aggregate: pd.Series,
    pool: Sequence[Episode],
    cfg: Mapping[str, Any] | None = None,
    rng: np.random.Generator | None = None,
    events_per_slice: int | None = None,
) -> list[InjectionEvent]:
    """Deterministically place tier-stratified real episodes onto the slice aggregate."""
    cfg = cfg or load_config()
    assert_injectable_slice(slice_name, cfg)
    icfg = cfg["injection"]
    rng = rng if rng is not None else np.random.default_rng(int(icfg.get("seed", 42)))

    start, end = _slice_bounds(cfg, slice_name, aggregate.index.max())
    idx = pd.date_range(start, end - pd.Timedelta(minutes=1), freq="1min")
    vals = aggregate.reindex(idx).to_numpy(dtype="float64")
    n = len(idx)
    valid = np.isfinite(vals)

    target = int(events_per_slice if events_per_slice is not None else cfg["evaluation"].get("injection_min_events_per_slice", 50))
    if events_per_slice is None:
        target = int(icfg.get("events_per_slice", target))

    mag_order = [str(k) for k in icfg["magnitude_tiers_kw"].keys()]
    dur_order = [str(k) for k in icfg["duration_tiers_min"].keys()]
    cells = [(m, d) for m in mag_order for d in dur_order]

    base, rem = divmod(target, len(cells))
    schedule = [c for c in cells for _ in range(base)]
    extra = list(cells)
    rng.shuffle(extra)  # type: ignore[arg-type]
    schedule += extra[:rem]
    rng.shuffle(schedule)  # type: ignore[arg-type]

    by_cell = group_pool_by_cell(pool, cfg)
    orders: dict[tuple[str, str], list[int]] = {}
    for cell, indices in by_cell.items():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        orders[cell] = shuffled

    unusual_hours = sorted({int(h) for h in icfg["unusual_hours"]})
    hour_ok = np.isin(idx.hour.to_numpy(), unusual_hours)
    spacing_min = int(round(float(icfg["min_spacing_minutes"])))
    max_baseline = float(icfg["max_baseline_kw"])

    usable_cache: dict[int, np.ndarray] = {}

    def usable_for(duration: int) -> np.ndarray:
        """Positions where the FORWARD window [p, p + duration - 1] is valid and quiet."""
        if duration not in usable_cache:
            shift = -(duration - 1)
            valid_roll = (
                pd.Series(valid.astype("float64")).rolling(duration, min_periods=duration).sum().shift(shift).to_numpy()
                == duration
            )
            max_roll = (
                pd.Series(np.where(valid, vals, np.inf)).rolling(duration, min_periods=duration).max().shift(shift).to_numpy()
            )
            ok = valid_roll & (max_roll < max_baseline) & hour_ok
            if duration <= n:
                ok[n - duration + 1 :] = False
            usable_cache[duration] = np.flatnonzero(ok)
        return usable_cache[duration]

    chosen: list[tuple[int, int]] = []
    events: list[InjectionEvent] = []

    for cell in schedule:
        ids = orders.get(cell, [])
        placed = False
        while ids and not placed:
            ep = pool[ids[-1]]
            duration = int(ep.duration_min)
            starts = usable_for(duration)
            if starts.size == 0:
                ids.pop()
                continue
            candidates = starts.copy()
            rng.shuffle(candidates)
            for p_raw in candidates:
                p = int(p_raw)
                conflict = False
                for q, dq in chosen:
                    if not (p >= q + dq + spacing_min or p + duration + spacing_min <= q):
                        conflict = True
                        break
                if conflict:
                    continue
                ids.pop()
                chosen.append((p, duration))
                events.append(
                    InjectionEvent(
                        event_id=0,  # renumbered chronologically below
                        slice=slice_name,
                        onset_ts=idx[p],
                        end_ts=idx[p + duration - 1],
                        duration_min=duration,
                        source_home=ep.home,
                        source_appliance=ep.appliance,
                        appliance_label=ep.label,
                        source_episode_onset_ts=ep.source_onset_ts,
                        added_mean_kw=ep.mean_kw,
                        added_peak_kw=ep.peak_kw,
                        magnitude_tier=ep.magnitude_tier,
                        duration_tier=ep.duration_tier,
                        profile_kw=ep.values,
                    )
                )
                placed = True
                break

    events.sort(key=lambda e: e.onset_ts)
    events = [replace(e, event_id=i + 1) for i, e in enumerate(events)]

    minimum = int(cfg["evaluation"].get("injection_min_events_per_slice", 50))
    if len(events) < minimum:
        raise InjectionError(
            f"only {len(events)} injections could be placed in {slice_name!r}; need >= {minimum}"
        )
    present = {(e.magnitude_tier, e.duration_tier) for e in events}
    missing = [c for c in cells if c not in present]
    if missing:
        raise InjectionError(f"tier cells without injections in {slice_name!r}: {missing}")
    return events


# ------------------------------------------------------------------- apply


def apply_injections(
    aggregate: pd.Series,
    events: Sequence[InjectionEvent],
    fit_end: Any,
) -> pd.Series:
    """Add each event's kW profile onto the aggregate series at its onset.

    Raises InjectionError if any onset is before ``fit_end`` (fit slice), the onset is not
    on the index, the profile length mismatches, or the target window has missing readings.
    """
    fit_end_ts = _naive(fit_end)
    out = aggregate.astype("float64").copy()
    index = out.index
    for ev in events:
        onset = _naive(ev.onset_ts)
        if onset < fit_end_ts:
            raise InjectionError(
                f"event {ev.event_id} onset {onset} is before fit_end {fit_end_ts}; "
                "injections are forbidden on the fit slice"
            )
        if onset not in index:
            raise InjectionError(f"event {ev.event_id} onset {onset} is not on the aggregate index")
        pos = int(index.get_loc(onset))
        stop = pos + int(ev.duration_min)
        if stop > len(out):
            raise InjectionError(f"event {ev.event_id} window runs past the end of the series")
        seg = out.iloc[pos:stop].to_numpy(dtype="float64")
        if not np.isfinite(seg).all():
            raise InjectionError(f"event {ev.event_id} targets a window with missing readings")
        profile = np.asarray(ev.profile_kw, dtype="float64")
        if profile.size != int(ev.duration_min):
            raise InjectionError(f"event {ev.event_id} profile length != duration")
        out.iloc[pos:stop] = seg + profile
    return out


def events_from_manifest(manifest: Mapping[str, Any]) -> list[InjectionEvent]:
    """Reconstruct InjectionEvent objects (with profiles) from a saved manifest dict."""
    return [InjectionEvent.from_dict(ev) for ev in manifest.get("events", [])]


# --------------------------------------------------------------- manifests


def _tier_counts(events: Sequence[InjectionEvent], cfg: Mapping[str, Any]) -> dict[str, Any]:
    icfg = cfg["injection"]
    mag = {str(k): 0 for k in icfg["magnitude_tiers_kw"]}
    dur = {str(k): 0 for k in icfg["duration_tiers_min"]}
    cell = {f"{m}|{d}": 0 for m in icfg["magnitude_tiers_kw"] for d in icfg["duration_tiers_min"]}
    for ev in events:
        mag[ev.magnitude_tier] = mag.get(ev.magnitude_tier, 0) + 1
        dur[ev.duration_tier] = dur.get(ev.duration_tier, 0) + 1
        cell[f"{ev.magnitude_tier}|{ev.duration_tier}"] = cell.get(f"{ev.magnitude_tier}|{ev.duration_tier}", 0) + 1
    return {"magnitude": mag, "duration": dur, "cells": cell}


def _source_mix(events: Sequence[InjectionEvent]) -> dict[str, int]:
    mix: dict[str, int] = {}
    for ev in events:
        key = f"house{ev.source_home}:{ev.appliance_label}"
        mix[key] = mix.get(key, 0) + 1
    return dict(sorted(mix.items()))


def build_injection_manifests(
    cfg: Mapping[str, Any] | None = None,
    seed: int | None = None,
    events_per_slice: int | None = None,
    write: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build manifests for the tune and holdout slices; optionally write artifacts."""
    cfg = cfg or load_config()
    icfg = cfg["injection"]
    seed_used = int(seed if seed is not None else icfg.get("seed", 42))
    pool = build_episode_pool(cfg)
    primary = int(cfg["data"]["primary_home"])
    aggregate = load_1min(primary)["aggregate_kw"].astype("float64")
    last_ts = aggregate.index.max()

    rng = np.random.default_rng(seed_used)
    manifests: dict[str, dict[str, Any]] = {}
    for slice_name in ALLOWED_SLICES:
        events = select_injections(
            slice_name, aggregate, pool, cfg, rng=rng, events_per_slice=events_per_slice
        )
        start, end = _slice_bounds(cfg, slice_name, last_ts)
        manifests[slice_name] = {
            "slice": slice_name,
            "seed": seed_used,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_home": primary,
            "slice_start": ts_to_str(start),
            "slice_end": ts_to_str(end - pd.Timedelta(minutes=1)),  # inclusive last minute
            "n_events": len(events),
            "definition": {
                "unusual_hours": [int(h) for h in icfg["unusual_hours"]],
                "max_baseline_kw": float(icfg["max_baseline_kw"]),
                "min_spacing_minutes": float(icfg["min_spacing_minutes"]),
                "magnitude_tiers_kw": icfg["magnitude_tiers_kw"],
                "duration_tiers_min": icfg["duration_tiers_min"],
                "units": "kW; added profile is the real REFIT appliance channel at 1-min means, added without scaling",
            },
            "tier_counts": _tier_counts(events, cfg),
            "source_mix": _source_mix(events),
            "events": [ev.to_dict() for ev in events],
        }
    if write:
        write_injection_artifacts(manifests, cfg=cfg, pool=pool)
    return manifests


def _resolve_manifest_paths(cfg: Mapping[str, Any]) -> tuple[Path, Path]:
    out_dir = resolve_path(cfg["injection"]["manifest_dir"])
    plot = resolve_path(cfg["injection"].get("sanity_plot", "reports/injection_sanity.png"))
    return out_dir, plot


def _plot_examples(aggregate: pd.Series, manifest: Mapping[str, Any], cfg: Mapping[str, Any], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = events_from_manifest(manifest)
    if not events:
        raise InjectionError("cannot plot an empty manifest")
    fit_end = _naive(cfg["split"]["fit_end"])
    mag_order = [str(k) for k in cfg["injection"]["magnitude_tiers_kw"].keys()]
    examples: list[InjectionEvent] = []
    for tier in mag_order:
        match = next((e for e in events if e.magnitude_tier == tier), None)
        if match is not None:
            examples.append(match)
    if not examples:
        examples = [events[0]]

    fig, axes = plt.subplots(len(examples), 1, figsize=(9.5, 2.6 * len(examples)), dpi=130, sharex=False)
    if len(examples) == 1:
        axes = [axes]
    for ax, ev in zip(axes, examples):
        onset = _naive(ev.onset_ts)
        end = _naive(ev.end_ts)
        win_start = onset - pd.Timedelta(minutes=20)
        win_end = end + pd.Timedelta(minutes=20)
        before = aggregate.loc[win_start:win_end]
        injected = apply_injections(aggregate, [ev], fit_end=fit_end).loc[win_start:win_end]
        ax.plot(before.index, before.to_numpy(), color="#6B7280", linewidth=1.0, linestyle="--", label="aggregate before")
        ax.plot(injected.index, injected.to_numpy(), color="#1F2328", linewidth=1.5, label="after injection")
        ax.axvspan(onset, end, color="#2F6F4E", alpha=0.12, linewidth=0)
        ax.scatter([onset], [injected.loc[onset] if onset in injected.index else np.nan], color="#B42318", s=22, zorder=5)
        mult = ev.added_mean_kw / max(float(before.mean()), 1e-6)
        ax.set_title(
            f"{manifest['slice']} · event #{ev.event_id} · {ev.appliance_label} (house {ev.source_home}) · "
            f"{ev.magnitude_tier} / {ev.duration_tier} · +{ev.added_mean_kw:.2f} kW mean, {ev.duration_min} min",
            fontsize=9, loc="left", color="#1F2328",
        )
        ax.set_ylabel("Power (kW)", fontsize=8, color="#1F2328")
        ax.tick_params(labelsize=7.5, colors="#374151")
        ax.grid(True, color="#E5E7EB", linewidth=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.set_xlim(win_start, win_end)
    fig.suptitle("Injected surges — real REFIT appliance episodes replayed at night", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def write_injection_artifacts(
    manifests: Mapping[str, Mapping[str, Any]],
    cfg: Mapping[str, Any] | None = None,
    pool: Sequence[Episode] | None = None,
) -> dict[str, Any]:
    """Write manifest JSON + events CSV per slice, summary.json and the sanity plot."""
    cfg = cfg or load_config()
    out_dir, plot_path = _resolve_manifest_paths(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_columns = [
        "event_id", "slice", "onset_ts", "end_ts", "duration_min", "source_home",
        "source_appliance", "appliance_label", "source_episode_onset_ts",
        "added_mean_kw", "added_peak_kw", "magnitude_tier", "duration_tier",
    ]
    written: dict[str, Any] = {"manifest_dir": str(out_dir), "slices": {}}
    for slice_name, manifest in manifests.items():
        manifest_path = out_dir / f"{slice_name}_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        rows = [{k: ev.get(k) for k in csv_columns} for ev in manifest["events"]]
        csv_path = out_dir / f"{slice_name}_events.csv"
        pd.DataFrame(rows, columns=csv_columns).to_csv(csv_path, index=False)
        written["slices"][slice_name] = {
            "manifest": str(manifest_path),
            "events_csv": str(csv_path),
            "n_events": int(manifest["n_events"]),
            "tier_counts": manifest["tier_counts"],
            "source_mix": manifest["source_mix"],
        }

    pool_summary = None
    if pool is not None:
        by_cell = group_pool_by_cell(pool, cfg)
        pool_summary = {
            "total_episodes": len(pool),
            "by_tier_cell": {f"{m}|{d}": len(ids) for (m, d), ids in by_cell.items()},
            "by_source": {
                f"house{h}:{label}": count
                for (h, label), count in sorted(
                    _pool_source_counts(pool).items()
                )
            },
        }

    primary = int(cfg["data"]["primary_home"])
    aggregate = load_1min(primary)["aggregate_kw"].astype("float64")
    tune_manifest = manifests.get("tune") or next(iter(manifests.values()))
    plot_written = _plot_examples(aggregate, tune_manifest, cfg, plot_path)

    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(cfg["injection"].get("seed", 42)),
        "events_per_slice": int(cfg["injection"].get("events_per_slice", 60)),
        "slices": {
            name: {
                "n_events": int(m["n_events"]),
                "slice_start": m["slice_start"],
                "slice_end": m["slice_end"],
                "tier_counts": m["tier_counts"],
                "source_mix": m["source_mix"],
            }
            for name, m in manifests.items()
        },
        "episode_pool": pool_summary,
        "sanity_plot": str(plot_written),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    written["summary"] = str(summary_path)
    written["sanity_plot"] = str(plot_written)
    return written


def _pool_source_counts(pool: Sequence[Episode]) -> dict[tuple[int, str], int]:
    counts: dict[tuple[int, str], int] = {}
    for ep in pool:
        key = (ep.home, ep.label)
        counts[key] = counts.get(key, 0) + 1
    return counts
