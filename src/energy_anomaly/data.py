"""REFIT data loading, cleaning and 1-minute resampling.

Raw REFIT cleaned CSVs (8-second-ish samples, values in Watts) -> strict 1-minute
grid of mean power in kW for the aggregate and all appliance channels.

Gap policy (D24):
    * every minute between first and last timestamp is present in the output grid;
    * missing runs of <= gap_interpolate_max_minutes are linearly interpolated and
      flagged with interpolated=1;
    * longer missing runs stay NaN (never scored, never alert).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from energy_anomaly.config import load_config, resolve_path

HOUSES = (1, 2, 5)  # primary, holdout, holdout
ROLES = {1: "primary", 2: "holdout", 5: "holdout"}
POWER_COLUMNS = ["Aggregate"] + [f"Appliance{i}" for i in range(1, 10)]

# Published Zenodo record 5063428 metadata (DOI 10.5281/zenodo.5063428, CC BY 4.0).
RAW_META: dict[int, dict[str, Any]] = {
    1: {
        "filename": "CLEAN_House1.csv",
        "bytes": 400_840_083,
        "md5": "f5336d80c700f866af0d997ea8d39146",
        "url": "https://zenodo.org/records/5063428/files/CLEAN_House1.csv?download=1",
    },
    2: {
        "filename": "CLEAN_House2.csv",
        "bytes": 325_391_201,
        "md5": "13957fd139bf8f6ba8bceea36e85bb3d",
        "url": "https://zenodo.org/records/5063428/files/CLEAN_House2.csv?download=1",
    },
    5: {
        "filename": "CLEAN_House5.csv",
        "bytes": 435_272_416,
        "md5": "03938c844fdb09d787eb637bcf65f956",
        "url": "https://zenodo.org/records/5063428/files/CLEAN_House5.csv?download=1",
    },
}


def file_digest(path: str | Path, algorithm: str = "sha256", chunk_size: int = 1 << 20) -> str:
    """Hex digest of a file (sha256 by default, md5 for REFIT raw verification)."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_clean(csv_path: str | Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Read a CLEAN_HouseN.csv into a UTC-indexed frame of power columns (Watts).

    The CSV has columns: Time, Unix, Aggregate, Appliance1..Appliance9, Issues.
    ``Unix`` is UTC; ``Time`` is a human-readable UTC string and is dropped.
    """
    path = Path(csv_path)
    cols = usecols or POWER_COLUMNS
    dtype = {c: "float32" for c in cols}
    dtype["Unix"] = "int64"
    df = pd.read_csv(path, usecols=["Unix", *cols], dtype=dtype)
    ts = pd.to_datetime(df["Unix"], unit="s", utc=True).dt.tz_convert(None)
    df = df.drop(columns=["Unix"])
    df.index = pd.DatetimeIndex(ts, name="ts")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


def resample_1min(
    raw: pd.DataFrame,
    gap_interpolate_max_minutes: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resample a raw Watts frame to a strict 1-min grid of mean power in kW.

    Returns (clean_frame, quality_stats). ``clean_frame`` has columns:
    aggregate_kw, appliance1_kw..appliance9_kw (float32) and interpolated (int8).
    """
    if raw.empty:
        raise ValueError("cannot resample an empty frame")

    # 1-min mean of the 8-second samples (Watts), then convert to kW.
    # resample() materialises every minute from floor(start) to floor(end).
    per_min = raw.resample("1min").mean().astype("float32") / 1000.0

    agg_col = "Aggregate" if "Aggregate" in per_min.columns else "aggregate_kw"
    missing_before = per_min[agg_col].isna()

    interpolated = pd.Series(False, index=per_min.index)
    if gap_interpolate_max_minutes > 0:
        # Fill ONLY interior runs of NaN whose total length is <= the limit.
        # (pandas' limit= would fill the first N minutes of an arbitrarily long gap.)
        for col in per_min.columns:
            s = per_min[col]
            miss = s.isna()
            run_id = (~miss).cumsum()
            run_len = miss.groupby(run_id).transform("sum")
            short_col = miss & (run_len <= gap_interpolate_max_minutes)
            filled = s.interpolate(method="linear", limit_area="inside")
            per_min[col] = s.where(~short_col, filled).astype("float32")
            if col == agg_col:
                interpolated = short_col & per_min[col].notna()

    rename = {c: ("aggregate_kw" if c == "Aggregate" else c.lower() + "_kw") for c in per_min.columns}
    per_min = per_min.rename(columns=rename)
    per_min["interpolated"] = interpolated.astype("int8")
    per_min.index.name = "ts"

    agg = per_min["aggregate_kw"]
    valid = agg.notna()
    gaps = ~valid
    # longest run of missing minutes
    if gaps.any():
        gid = (~gaps).cumsum()
        longest_gap = int(gaps.groupby(gid).sum().max())
    else:
        longest_gap = 0

    stats: dict[str, Any] = {
        "rows_1min": int(len(per_min)),
        "start": str(per_min.index.min()),
        "end": str(per_min.index.max()),
        "span_days": round((per_min.index.max() - per_min.index.min()).total_seconds() / 86400.0, 2),
        "valid_minutes": int(valid.sum()),
        "missing_minutes": int(gaps.sum()),
        "coverage_pct": round(float(valid.mean() * 100.0), 2),
        "interpolated_minutes": int(interpolated.sum()),
        "long_gap_minutes_missing": int(gaps.sum()),
        "longest_gap_minutes": longest_gap,
        "aggregate_kw": {
            "min": round(float(agg.min()), 4),
            "median": round(float(agg.median()), 4),
            "p99": round(float(agg.quantile(0.99)), 4),
            "max": round(float(agg.max()), 4),
            "negative_count": int((agg < 0).sum()),
        },
    }
    return per_min, stats


def build_home_1min(
    home: int,
    raw_dir: Path,
    out_dir: Path,
    gap_interpolate_max_minutes: int = 5,
) -> tuple[Path, dict[str, Any]]:
    """Build data/refit_1min/house{N}_1min.parquet from the raw CSV and return stats."""
    csv_path = raw_dir / f"CLEAN_House{home}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"raw file missing: {csv_path} (run scripts/fetch_refit.py)")
    raw = load_raw_clean(csv_path)
    clean, stats = resample_1min(raw, gap_interpolate_max_minutes)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"house{home}_1min.parquet"
    clean.to_parquet(out_path, engine="pyarrow", compression="zstd")
    stats = {"home": home, "source_file": csv_path.name, **stats}
    stats["parquet_bytes"] = out_path.stat().st_size
    (out_dir / f"house{home}_dq.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return out_path, stats


def load_1min(home: int, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the tracked 1-min parquet for a REFIT home (index = naive UTC minutes)."""
    cfg = load_config()
    base = Path(data_dir) if data_dir else resolve_path(cfg["data"]["tracked_1min_dir"])
    path = base / f"house{home}_1min.parquet"
    df = pd.read_parquet(path)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None) if getattr(df.index, "tz", None) else df.index
    return df.sort_index()


def write_manifest(out_dir: str | Path, raw_dir: str | Path | None = None) -> Path:
    """Write data/refit_1min/MANIFEST.json from per-house DQ files + raw files."""
    out = Path(out_dir)
    cfg = load_config()
    raw = Path(raw_dir) if raw_dir else resolve_path(cfg["data"]["raw_dir"])
    entries = []
    for home in HOUSES:
        dq_path = out / f"house{home}_dq.json"
        parquet = out / f"house{home}_1min.parquet"
        if not dq_path.exists() or not parquet.exists():
            continue
        stats = json.loads(dq_path.read_text(encoding="utf-8"))
        raw_path = raw / RAW_META[home]["filename"]
        entries.append(
            {
                "home": home,
                "role": ROLES[home],
                "raw": {
                    **RAW_META[home],
                    "raw_md5_verified_on_disk": file_digest(raw_path, "md5") if raw_path.exists() else None,
                },
                "parquet": {
                    "file": parquet.name,
                    "bytes": parquet.stat().st_size,
                    "sha256": file_digest(parquet, "sha256"),
                },
                "stats": stats,
            }
        )
    manifest = {
        "dataset": "REFIT: Electrical Load Measurements (Cleaned)",
        "doi": "10.5281/zenodo.5063428",
        "citation_doi": "10.1038/sdata.2016.122",
        "license": "CC BY 4.0",
        "units": "kW (1-minute mean power) on a strict 1-minute UTC grid; NaN = long gap",
        "gap_policy": {"interpolate_max_minutes": 5, "flag_column": "interpolated"},
        "homes": entries,
    }
    path = out / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> int:  # pragma: no cover - thin CLI wrapper
    cfg = load_config()
    raw_dir = resolve_path(cfg["data"]["raw_dir"])
    out_dir = resolve_path(cfg["data"]["tracked_1min_dir"])
    max_gap = int(cfg["data"]["gap_interpolate_max_minutes"])
    for home in HOUSES:
        path, stats = build_home_1min(home, raw_dir, out_dir, max_gap)
        print(f"house {home}: {path.name} ({stats['parquet_bytes']/1e6:.1f} MB) coverage {stats['coverage_pct']}%")
    manifest_path = write_manifest(out_dir, raw_dir)
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
