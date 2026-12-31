# REFIT 1-minute dataset (tracked)

Derived from **REFIT: Electrical Load Measurements (Cleaned)**, University of Strathclyde.
DOI [10.5281/zenodo.5063428](https://doi.org/10.5281/zenodo.5063428) · paper
doi:10.1038/sdata.2016.122 · licence **CC BY 4.0**.

Citation: Murray, D., Stankovic, L., Stankovic, V. et al. "An electrical load measurements
dataset of United Kingdom households from a two-year longitudinal study." *Sci. Data* 4,
160122 (2017).

These Parquet files are committed on purpose (decision D33 in `docs/decisions.md`) so the
repository remote contains everything needed to train and evaluate without re-downloading
the ~1.2 GB raw CSVs. Raw 8-second CSVs are fetched with `python scripts/fetch_refit.py`
into `data/raw/refit/` (gitignored) and resampled with `python scripts/build_refit_1min.py`.

## Files

| File | Role | 1-min rows | Coverage |
|---|---|---|---|
| `house1_1min.parquet` | primary building | 920,091 | 87.46 % |
| `house2_1min.parquet` | unseen holdout home | 889,078 | 75.44 % |
| `house5_1min.parquet` | unseen holdout home | 933,593 | 90.84 % |
| `house{1,2,5}_dq.json` | per-home quality stats | — | — |
| `MANIFEST.json` | raw MD5s, parquet SHA-256s, stats | — | — |

## Columns (index = naive UTC minute, strict 1-min grid)

- `aggregate_kw` — household aggregate, 1-minute mean power in kW (float32)
- `appliance1_kw` … `appliance9_kw` — IAM channels, 1-minute mean power in kW
- `interpolated` — 1 if the row was filled across a short (≤ 5 min) gap, else 0

`NaN` = inside a long gap (> 5 min); skip such minutes when scoring.
Channel-to-appliance mapping and full provenance: `docs/data-card.md`.

## Rebuild

```
python scripts/fetch_refit.py        # download + verify raw CSVs (needs network)
python scripts/build_refit_1min.py   # rebuild parquet + dq + MANIFEST.json
```
