# Data Card — REFIT (1-minute resampled)

Built in M1–M2 (2026-12-31). Facts below are verified from the downloaded files, not assumed.

## Source & licence

- **Dataset:** REFIT: Electrical Load Measurements (Cleaned), University of Strathclyde.
- **DOI:** 10.5281/zenodo.5063428 (Zenodo record 5063428) · **Paper:** doi:10.1038/sdata.2016.122
- **Licence:** CC BY 4.0 (attribution required — see citation below).
- **Area / period:** Loughborough, UK; Oct 2013 – Jul 2015; 8-second-ish samples (measured median
  spacing 7 s; polling 6–8 s), values in **Watts**.
- **Citation:** Murray, D., Stankovic, L., Stankovic, V. et al. "An electrical load measurements
  dataset of United Kingdom households from a two-year longitudinal study." *Sci. Data* 4, 160122 (2017).
- **Raw download:** `python scripts/fetch_refit.py` → `data/raw/refit/CLEAN_House{1,2,5}.csv`
  (gitignored, ~1.16 GB) + `CLEAN_READ_ME_081116.txt` (upstream readme).
  The Zenodo record only hosts Houses 1–5 and 11.

| Home | Raw file | Bytes | MD5 (verified on disk) |
|---|---|---|---|
| 1 (primary) | `CLEAN_House1.csv` | 400,840,083 | `f5336d80c700f866af0d997ea8d39146` |
| 2 (holdout) | `CLEAN_House2.csv` | 325,391,201 | `13957fd139bf8f6ba8bceea36e85bb3d` |
| 5 (holdout) | `CLEAN_House5.csv` | 435,272,416 | `03938c844fdb09d787eb637bcf65f956` |

## Tracked derived dataset (decision D33)

Because raw CSVs exceed GitHub's 100 MB/file limit, the git-tracked dataset is the 1-minute
resampled Parquet built by `python scripts/build_refit_1min.py`:

```
data/refit_1min/house{1,2,5}_1min.parquet   # ~7–10 MB each (zstd)
data/refit_1min/house{1,2,5}_dq.json        # per-home quality stats
data/refit_1min/MANIFEST.json               # raw MD5s, parquet SHA-256s, stats
```

Columns (index = naive UTC minute timestamp, strict 1-min grid, no gaps in the index):

| Column | Meaning |
|---|---|
| `aggregate_kw` | 1-min mean of the household aggregate, kW (float32) |
| `appliance1_kw` … `appliance9_kw` | 1-min mean of each IAM channel, kW (float32) |
| `interpolated` | 1 if `aggregate_kw` was linearly interpolated across a short gap, else 0 |

`NaN` in a row means that minute lies in a long gap (> 5 min) and must never be scored.
Source column `Issues` (IAM sum > aggregate) is dropped and noted here (0.84 % of rows in
House 1, 0.50 % in House 2; rare, left as-is).

## Homes, roles & coverage (after 1-min resampling)

| Home | Role | Period (UTC) | Span days | 1-min rows | Valid minutes | Coverage | Interpolated min | Longest gap |
|---|---|---|---|---|---|---|---|---|
| 1 | primary | 2013-10-09 13:06 → 2015-07-10 11:56 | 638.95 | 920,091 | 804,702 | 87.46 % | 929 | 59,906 min (~41.6 d) |
| 2 | holdout | 2013-09-17 22:08 → 2015-05-28 08:05 | 617.41 | 889,078 | 670,732 | 75.44 % | 568 | 89,314 min (~62.0 d) |
| 5 | holdout | 2013-09-26 09:56 → 2015-07-06 17:48 | 648.33 | 933,593 | 848,102 | 90.84 % | 1,729 | 12,453 min (~8.6 d) |

Aggregate power (kW, valid minutes only):

| Home | min | median | p99 | max | negative values |
|---|---|---|---|---|---|
| 1 | 0.087 | 0.246 | 3.351 | 23.970 | 0 |
| 2 | 0.048 | 0.168 | 4.149 | 15.342 | 0 |
| 5 | 0.102 | 0.469 | 3.966 | 13.891 | 0 |

Why these homes: House 1 is the cleanest high-coverage dwelling with an electric heater and
laundry appliances; Houses 2 and 5 are similar-size UK homes with high-power appliances
(kettle, washing machine, dishwasher, tumble dryer). Houses 3 and 11 were avoided because
their aggregate is affected by solar generation.

## Appliance channel map (from `CLEAN_READ_ME_081116.txt`)

| Channel | House 1 | House 2 | House 5 |
|---|---|---|---|
| Appliance1 | Fridge | Fridge-Freezer | Fridge-Freezer |
| Appliance2 | Freezer (1) | Washing Machine | Tumble Dryer |
| Appliance3 | Freezer (2) | Dishwasher | Washing Machine |
| Appliance4 | Washer Dryer | Television Site | Dishwasher |
| Appliance5 | Washing Machine | Microwave | Desktop Computer (changed 17 Mar 2015) |
| Appliance6 | Dishwasher | Toaster | Television Site |
| Appliance7 | Computer | Hi-Fi | Microwave |
| Appliance8 | Television Site | Kettle | Kettle |
| Appliance9 | Electric Heater | Overhead Fan | Toaster |

Useful high-power sources for M10 injection (raw peaks observed): House 1 Appliance4
washer-dryer (~3.6 kW), Appliance5 washing machine (~3.1 kW), Appliance6 dishwasher
(~2.5 kW); House 2 Appliance8 kettle (~3.7 kW); House 5 Appliance2 tumble dryer / Appliance3
washing machine (~3.5–3.6 kW), Appliance8 kettle. Avoid House 5 Appliance5 (device changed
mid-study) and prefer episodes from channels with stable labels.

## Processing decisions (M2)

- **Time:** derived from the CSV `Unix` column (UTC) → naive UTC `DatetimeIndex`; the
  human-readable `Time` column is dropped. REFIT's cleaning has already corrected DST.
- **Duplicates:** none found in any of the three raw files (0 duplicate Unix timestamps);
  loader keeps first on duplicate as a safety rule.
- **Resampling:** `Watts.resample("1min").mean() / 1000` → kW per minute on a strict grid
  from the first to the last minute.
- **Gaps:** NaN runs of **≤ 5 interior minutes** are linearly interpolated and flagged
  (`interpolated = 1`, applies to all power columns); longer runs stay NaN. Leading/trailing
  misses are never interpolated. The fixed bug from the first build attempt: pandas
  `interpolate(limit=5)` would have filled the first 5 minutes of arbitrarily long gaps;
  the implementation now checks the whole run length first (tested).
- **Determinism:** resampling is pure and reproducible; rebuilding produces identical values.

## Chronological split — primary home (House 1)

All boundaries are UTC, end-exclusive. Chosen after inspecting monthly coverage.

| Slice | Window | Valid days | Coverage | Purpose |
|---|---|---|---|---|
| fit | 2013-10-09 → 2014-12-01 | 368.7 | 88.1 % | fit seasonal profile + GBM; no injections |
| tune | 2014-12-01 → 2015-02-01 | 61.9 | 98.3 % | threshold selection, injections allowed |
| holdout | 2015-02-01 → 2015-07-10 | 131.6 | 82.5 % | final evaluation, touched once in M13 |

Note: February 2014 is entirely missing in House 1 (the 59,906-minute gap). That is fine
because long gaps are skipped, but it is stated here because it affects any raw "span".

## Known limitations

- Data are from 2013–2015 UK homes, not the actual campus building; the "building" label is
  a stand-in (see risks in `docs/spec.md`).
- 8-second readings are averaged into 1-minute means: sub-minute surges are smoothed.
- House 2 holdout has only 75 % coverage; per-home results must state valid-day counts.
- The `Issues` flag is not used; a small share of minutes have IAM sums above aggregate.
- Appliance channels are from individual plug monitors with their own timing/sync quirks
  (polled every 6–8 s).
