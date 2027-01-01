# v1 supplementary uncertainty statistics (M19)

Computed from `reports/final_results.json` (frozen v1 final results) — **holdout not re-scored, model/thresholds not retuned**. Bootstrap: 10000 resamples, 95 % percentile intervals, seed 2027.

Frozen model `hist-gbm-v1` (artifact `b377c12a569691d7…`), thresholds 13.0 / 6.5, tag `v1.0-frozen`.

| Evaluation set | Days | Events | Detected | Recall (95 % CI) | False alarms/day (95 % CI) | Median delay, min (95 % CI) |
|---|---:|---:|---:|---|---|---|
| House 1 holdout (primary) | 159.5 | 17/60 | 17 | 28.3% [18.3, 40.0] | 0.940 [0.796, 1.097] | 1.0 [1.0, 1.0] |
| House 2 (unseen) | 116.3 | 9/60 | 9 | 15.0% [6.7, 25.0] | 0.791 [0.636, 0.954] | 1.0 [1.0, 1.0] |
| House 5 (unseen) | 155.7 | 16/60 | 16 | 26.7% [15.0, 38.3] | 0.931 [0.783, 1.085] | 1.0 [1.0, 1.0] |

Notes:
- **With 60 injected events per evaluation set, roughly ±1–2 events is within sampling noise: differences of one or two detections between detectors, sets or reruns should not be over-interpreted.**
- Recall CI = binomial bootstrap over the 60 injected events per set.
- FA/day CI = Poisson bootstrap from the saved false-alarm count / calendar days (per-day counts were not stored in the frozen v1 outputs; the holdout was not re-scored).
- Median-delay CI = nonparametric bootstrap over detected events' delays; the v1 delays are all 1 minute (persistence = 2 readings), so the interval legitimately collapses to [1.0, 1.0].
- Generated from saved frozen results only; see `reports/final_results.md` for the headline table and `reports/v1_frozen_hashes.json` for the v1 immutability manifest.
