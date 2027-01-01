# Tune-slice evaluation results (M11)

Generated 2027-01-01T08:33:25Z · tuned on **tune** slice only · holdout used: **False**

Tune slice: 2014-12-01 00:00:00 → 2015-01-31 23:59:00 (62.0 days, 87695 valid minutes, 60 injected real-appliance surges from `reports/injections/tune_manifest.json`).

Budget: ≤ 1 false alarm/day · persistence 2 readings · detection window 5 min from onset.

| Detector | Role | Threshold | Recovery | Recall | Detected | False alarms (/day) | Median delay (min) |
|---|---|---:|---:|---:|---:|---:|---:|
| `seasonal_profile` | main detector until M12 adds the GBM expected-usage model | 310.45 | 155.22 | 0.0% | 0/60 | 0 (0.000/day) | — |
| `baseline_rolling_zscore` | baseline: calendar-blind rolling z-score (60-min trailing window) | 15.50 | 7.75 | 13.3% | 8/60 | 56 (0.903/day) | 1.00 |
| `baseline_seasonal_profile` | baseline: seasonal-profile threshold without ML (identical to main before M12) | 310.45 | 155.22 | 0.0% | 0/60 | 0 (0.000/day) | — |

Notes:
- Main detector is the seasonal-profile residual score until M12 adds the gradient-boosted expected-usage model; `baseline_seasonal_profile` is therefore numerically identical at this stage.
- Both baselines are tuned with the same grid-search rule and the same ≤1 FA/day budget as the main detector.
- Holdout (2015-02-01 onward) is untouched; final frozen-threshold evaluation is M13.
- Seasonal-profile score at the ≤1 FA/day budget catches 0/60 injected surges (T=310.45). Its cheapest point with any detection is T=60.15: 3/60 detected at 1.35 FA/day (above budget) — the profile-only score is too noisy for this budget; M12 tests the GBM expected-usage model.
