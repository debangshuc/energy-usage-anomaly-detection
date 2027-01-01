# Tune-slice evaluation results (M11/M12)

Generated 2027-01-01T09:35:48Z · tuned on **tune** slice only · holdout used: **False**

Tune slice: 2014-12-01 00:00:00 → 2015-01-31 23:59:00 (62.0 days, 87695 valid minutes, 60 injected real-appliance surges from `reports/injections/tune_manifest.json`).

Budget: ≤ 1 false alarm/day · persistence 2 readings · detection window 5 min from onset.

| Detector | Role | Threshold | Recovery | Recall | Detected | False alarms (/day) | Median delay (min) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gradient_boosting` | main detector: HistGradientBoosting expected usage + max(slot spread, trailing 60-min std) spread | 13.00 | 6.50 | 15.0% | 9/60 | 60 (0.968/day) | 1.00 |
| `baseline_rolling_zscore` | baseline: calendar-blind rolling z-score (60-min trailing window) | 15.50 | 7.75 | 13.3% | 8/60 | 56 (0.903/day) | 1.00 |
| `baseline_seasonal_profile` | baseline: seasonal-profile threshold without ML | 310.45 | 155.22 | 0.0% | 0/60 | 0 (0.000/day) | — |

## Expected-usage accuracy on clean tune data

| Model | MAE (kW) | Median abs error (kW) | RMSE (kW) | Bias (kW) |
|---|---:|---:|---:|---:|
| `gradient_boosting` | 0.3048 | 0.0625 | 0.8499 | +0.1394 |
| `seasonal_profile` | 0.3420 | 0.0708 | 0.9261 | +0.2863 |

## GBM feature importance (permutation, tune slice sample)

| Feature | MAE increase (kW) | Relative |
|---|---:|---:|
| `rolling_mean_60` | 0.1625 | 0.55× |
| `rolling_std_60` | 0.0308 | 0.10× |
| `minute_of_day` | 0.0162 | 0.06× |
| `lag_60` | 0.0024 | 0.01× |
| `slot_key` | 0.0006 | 0.00× |
| `slot` | 0.0003 | 0.00× |
| `is_weekend` | 0.0000 | 0.00× |
| `weekday` | -0.0000 | -0.00× |

Notes:
- Holdout slice (2015-02-01 onward) is untouched by tune-slice tuning; final frozen-threshold evaluation is M13.
- gradient_boosting kept as main detector: recall 9/60 (15.0%) at 0.968 FA/day beats/matches rolling z-score 13.3% at 0.903 FA/day and seasonal-profile 0.0% at 0.000 FA/day.
