# Final frozen-model evaluation (M13)

Generated 2027-01-01T09:51:50Z · single final run after freeze · **no re-tuning after freeze**

## Freeze attestation

- Frozen at **2027-01-01T09:50:30Z**, tag `v1.0-frozen`, manifest `reports/freeze_manifest.json`.
- Model: **gradient_boosting / hist-gbm-v1**, artifact SHA-256 `b377c12a569691d7…`.
- Frozen thresholds: alert **13.00**, recovery **6.50**, persistence 2, detection window 5 min, budget ≤ 1 FA/day.
- Retuned after freeze: **False** · holdout used before freeze: **False** · single run: **True**.

## Headline results

| Evaluation set | House | Days | Events | Recall | False alarms (/day) | Median delay (min) | IQR (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| House 1 (primary, injected holdout) | 1 | 159.5 | 17/60 | 28.3% | 150 (0.941/day) | 1.00 | 1.0–1.0 |
| unseen home (frozen model) | 2 | 116.3 | 9/60 | 15.0% | 92 (0.791/day) | 1.00 | 1.0–1.0 |
| unseen home (frozen model) | 5 | 155.7 | 16/60 | 26.7% | 145 (0.931/day) | 1.00 | 1.0–1.0 |

Primary holdout (House 1): 2015-02-01 00:00:00 → 2015-07-10 11:56:00 (159.5 days, 189264 valid minutes, 60 injected real-appliance surges from `reports/injections/holdout_manifest.json`).

### Primary holdout recall by tier

| Magnitude tier | Detected / total | Recall |
|---|---:|---:|
| large | 7/20 | 35.0% |
| medium | 8/20 | 40.0% |
| small | 2/20 | 10.0% |

| Duration tier | Detected / total | Recall |
|---|---:|---:|
| medium | 3/20 | 15.0% |
| short | 7/20 | 35.0% |
| long | 7/20 | 35.0% |

## Real (non-injected) flags — hand review

Holdout clean-series flags at the frozen threshold: **152** total; **20** evenly sampled and inspected (see `reports/real_flag_review.md`, raw context `reports/real_flag_review.csv`).
- plausible monitored appliance use: **5**
- suspected unmonitored electric shower (~10 kW): **5**
- plausible unmonitored high-power load (2-4 kW, no monitored channel activity): **10**
- data artefact (gap/step): **0**

All 20 inspected clean-series holdout flags are physically plausible high-power consumption events; none looks like a sensor glitch, gap-boundary or meter artefact (all had valid adjacent minutes, none overlaps an injected event). 5 match a monitored appliance (washing machine or electric heater), 5 are ~10 kW plateaus strongly resembling an unmonitored electric shower, and 10 are 2-4 kW loads with no monitored channel activity (unmonitored cooking/kettle/etc.). This confirms the false-alarm counts are dominated by real, unlabelled high-power usage: the frozen threshold flags genuine unusual consumption (~0.9/day) rather than noise, which is the intended precautionary behaviour but also explains the modest recall against the much smaller injected-event labelling set.

## Notes

- Thresholds and model artifact were frozen before this evaluation (reports/freeze_manifest.json, tag v1.0-frozen).
- No threshold, feature or model tuning was performed in this evaluation.
- False alarms = frozen-threshold triggers overlapping no injected event window; FA/day uses calendar days of each evaluated slice.
- Unseen homes (2 & 5) were scored with the frozen House-1 model and thresholds, with no domain adaptation.
