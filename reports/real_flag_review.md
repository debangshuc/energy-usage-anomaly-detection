# Real (non-injected) holdout flags — hand review (M13)

**Sample:** 20 clean-series triggers from the frozen model/thresholds (alert 13.0, persistence 2)
on the House 1 holdout period (2015-02-01 → 2015-07-10), evenly spaced from **152** total clean
holdout flags. Raw context: `reports/real_flag_review.csv`. None of the reviewed flags overlapped
an injected event; all had valid neighbouring minutes (no gap artefacts).

**Categories:** plausible monitored appliance use **5** · suspected unmonitored electric shower
(~10 kW) **5** · plausible unmonitored high-power load (2–4 kW, no monitored channel activity)
**10** · data artefact **0**.

| # | Timestamp (UTC) | Actual / expected (kW) | Score | Monitored appliances nearby (±2 min) | Assessment | Note |
|---:|---|---:|---:|---|---|---|
| 1 | 2015-02-01 11:35 | 10.35 / 0.26 | 16.9 | none ≥0.20 kW | Suspected electric shower | ~10 kW plateau, unmonitored load |
| 2 | 2015-02-06 09:37 | 2.62 / 0.24 | 22.7 | Washing Machine 2.25 kW | Monitored appliance | matches washer channel |
| 3 | 2015-02-11 16:10 | 3.36 / 0.26 | 17.1 | none ≥0.20 kW | Unmonitored high-power load | 3.4 kW step, likely kettle/cooking |
| 4 | 2015-02-17 10:02 | 10.40 / 0.25 | 22.5 | none ≥0.20 kW | Suspected electric shower | 9.2 kW next minute |
| 5 | 2015-02-22 01:07 | 2.29 / 0.21 | 16.7 | none ≥0.20 kW | Unmonitored high-power load | night-time, sustained; worth a check |
| 6 | 2015-02-25 15:49 | 3.40 / 0.29 | 14.1 | none ≥0.20 kW | Unmonitored high-power load | afternoon appliance |
| 7 | 2015-03-21 17:44 | 3.71 / 0.29 | 17.0 | none ≥0.20 kW | Unmonitored high-power load | rises to 4.98 kW, likely cooking/heating |
| 8 | 2015-03-29 02:11 | 1.26 / 0.26 | 31.5 | Electric Heater 1.01 kW | Monitored appliance | night heater use |
| 9 | 2015-04-01 16:37 | 2.57 / 0.29 | 32.8 | none ≥0.20 kW | Unmonitored high-power load | short burst, drops to 0.19 kW |
| 10 | 2015-04-14 09:25 | 10.30 / 0.25 | 18.6 | none ≥0.20 kW | Suspected electric shower | ~10 kW plateau |
| 11 | 2015-04-18 15:40 | 2.44 / 0.20 | 15.0 | Washing Machine 2.33 kW | Monitored appliance | matches washer channel |
| 12 | 2015-04-26 08:54 | 10.22 / 0.26 | 30.4 | none ≥0.20 kW | Suspected electric shower | ~10 kW plateau |
| 13 | 2015-05-02 07:19 | 3.32 / 0.21 | 14.2 | none ≥0.20 kW | Unmonitored high-power load | morning kettle/other |
| 14 | 2015-05-06 16:28 | 3.20 / 0.24 | 23.4 | none ≥0.20 kW | Unmonitored high-power load | sustained next minute |
| 15 | 2015-05-20 15:03 | 4.83 / 0.22 | 42.2 | Washing Machine 2.26 kW | Monitored appliance | washer + likely unmonitored load |
| 16 | 2015-05-27 11:32 | 3.30 / 0.20 | 22.8 | none ≥0.20 kW | Unmonitored high-power load | sustained next minute |
| 17 | 2015-06-01 15:54 | 3.97 / 0.23 | 14.1 | none ≥0.20 kW | Unmonitored high-power load | drops to 2.02 kW next minute |
| 18 | 2015-06-07 22:04 | 3.42 / 0.25 | 21.5 | none ≥0.20 kW | Unmonitored high-power load | late-evening appliance |
| 19 | 2015-06-30 12:34 | 10.29 / 0.24 | 13.9 | none ≥0.20 kW | Suspected electric shower | ~10 kW step |
| 20 | 2015-07-08 06:22 | 2.50 / 0.20 | 15.8 | Washing Machine 2.33 kW | Monitored appliance | matches washer channel |

## Summary

All 20 inspected clean-series flags are physically plausible high-power consumption events; none
looks like a sensor glitch, gap-boundary or meter artefact. The false-alarm count in the final
evaluation is therefore dominated by real, unlabelled high-power usage (unmonitored shower /
cooking / kettle loads plus monitored laundry and heater), not by noise: at the frozen threshold
the system is doing what a precautionary monitor should do (~0.9 flags/day for a manager to
triage) — which is also why recall against the much smaller 60-event injected labelling set is
modest. House 1's monitored channels do not include shower, kettle, oven/hob or tumble dryer, so
many genuine surges cannot be explained by the IAM channels; the hand review confirms they are
plausible loads rather than anomalies in the data.
