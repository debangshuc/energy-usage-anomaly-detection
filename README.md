# Energy Usage Anomaly Detection

Detect abrupt upward surges in a single building's 1-minute electricity readings and send
one explainable Telegram alert per surge to the building manager.

## Start here

1. **[`state.md`](state.md)** — project status, milestones, verification gates, blockers.
   Read this first; it tells you what is done and what is left.
2. Working notes (`docs/spec.md`, `docs/decisions.md`, `docs/data-card.md`) live locally
   under `docs/` and are intentionally **not tracked** in git.

## Status

M0–M13 done (scaffold, REFIT acquisition, 1-min cleaning, SQLite store, causal features +
seasonal-profile baseline, residual scoring + provisional threshold tuning, event lifecycle
and alert payload, Telegram delivery + dry-run, minute pipeline + scheduler + replay clock,
minimal Streamlit dashboard, real appliance-profile anomaly injection, tune-slice
evaluation harness with baselines, gradient-boosted expected-usage model, frozen-model
holdout & unseen-home evaluation). Next up: M14 (final tests, README, reproducibility &
report pack) — see `state.md` for the live table.

## Final frozen-model results (M13)

Model `hist-gbm-v1` (artifact SHA-256 `b377c12a…`) and thresholds **alert 13.0 / recovery
6.5** were frozen (tag `v1.0-frozen`, `reports/freeze_manifest.json`) before the single final
evaluation run. No retuning happened afterwards.

| Evaluation set | Days | Recall | False alarms/day | Median delay |
|---|---:|---:|---:|---:|
| House 1 holdout (60 injected real-appliance surges) | 159.5 | 17/60 = 28.3% | 150 (0.941/day) | 1.0 min |
| Unseen House 2 (60 surges, frozen model) | 116.3 | 9/60 = 15.0% | 92 (0.791/day) | 1.0 min |
| Unseen House 5 (60 surges, frozen model) | 155.7 | 16/60 = 26.7% | 145 (0.931/day) | 1.0 min |

20 of 152 clean holdout flags were hand-reviewed: all plausible high-power consumption
(5 monitored appliance, 5 ~10 kW shower-like, 10 unmonitored 2–4 kW loads, 0 data
artefacts). Full reports: `reports/final_results.md`, `reports/final_summary.png`,
`reports/real_flag_review.md`.

## Dashboard

```powershell
$env:ENERGY_ANOMALY_DB = "data/replay.db"   # optional: point at the demo replay DB
.venv\Scripts\python.exe -m streamlit run src/energy_anomaly/dashboard.py
```

Read-only, light neutral theme (no neon). Shows status, actual vs expected band with
flagged surges, events/alerts table and data-quality summary. Screenshot:
`reports/dashboard.png`.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e . --no-deps
.venv\Scripts\python.exe -m pytest
```

Data: the 1-minute REFIT Parquet files for Houses 1 (primary), 2 and 5 (holdout) are
tracked in `data/refit_1min/` so no download is needed to run the pipeline. Raw CSVs are
re-fetchable with `python scripts/fetch_refit.py` (gitignored). See `docs/data-card.md`.
