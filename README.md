# Energy Usage Anomaly Detection

Detect abrupt upward surges in a single building's 1-minute electricity readings and send
one explainable Telegram alert per surge to the building manager.

## Start here

1. **[`state.md`](state.md)** — project status, milestones, verification gates, blockers.
   Read this first; it tells you what is done and what is left.
2. Working notes (`docs/spec.md`, `docs/decisions.md`, `docs/data-card.md`) live locally
   under `docs/` and are intentionally **not tracked** in git.

## Status

M0–M12 done (scaffold, REFIT acquisition, 1-min cleaning, SQLite store, causal features +
seasonal-profile baseline, residual scoring + provisional threshold tuning, event lifecycle
and alert payload, Telegram delivery + dry-run, minute pipeline + scheduler + replay clock,
minimal Streamlit dashboard, real appliance-profile anomaly injection, tune-slice
evaluation harness with baselines, gradient-boosted expected-usage model). Next up: M13
(frozen-threshold holdout and unseen-home evaluation) — see `state.md` for the live table.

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
