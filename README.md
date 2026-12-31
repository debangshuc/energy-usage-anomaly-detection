# Energy Usage Anomaly Detection

Detect abrupt upward surges in a single building's 1-minute electricity readings and send
one explainable Telegram alert per surge to the building manager.

## Start here

1. **[`state.md`](state.md)** — project status, milestones, verification gates, blockers.
   Read this first; it tells you what is done and what is left.
2. [`docs/spec.md`](docs/spec.md) — full specification (data, model, alerts, evaluation,
   architecture, UI, conventions).
3. [`docs/decisions.md`](docs/decisions.md) — locked decisions and rationale.

## Status

M0–M2 done (scaffold, REFIT acquisition, 1-min cleaning). Current milestone: M3
(SQLite store) — see `state.md` for the live table.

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
