# Energy Usage Anomaly Detection

Detect abrupt upward surges in a single building's 1-minute electricity readings, send one
explainable Telegram alert per confirmed surge to the building manager, and evaluate the
detector with real REFIT appliance episodes replayed as labelled anomalies.

Status: **v1 complete** — milestones M0–M15 done, frozen as `v1.0-frozen`; final report pack
in `reports/` (index: `reports/README.md`). **Phase 2 improvements (M16–M27)** are planned in
**[`state.md`](state.md)** (dashboard UX, alert robustness, uncertainty/trade-off reports,
CI/licence/reproducibility, then v2 detection experiments under a fresh protocol). Live
progress and verification gates are tracked in `state.md` — read it first if you are
working on the repo.

## Final frozen-model results (M13)

Model `hist-gbm-v1` (artifact SHA-256 `b377c12a…`) and thresholds **alert 13.0 / recovery
6.5** (persistence 2 readings, 5-minute detection window) were frozen in
`reports/freeze_manifest.json`, commit `d17faba`, tag **`v1.0-frozen`** — *before* any
holdout scoring. One final evaluation run followed; no retuning happened afterwards.

| Evaluation set | Days | Recall of injected surges | False alarms/day | Median delay |
|---|---:|---:|---:|---:|
| House 1 holdout (60 injected real-appliance surges) | 159.5 | 17/60 = **28.3%** | 150 (**0.941/day**) | **1.0 min** |
| Unseen House 2 (60 injected surges, frozen model) | 116.3 | 9/60 = **15.0%** | 92 (**0.791/day**) | 1.0 min |
| Unseen House 5 (60 injected surges, frozen model) | 155.7 | 16/60 = **26.7%** | 145 (**0.931/day**) | 1.0 min |

- House 1 holdout tier recall: small 2/20, medium 8/20, large 7/20; duration short 7/20,
  medium 3/20, long 7/20. Budget target was ≤ 1 false alarm/day.
- Tune-slice comparison (62 days): GBM 15.0% @ 0.968 FA/day vs rolling z-score baseline
  13.3% @ 0.903 FA/day and seasonal-profile baseline 0/60 (0.000/day) — GBM kept as main,
  a narrow but documented win (see `reports/results.md`).
- Real-flag review: 20 of 152 clean holdout flags hand-inspected (`reports/real_flag_review.md`):
  5 plausible monitored appliance use, 5 suspected unmonitored electric shower (~10 kW),
  10 plausible unmonitored 2–4 kW loads, **0 data artefacts**; none overlapped injected
  events or gaps.
- **Sampling noise (M19)** — 95 % bootstrap CIs computed from the saved frozen results
  (no holdout re-scoring): House 1 holdout recall 28.3 % [18.3, 40.0], FA/day 0.940
  [0.796, 1.097]; unseen House 2 15.0 % [6.7, 25.0] / 0.791 [0.636, 0.954]; unseen House 5
  26.7 % [15.0, 38.3] / 0.931 [0.783, 1.085]; median delay 1.0 [1.0, 1.0] everywhere.
  With 60 injected events per set, **±1–2 events is within sampling noise**
  (`reports/v1_uncertainty.md`); frozen v1 file hashes are pinned in
  `reports/v1_frozen_hashes.json`.

Full reports: `reports/final_results.md`, `reports/v1_uncertainty.md`,
`reports/final_summary.png`, `reports/freeze_manifest.json`, `reports/results.md`,
`reports/real_flag_review.md`.

## How it works

1. **Data** (`data.py`): REFIT cleaned CSVs (8-second-ish Watts) resampled to a strict
   1-minute kW grid. Gaps ≤ 5 min are linearly interpolated and flagged; longer gaps stay
   NaN and are never scored. The tracked 1-min parquet files under `data/refit_1min/` are
   the canonical dataset (raw CSVs are re-fetchable and gitignored).
2. **Expected usage** (`features.py`, `model.py`): `HistGradientBoostingRegressor` (L1
   loss, 80 iters, 15 leaves, seed 42) trained on the **fit slice only** (440,661 rows;
   chronological 85/15 train/calibration split) on calendar + 60-minute context features
   (`minute_of_day, slot, weekday, is_weekend, slot_key, lag_60, rolling_mean_60,
   rolling_std_60`). Short lags are excluded so the model does not copy a spike after one
   minute. A robust seasonal-profile baseline (`features.py`) and a calendar-blind rolling
   z-score baseline (`evaluation.py`) are kept for comparison.
3. **Score**: `(actual − expected) / spread`, where `spread = max(slot_spread,
   trailing_std_60)` (floored at 0.02 kW); `slot_spread` is fitted on fit-calibration
   residuals, `trailing_std_60` is the std of the previous 60 readings. Negative/zero
   scores never alert.
4. **Event lifecycle** (`detector.py`): IDLE → PENDING (one alert-level reading) → ACTIVE
   (second consecutive reading; one alert + payload + chart, persisted in SQLite) →
   RESOLVED (score below recovery threshold 6.5) → re-armed. Missing readings break a
   PENDING run and are ignored while ACTIVE. A replay guard makes processing idempotent.
5. **Alerting** (`alerts.py`): Telegram Bot API (`sendPhoto` with chart + caption, text
   fallback), retries, token redaction, and a safe `alerting.dry_run` default. Credentials
   come from `.env` (gitignored). Payload includes actual vs expected kW, ×-usual
   multiplier, duration, advice line, dashboard link and chart PNG path.
6. **Pipeline** (`pipeline.py`): one `Pipeline.run_once` path for live and replay clocks;
   score → event engine → deliver alert → advance cursor, crash-safe (pending alerts are
   delivered after a restart, reprocessed minutes are skipped).
7. **Dashboard** (`dashboard.py`): read-only Streamlit page (light neutral theme, no
   neon): status header, actual vs expected band with flagged markers and gap bands,
   events & alerts table, data-quality summary.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e . --no-deps
.venv\Scripts\python.exe -m pytest
```

Python 3.11+ (developed on 3.15.3). Dependencies are pinned in `requirements.txt`.

### Reproduce the pipeline from the tracked data

Tracked inputs: `data/refit_1min/house{1,2,5}_1min.parquet` (1-minute REFIT data) and the
committed reports. Generated artifacts (`artifacts/`, `data/*.db`) are gitignored and
recreated by the steps below. Run from the repository root with the venv Python:

```powershell
python scripts\fit_profile.py      # seasonal-profile baseline artifact + fit-week sanity plot
python scripts\inject.py           # tune + holdout injection manifests (real appliance episodes)
python scripts\train_gbm.py        # fit hist-gbm-v1 on the fit slice -> artifacts/gbm_model.joblib
python scripts\evaluate.py         # tune slice: GBM + baselines, thresholds, results reports
python scripts\freeze_model.py     # freeze artifact + thresholds -> reports/freeze_manifest.json
python scripts\evaluate_final.py   # ONE final frozen run: holdout + unseen homes + flag sample
```

`scripts/evaluate_final.py` refuses to run twice and verifies the freeze manifest (artifact
hash, thresholds, config) before scoring. The committed reports and `v1.0-frozen` tag
correspond to the run recorded in `state.md`; re-running reproduces the same procedure
(deterministic seeds; a fresh freeze gets its own timestamp/hash).

Optional raw data re-fetch (network required, ~1.2 GB, gitignored):

```powershell
python scripts\fetch_refit.py
python scripts\build_refit_1min.py
```

### Replay demo (clean DB)

```powershell
python scripts\replay_demo.py --fresh --speed 0     # final frozen model, dry-run alerts
python scripts\replay_demo.py --fresh --live        # real Telegram alerts (needs .env credentials)
```

Default demo window `2015-02-12 11:27 → 11:36` (real ~10.3 kW surge): PENDING 11:30, alert
11:31 (`10.31 kW vs 0.25 kW expected, 41.3× usual`), ACTIVE 11:32, RESOLVED 11:33. Re-running
without `--fresh` resumes from the SQLite cursor. The APScheduler entry point is
`python scripts\scheduler.py` (replay-scheduled or live mode; `--ticks 1` for a single run).
Final live rehearsal (M15): `replay_demo.py --fresh --live --speed 30` ran end-to-end in
**76.4 s**, delivering the alert to Telegram (message_id=4, sendPhoto) and updating the
dashboard (`reports/demo_live_dashboard.png`, Alert `Sent`; active-state view
`reports/dashboard.png`). Offline dry-run fallback takes ~27 s with no network and uses the
saved evidence in `reports/`. See `reports/replay_demo.log`,
`reports/replay_demo_last.json` and `reports/scheduler_dry_run.log` (scheduler log is from
the earlier M8 window/thresholds).

### Dashboard

```powershell
$env:ENERGY_ANOMALY_DB = "data/replay.db"   # optional demo DB; defaults to data/energy.db
.venv\Scripts\python.exe -m streamlit run src\energy_anomaly\dashboard.py
```

Read-only (`mode=ro`), light neutral theme, auto-refresh every 30 s plus a manual **Refresh**
button. The chart has two panels: usage vs expected ± spread (band clipped at ≥ 0 kW) on top,
residual score vs the alert/recovery thresholds with confirmation diamonds below; a "Data may
be stale" note appears when the pipeline cursor runs ahead of the last stored score
(`dashboard.stale_after_minutes: 60`). The events table has **State** (All / ACTIVE / PENDING
/ RESOLVED) and **Window** (All time / last 1, 7 or 30 days) filters, and an **event detail**
card lets you inspect any event: actual/expected kW, × usual, score, duration, alert delivery
status/error, full alert message text and the chart snapshot when available. Screenshots:
`reports/dashboard.png` (active surge at 2015-02-12 11:31) and `reports/demo_live_dashboard.png`
(resolved, Alert Sent). Alerts stay read-only in the dashboard; failed deliveries are retried
via the CLI (`energy-anomaly retry-alerts`, added in M18).

### Telegram credentials (optional)

Copy `.env.example` to `.env` (gitignored) and fill `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID`. Keep `alerting.dry_run: true` in `config.yaml` for logged-only alerts,
or pass `--live` / set it to `false` for real messages. `python scripts\send_test_alert.py --live`
sends a `[TEST]` message with a chart.

Alert policy and recovery:
- `detector.cooldown_minutes` (default **10**; 0 disables) suppresses new events for 10
  minutes after a resolved one, so oscillating loads cannot spam alerts.
- `alerting.notify_resolution` (default off) sends one short **"Surge ended"** follow-up
  when a surge resolves (a `kind='resolution'` alert row; schema v3 `alerts.kind`).
- Failed deliveries are retried with `python -m energy_anomaly retry-alerts --live`
  (`--alert-id N ...` to target specific rows; without `--live` it respects
  `alerting.dry_run` and only reports what would be retried). Dry-run rows are never
  retried automatically.
- Message links use `alerting.dashboard_url` (default `http://localhost:8501`) — update it
  if Streamlit runs on another port.

## Repo layout

```
state.md                     entry point: milestones, gates, blockers, progress log
config.yaml                  thresholds path, model/features/spread, split, alerting, replay, freeze
requirements.txt             pinned dependencies
src/energy_anomaly/
  data.py                    REFIT loading, 1-min resampling, gap policy, DQ stats
  store.py                   SQLite schema (readings, scores, events, alerts, meta, dq_summary)
  features.py                causal calendar/lag/rolling features + seasonal-profile baseline
  model.py                   hist-gbm expected-usage model, spread rule, train/save/load
  detector.py                score, triggers, matching, tuning, EventEngine state machine
  alerts.py                  payload, message, chart snapshot, Telegram delivery/dry-run
  injection.py               real-appliance episode extraction, placement, manifests, apply
  evaluation.py              split guard, metrics, baselines, tune evaluation, reports
  final_eval.py              freeze attestation, single final holdout/unseen evaluation
  pipeline.py                minute pipeline (live/replay/fixed clocks), crash-safe cursor
  dashboard.py               read-only Streamlit dashboard
  cli.py                     init-db, ingest, run-once
scripts/                     fit_profile, inject, train_gbm, evaluate, freeze_model,
                             evaluate_final, replay_demo, scheduler, fetch_refit, build_refit_1min,
                             send_test_alert
tests/                       129 pytest tests (see state.md for what they cover)
data/refit_1min/             tracked 1-min REFIT parquet for Houses 1 (primary), 2 & 5 (holdout)
reports/                     final results, figures, manifests, review notes, evidence logs
.streamlit/config.toml       light theme for the dashboard
```

Working notes (`docs/spec.md`, `docs/decisions.md`, `docs/data-card.md`) live locally under
`docs/` and are intentionally **not tracked** in git (decision D36); `state.md` carries the
tracked project history.

## Data & limitations

- **Dataset:** REFIT: Electrical Load Measurements (Cleaned), University of Strathclyde,
  DOI 10.5281/zenodo.5063428, licence CC BY 4.0; citation: Murray, D., Stankovic, L.,
  Stankovic, V. et al. "An electrical load measurements dataset of United Kingdom
  households from a two-year longitudinal study." *Sci. Data* 4, 160122 (2017).
- **Tracked 1-min data:** House 1 (primary) 2013-10-09 → 2015-07-10, 920,091 minutes,
  **804,702 valid minutes, 87.46% coverage**, 929 interpolated minutes, longest gap 59,906
  minutes (February 2014 missing); House 2 75.44% coverage; House 5 90.84% coverage.
- **Chronological split (House 1):** fit → 2014-12-01 (368.7 valid days), tune →
  2015-02-01 (61.9 valid days), holdout after (131.6 valid days). No random splits; the
  holdout was untouched until the frozen single run.
- **Anomaly definition:** upward surges relative to the building's own expected usage for
  that time-of-day/day type; drops, slow drift and sensor faults are out of scope.
- **Injected evaluation is a proxy:** anomalies are real high-power appliance profiles
  (kettle, dishwasher, washing machines/dryer, electric heater) replayed at quiet night
  windows; 1-minute averaging smooths sub-minute surges. False alarms are triggers
  overlapping no injected event — the hand review shows most are genuine unlabelled
  high-power consumption (unmonitored shower/cooking/kettle loads), so recall against the
  60-event labelled set is conservative.
- **Unmonitored appliances:** House 1's IAM channels do not include shower, kettle, oven/hob
  or tumble dryer; ~10 kW flags match an unmonitored electric shower pattern.
- **Seasonality/shift:** training is fit-slice only (2013-10 → 2014-11); the tune/holdout
  winter months show higher errors than calibration. The trailing-std term in the spread
  helps but expected-usage accuracy remains modest (tune MAE 0.305 kW, median abs error
  0.063 kW).
- **Evaluation noise:** 60 injected events per slice; differences of ±1 event are within
  noise (the GBM vs rolling z-score tune margin was +1 event).
- **Not production-hardened:** single building, historical replay feed, SQLite local store,
  no auth/multi-tenant/cloud deployment; alert advice is a neutral prompt to check
  equipment, not electrical-safety guidance.

## Attribution

REFIT data © University of Strathclyde, used under CC BY 4.0 (see `data/refit_1min/README.md`).
