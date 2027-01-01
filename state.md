# Project State — READ THIS FIRST

> Entry point for every human and agent working in this repo. Read this file completely
> before touching anything else, then read `docs/spec.md` and `docs/decisions.md`.
> This file is the single source of truth for **how much is done and what is left**.

- **Last updated:** 2027-01-01
- **Current milestone:** **M20** — Operating curve & explained-vs-unexplained flag analysis
- **Overall progress:** **Phase 1: 16 / 16 done** (M0–M15, tag `v1.0-frozen`) · **Phase 2: 4 / 12 done** (M16–M19 done; M20 next)
- **Next action:** start **M20** — `reports/operating_curve.{png,md}` from saved tune-slice threshold curves (no holdout re-scoring; frozen point marked), IAM-explained classifier (House 1 appliance channels, ±2 min, configurable share, synthetic tests) applied to the 20 reviewed flags + clean tune-slice flags, `reports/fa_breakdown.{json,md,csv}`, frozen-hash guard stays green, README/summary link. Phase 2 order: M16–M18 → M19–M21 → M22–M24 → M25–M27. Confirmed by user: **P1 MIT licence**, **P2 docs stay local**, **P3 v2 success criteria accepted**.
- **v1 freeze rule (do not break):** M13 outputs are frozen evidence — never edit/regenerate/retune `reports/final_results.*`, `reports/freeze_manifest.json`, `reports/real_flag_review.{csv,md,json}`, `reports/final_summary.png`, `reports/results.*` (unless proven byte/numerically identical by a parity test), `reports/injections/{tune,holdout}_manifest.json`, commit `d17faba` / tag `v1.0-frozen`, or the `evaluation.holdout_evaluated` state. Phase 2 detection work happens only in M25–M27 with separate v2 paths/version.
- **M13 final headline (frozen hist-gbm-v1, thresholds 13.0/6.5):** House 1 holdout 17/60 (28.3%) recall, 150 FA (0.941/day), median delay 1.0 min; unseen House 2 9/60 (15.0%) at 0.791 FA/day; unseen House 5 16/60 (26.7%) at 0.931 FA/day; 20 real flags reviewed: all plausible high-power consumption (5 monitored appliance, 5 shower-like ~10 kW, 10 unmonitored 2–4 kW), zero artefacts.

---

## Agent protocol (follow exactly)

1. **Read first:** `state.md` → `docs/spec.md` → `docs/decisions.md`. Do not start work before this.
2. **One milestone at a time.** Work only on the current `in_progress` milestone (or the next
   `todo` milestone whose dependencies are `done`). Do not jump ahead. Milestones marked
   "parallel-safe" by their dependencies may be worked concurrently, but never edit the same files.
3. **Every milestone is sized for one sprint (~150–200 agent requests).** If a milestone is
   turning out much bigger, split it here (add Mx.y) rather than stretching one sprint.
4. **A milestone is `done` only when every exit gate has evidence.** Evidence = test output,
   command output, a file path in the repo, or a note in the Progress Log. If a gate cannot
   be met, the milestone is `blocked` and the reason goes under "Open blockers".
5. **Update this file in the same commit as the work:** tick gates, set status, append a
   Progress Log row, update "Current milestone" and "Next action", and log any new decision
   in `docs/decisions.md`.
6. **Never commit** raw data, the SQLite DB, model artifacts, `.env`, tokens, or virtualenvs.
   Raw data lives under `data/raw/` (gitignored); secrets live in `.env` (gitignored).
   **Exception (D33):** `data/refit_1min/*.parquet` is tracked in git by user request.
   Do not ask for Telegram credentials before M7 (D34).
7. **Stay in scope.** Out-of-scope items are listed in `docs/spec.md`; do not add them.
8. **UI stays minimal** — light neutral theme, no neon, no gradients, no glows. See §9 of the spec.
9. If a gate reveals a spec conflict, fix the spec first (and log the decision), then the code.
10. **Phase 2 immutability (D43):** v1 frozen outputs listed in the header are read-only
    evidence. M16–M24 may add new reports/code and change alerting/dashboard behaviour, but
    must not alter v1 headline numbers or frozen files; M25–M27 (v2) use separate
    `reports/v2/…` paths, a new model version and a new freeze tag. Any new analysis that
    would need the v1 holdout must not re-score/re-tune it — use saved v1 outputs or the v2
    protocol instead.

---

## Status legend

| Status | Meaning |
|---|---|
| `todo` | Not started |
| `in_progress` | Being worked on now (at most one active, unless dependencies allow a parallel sprint) |
| `blocked` | Started or next, but waiting on an external prerequisite or failed gate |
| `done` | All exit gates verified with evidence |

---

## Milestone overview

Each milestone is one sprint (~150–200 agent requests). Dependencies are hard unless noted.

| ID | Milestone | Depends on | Status |
|---|---|---|---|
| M0 | Repo scaffold & agent onboarding | — | `done` |
| M1 | REFIT data acquisition & home selection | M0 | `done` |
| M2 | Cleaning, 1-min resampling & data-quality report | M1 | `done` |
| M3 | SQLite store, schema & idempotent ingestion | M2 | `done` |
| M4 | Features & seasonal-profile baseline | M3 | `done` |
| M5 | Residual scoring & threshold selection | M4 | `done` |
| M6 | Event lifecycle (persistence, dedup, re-arm) & alert payload | M5 | `done` |
| M7 | Telegram delivery with chart snapshot & dry-run mode | M6 | `done` |
| M8 | Minute pipeline, scheduler & accelerated replay clock | M7 | `done` |
| M9 | Minimal Streamlit dashboard | M8 (needs M3) | `done` |
| M10 | Anomaly injection engine (real appliance-profile replay) | M2, M3 | `done` |
| M11 | Evaluation harness: split protocol, metrics & baselines | M5, M10 | `done` |
| M12 | Gradient-boosted expected-usage model & comparison | M11 | `done` |
| M13 | Threshold freeze, final holdout & unseen homes | M12 | `done` |
| M14 | Test suite, README, reproducibility & report pack | M13 | `done` |
| M15 | Demo rehearsal & final acceptance | M14 | `done` |
| **M16** | **Phase 2 — Dashboard insights & chart polish** | M15 | `done` |
| **M17** | **Phase 2 — Dashboard event detail & filters** | M16 | `done` |
| **M18** | **Phase 2 — Alert robustness: cooldown, retry, resolution notice** | M16 (parallel-safe with M17) | `done` |
| **M19** | **Phase 2 — Uncertainty statistics for reports (v1 supplementary)** | M15 | `done` |
| **M20** | **Phase 2 — Operating curve & explained-vs-unexplained flag analysis** | M19 | `todo` |
| **M21** | **Phase 2 — Evaluation tooling speedup & parity** | M19 | `todo` |
| **M22** | **Phase 2 — CI, licence & repo metadata** | M15 | `todo` |
| **M23** | **Phase 2 — One-command reproduce & model fingerprint** | M15 | `todo` |
| **M24** | **Phase 2 — Final one-page report & docs polish** | M19, M20, M21, M22, M23 | `todo` |
| **M25** | **Phase 2 — v2 validation protocol & manifests (v1 holdout untouched)** | M24 | `todo` |
| **M26** | **Phase 2 — v2 detection experiments** | M25 | `todo` |
| **M27** | **Phase 2 — v2 verdict, conditional freeze & report** | M26 | `todo` |

Parallel note: after M3, a second agent can run M10 → M11 → M12 alongside M6 → M9,
provided both branches merge back before M13. Keep file ownership disjoint.
**Phase 2 parallel opportunities:** M17 and M18 can run side by side after M16; M19, M21,
M22 and M23 are independent of each other (M20 needs M19; M24 needs them all). M25–M27
are sequential and must not start before M24 closes the v1.1 polish/report pack.

---

## Milestone details

> "Gates" are the blockers that verify a milestone is fully reached. All must be ticked.

### M0 — Repo scaffold & agent onboarding
**Goal:** installable package skeleton, config, secrets template, docs, smoke test.
- Deliverables: `pyproject.toml` or `requirements.txt`, `src/energy_anomaly/` package stubs,
  `config.yaml`, `.env.example`, `README.md` (points here first), `tests/` smoke test.
- Gates:
  - [x] Fresh venv install succeeds (`.venv`, Python 3.15.3, `pip install -e ".[dev]"`; pinned `requirements.txt`)
  - [x] `python -m energy_anomaly --help` exits 0
  - [x] `pytest` passes the smoke test (3 passed)
  - [x] `.env`, `data/raw/`, `data/interim/`, `*.db`, `.venv/` gitignored; `data/refit_1min/` intentionally tracked (D33)
  - [x] `README.md` tells newcomers to read `state.md` first
  - [x] This file reflects M0 status + progress log entry + commit made

### M1 — REFIT data acquisition & home selection
**Goal:** raw REFIT data on disk (gitignored), primary home + 2 holdout homes chosen.
- Deliverables: `scripts/fetch_refit.py` (download + MD5 verify), `data/raw/refit/` raw CSVs
  (gitignored) + `CLEAN_READ_ME_081116.txt`, tracked manifest `data/refit_1min/MANIFEST.json`
  (source URLs, checksums, home IDs), data card `docs/data-card.md`.
- Gates:
  - [x] Aggregate + per-appliance CSVs present for Houses 1, 2, 5; MD5s match Zenodo record 5063428
  - [x] Units verified from the files: Watts at ~7 s median spacing → 1-min mean kW (documented)
  - [x] Primary = House 1 (639 d, 87.5 % coverage, electric heater/laundry appliances);
        holdouts = House 2 & 5; Houses 3/11 avoided (solar on aggregate) — D35
  - [x] ≥ 12 months usable aggregate for primary: fit slice alone has 368.7 valid days
        (804,702 valid minutes overall) — documented in `docs/data-card.md`
  - [x] Nothing under `data/raw/` is tracked by git (`git check-ignore` verified)

### M2 — Cleaning, 1-min resampling & data-quality report
**Goal:** deterministic clean series on a strict 1-min grid for aggregate + appliance channels.
- Deliverables: `src/energy_anomaly/data.py`, `scripts/build_refit_1min.py`, tracked parquet
  under `data/refit_1min/` + `house*_dq.json` + `MANIFEST.json`, tests in `tests/test_data.py`,
  DQ summary in `docs/data-card.md`.
- Gates:
  - [x] Output resampled to 1-min mean power in kW (`aggregate_kw`, `appliance1..9_kw`)
  - [x] Timestamps from `Unix` UTC; DST already fixed by REFIT; duplicates checked (0 found)
  - [x] Gaps ≤ 5 min linearly interpolated + flagged; gaps > 5 min stay NaN; edges never filled
        (fixed `interpolate(limit=5)` partial-fill bug; test covers a 15-min gap)
  - [x] Gap stats per home reported: rows, valid/missing minutes, coverage %, interpolated
        minutes, longest gap (`house*_dq.json`, `docs/data-card.md`)
  - [x] Deterministic resampling (test `test_resampling_is_deterministic`; sorted 1-min grid)
  - [x] `pytest`: 8 passed (resample, short/long gaps, edge gaps, determinism, smoke)

### M3 — SQLite store, schema & idempotent ingestion
**Goal:** one SQLite DB holds readings, scores, events, alerts, meta.
- Deliverables: `src/energy_anomaly/store.py` (schema + queries + ingest), CLI commands
  `energy-anomaly init-db` and `energy-anomaly ingest [--home N] [--db PATH] [--limit N]`,
  `tests/test_store.py`.
- Gates:
  - [x] Tables created via `init_db`/`init-db`: `readings`, `scores`, `events`, `alerts`, `meta`,
        `dq_summary` + `schema_version` in meta (idempotent `CREATE IF NOT EXISTS`)
  - [x] Ingesting same parquet twice creates no duplicates: CLI run 1 `inserted=804702`,
        run 2 `inserted=0 already_present=804702 rows=804702`
  - [x] Resume after interruption picks up missing rows without duplicates: test simulates
        partial ingest (13) then full ingest → inserted=27, total=40. No re-send guaranteed by
        schema: `UNIQUE(event_id)` on `alerts` + at most one open event (partial unique index)
  - [x] DB path configurable (`config.yaml data.db_path` + `--db`); `data/*.db`,
        `*.db-wal`, `*.db-shm` gitignored (verified `git check-ignore`)
  - [x] `pytest`: 18 passed (store schema, idempotency, resume, alert uniqueness, single open
        event, meta, DQ upsert, tz normalisation, real 804,702-row House 1 ingest)

### M4 — Features & seasonal-profile baseline
**Goal:** calendar/lag features and a robust time-of-day × weekday expected-usage profile.
- Deliverables: `src/energy_anomaly/features.py` (features + `SeasonalProfile`),
  `scripts/fit_profile.py`, `tests/test_features.py`, artifact
  `artifacts/seasonal_profile.json` (gitignored), `reports/profile_fit_summary.json`,
  `reports/profile_fit_week.png`; `profile:` block added to `config.yaml`.
- Gates:
  - [x] Slot definition documented (`features.py` docstring, `docs/spec.md` §5.2, summary):
        15-min bucket × weekday/weekend groups → 2 × 96 = 192 slots, `slot_key` shared with GBM
  - [x] Robust median + MAD-sigma per slot, fit slice only: 2013-10-09 → 2014-11-30,
        527,743 valid rows, 192/192 slots direct `slot+mad`; expected median 0.234 kW,
        spread median 0.084 kW (range 0.027–0.277); artifact saved
  - [x] Zero/near-zero spread fallback: MAD-sigma → IQR-sigma → global residual sigma → floor
        0.02 kW; thin slots (<30 samples) pool same time slot then global; tests cover constant
        series (floor), MAD=0/IQR>0 (iqr), 2 days (pooled), 1 day (global)
  - [x] Cold-start rule: `scorable_mask` marks `ts < first_reading + 7 days` unscorable
        (config `min_history.cold_start_days`); boundary tested; sleeps in detector at M5
  - [x] Leakage tests pass: truncating/mutating future values leaves features at ≤ cut
        unchanged; changing the current reading leaves same-row features unchanged; lag and
        rolling hand-computed checks; `predict` uses timestamps only
  - [x] Sanity plot saved: `reports/profile_fit_week.png` (fit week 2014-06-02, 10,048 valid
        minutes, mean abs error 0.134 kW) + `reports/profile_fit_summary.json`

### M5 — Residual scoring & threshold selection
**Goal:** normalized residual score and a threshold that spends the ≤1 false alarm/day budget.
- Deliverables: `src/energy_anomaly/detector.py` (`compute_scores`, `detect_triggers`,
  `trigger_times`, `evaluate_triggers`, `tune_threshold`), `scripts/tune_threshold.py`,
  `tests/test_detector.py`, `store.upsert_scores`, `reports/threshold_tuning.{json,png}`.
- Gates:
  - [x] `score = (actual − expected) / spread`; missing → NaN; non-positive spread raises;
        negative/zero scores never alert (`detect_triggers` requires score > 0) — tested
  - [x] Threshold tuned on tune slice (2014-12-01 → 2015-02-01, 62.0 days, 87,695 valid
        obs) against provisional parametric spikes (60 events): best recall at FA ≤ 1/day
        → `T_alert = 83.49`, detected 10/60 (recall 16.7%), 61 FA = 0.984 FA/day (budget met)
  - [x] Budget-unreachable path implemented + tested (`budget_met=false`, closest FA/day
        point returned); with the full candidate grid a feasible point existed (higher
        thresholds approach 0 alerts), so the provision applies to restricted grids
  - [x] `pytest`: 48 passed (17 new detector tests: hand-computed scores, zero/negative
        spread, NaN gaps, negative scores, persistence 2/3, strict 1-min grid, matching
        within-K/overlap, tie-break, unreachable budget, no-event case)
  - [x] Thresholds + date + tuning summary stored in `meta` (`detector.alert_threshold`,
        `detector.recovery_threshold` = 41.7433 = 0.5×T, `detector.tuned_at`,
        `detector.tuning`), `reports/threshold_tuning.json` (255 candidates + curve),
        `reports/threshold_tuning.png`; observed tune-slice scores written to `scores`
- **Risk to revisit:** provisional tuning gives low recall (16.7%) at the 1 FA/day budget
  because 1-min household spikes score 40–290 against narrow profile spreads. M10 uses real
  appliance-profile replays and M11–M12 re-tune with baselines + GBM; consider per-slot
  thresholds or an absolute-residual term if final recall stays poor (log a decision then).

### M6 — Event lifecycle & alert payload
**Goal:** glitch suppression, exactly one alert per event, clean re-arm, explanatory payload.
- Deliverables: `EventEngine` state machine in `detector.py`, `alerts.py` payload builder +
  message formatter + chart renderer, `events.hits` schema v2 migration, tests in
  `tests/test_lifecycle.py` (+ migration test in `tests/test_store.py`).
- Gates:
  - [x] Single anomalous reading → PENDING (no alert); next reading normal or between
        thresholds → PENDING deleted silently (`cancelled_pending`); 2 consecutive
        alert-level readings → ACTIVE + exactly one alert row (`ok=0`, `channel=telegram`)
  - [x] Continued anomaly: no further alerts, peak tracked; recovery below `T_recover`
        resolves + re-arms; later surge creates a new event and a second alert (tested)
  - [x] Hysteresis: thresholds 10 / 5 — score 7 while ACTIVE stays ACTIVE (no alert, no
        resolve); 4.9 resolves; PENDING cancels at 7; invalid `recovery >= alert` rejected
  - [x] Payload + text contain: timestamp (`Mon 03:01 UTC` / `Tue 09:47 UTC`), actual vs
        expected kW, ×-usual multiplier (or near-zero note), duration (`Ongoing: 2 min`),
        one-line advice, dashboard link, chart PNG path; real-data smoke over 3 tune days
        (2015-01-05→08) produced 2 RESOLVED events + 2 alerts with charts
        `artifacts/charts/event_1.png`, `event_2.png` (alert #1: 10.36 kW vs 0.23 kW,
        44.7× usual)
  - [x] State persists in SQLite and survives restart: tests reopen connection mid-PENDING
        and mid-ACTIVE; open event resumes, no duplicate alert; reprocessing same/older ts
        is `skipped`; `events.last_processed_ts` guards replays
  - [x] `pytest`: 59 passed (10 new lifecycle tests + schema v2 migration test)

### M7 — Telegram delivery with chart snapshot & dry-run mode
**Goal:** real Telegram alerts when credentials exist; safe logged dry-run otherwise.
- Deliverables: `send_telegram_alert` + `deliver_alert` in `alerts.py`,
  `scripts/send_test_alert.py` (`--live`), `alerting.telegram` config block,
  `tests/test_alerts.py`.
- Gates:
  - [x] Message + chart photo delivered through the Bot API (14 mocked tests pass:
        `sendPhoto` with caption + PNG, `sendMessage` fallback, retries, caption truncation)
  - [x] Live test evidence recorded (2026-12-31): `scripts/send_test_alert.py --live` →
        status `sent`, method `sendPhoto`, message_id **3**, attempts 1, DB `ok=1`; dry-run
        mode logged the same payload with status `dry_run` and row untouched
  - [x] Missing/failed Telegram never crashes: API/network errors and missing credentials
        return `failed`/`missing_credentials` and write sanitised `alerts.error`; tests pass
  - [x] Dry-run (config default `alerting.dry_run: true`) logs the exact text + chart path
        without sending (tests assert no network call, row left untouched)
  - [x] No token/chat-id in code, logs, DB, or git: credentials read only from `.env`
        (gitignored); token redacted as `<redacted>` in error strings (tested)
- Note: `scripts/send_test_alert.py --live` output is the live evidence; the real `alerts`
  table in `data/energy.db` was not polluted (test used a throwaway DB).

### M8 — Minute pipeline, scheduler & accelerated replay clock
**Goal:** one command scores each new minute; the same path runs live or in replay.
- Deliverables: `src/energy_anomaly/pipeline.py` (`Pipeline`, `run_once`, `LiveClock`,
  `ReplayClock`, `FixedClock`, `load_expected_model`, `prepare_replay_db`),
  `scripts/replay_demo.py`, `scripts/scheduler.py` (APScheduler), CLI `run-once`,
  `pipeline:`/`replay:` config blocks, `tests/test_pipeline.py`,
  evidence logs `reports/replay_demo.log`, `reports/replay_resume.log`,
  `reports/scheduler_dry_run.log`, `reports/replay_demo_last.json`.
- Gates:
  - [x] `run_once` idempotent per timestamp & safe every minute: second call at same clock
        is a no-op (`candidates=0, processed=0`, no new scores/events/alerts); `batch_limit`
        increments process in order (2+2+1 readings); cursor in `meta['pipeline.cursor_ts']`
  - [x] Replay of N minutes reproduces offline scores exactly: 30-minute replay on a fitted
        profile is bit-for-bit equal (`np.array_equal`) to the offline vectorised
        `compute_scores` for score/expected/spread; `model_version = seasonal-profile-v1`
  - [x] Seeded surge reaches M7 alert path: unit test with fake Telegram session (sendPhoto,
        message_id 901, exactly 1 call, alert `ok=1`); real replay 2015-01-06 09:43→09:50:
        pending 09:46 → activated + dry-run alert 09:47 (10.36 kW vs 0.23 kW, 44.7× usual,
        chart `artifacts/charts/event_1.png`) → resolved 09:48 (evidence
        `reports/replay_demo.log`, `reports/replay_demo_last.json`)
  - [x] Scheduler dry-run evidence: APScheduler `BackgroundScheduler` ran 8 ticks
        (`--interval-seconds 0.25`, replay-scheduled, fresh DB): tick 4 pending 09:46,
        tick 5 activated + dry-run alert 09:47 (`alerts=1`), tick 6 resolved 09:48,
        "scheduler stopped after 8 tick(s)"; log `reports/scheduler_dry_run.log`.
        Cron/Task Scheduler command documented: `python -m energy_anomaly.cli run-once`
        (CLI added; note APScheduler fix: per-tick SQLite connection on worker thread)
  - [x] Kill mid-replay & restart resumes without duplicates/lost alerts: crash-simulation
        test kills delivery after the alert row is created → restart delivers pending alert
        once (sendPhoto), reprocessed minute is `skipped`, final: 1 event, 1 alert, 1 send,
        12/12 scores; second test covers pending alert with no new readings; real replay
        resume 09:43→09:45 then re-run resumed 09:46→09:50 → 1 event/1 alert, cursor 09:50
        (`reports/replay_resume.log`)
  - [x] `pytest`: 83 passed (10 new pipeline tests; M7 dry-run test updated for
        `error='dry_run (not sent)'`)

### M9 — Minimal Streamlit dashboard
**Goal:** a calm, minimal light-theme dashboard fed only from SQLite.
- Deliverables: `src/energy_anomaly/dashboard.py` (data layer + Plotly figure + Streamlit
  render), `.streamlit/config.toml` (light theme, minimal toolbar), `tests/test_dashboard.py`,
  `reports/dashboard.png`, config `dashboard.chart_hours`; `ENERGY_ANOMALY_DB` env override.
- Gates:
  - [x] Shows actual vs expected ± spread band, flagged event markers, gap bands, 10-column
        events & alerts table with alert status, DQ metrics (coverage, valid days,
        interpolated, longest gap) + range/split caption; refresh reflects new DB rows
        (loader reads fresh each call; test appends reading+score+event resolution and
        re-loads; `st.fragment(run_every=refresh_seconds)` auto-refresh). AppTest render:
        0 exceptions, 1 dataframe, metrics 87.5% / 558.8 / 929 / 59906
  - [x] Style checklist passes: `.streamlit/config.toml` base light, bg `#FFFFFF`, panel
        `#F7F7F5`, text `#1F2328`, accent `#2F6F4E`, anomaly `#B42318`, system sans-serif,
        toolbar minimal; palette test allows only the 8 documented light/neutral colours;
        no gradients/glows/custom CSS; screenshot visually checked
  - [x] Demo DB with a surfaced event: fresh replay 2015-01-06 09:43→09:47 in
        `data/replay.db` → ACTIVE event #1 (onset 09:46, peak 10.36 kW vs 0.23 kW,
        44.7× usual, score 132.3, alert `Dry-run`); screenshot `reports/dashboard.png`
        (1280 px viewport, full page) shows header status, chart with `Event #1` marker,
        table and DQ; real browser render via system Chrome (Playwright) + Streamlit AppTest
  - [x] Read-only, no alert-sending/tuning: `open_readonly` uses SQLite `mode=ro`
        (INSERT/DELETE raise OperationalError — tested); source scan test forbids
        send/deliver/EventEngine/tune references; empty/missing/unreadable DB handled
        with plain messages
  - [x] `pytest`: 93 passed (10 new dashboard tests)

### M10 — Anomaly injection engine (real appliance-profile replay)
**Goal:** realistic labelled spikes for evaluation, never touching training data.
- Deliverables: `src/energy_anomaly/injection.py` (extraction, pool, selection, apply,
  manifest round-trip, artifacts writer), `scripts/inject.py`, `injection:` config block,
  `tests/test_injection.py`, `reports/injections/{tune,holdout}_manifest.json`,
  `{tune,holdout}_events.csv`, `summary.json`, `reports/injection_sanity.png`.
- Gates:
  - [x] Real high-power appliance episodes extracted from REFIT per-appliance channels at
        1-min kW: houses 1/2/5 channels per data card → pool **12,334 episodes**; each has
        `profile_kw` length == `duration_min`; test checks real pool labels/units/values
  - [x] Episodes added to aggregate at contextually unusual timestamps, units preserved:
        onsets 23:00–04:59, window baseline valid and < 1.0 kW, ≥ 60 min buffer between
        windows; profile added in kW without scaling; test verifies every event's baseline
        window, spacing and exact addition (test caught + fixed a forward-window alignment
        bug in the rolling baseline check; manifests regenerated)
  - [x] Tiers cover small/medium/large magnitudes and short/medium/long durations:
        mean-kW tiers 0.5–1.0 / 1.0–2.0 / 2.0–3.5, duration 2–5 / 6–15 / 16–45 min
        (inclusive), all 9 cells populated — tune mag 20/20/20, dur 21/20/19, cells 6–7
        each; holdout mag 20/20/20, dur 20/20/20, cells 6–7 each
  - [x] Manifests record event_id, slice, onset_ts, end_ts, duration_min, source_home,
        source_appliance, appliance_label, source_episode_onset_ts, added_mean_kw,
        added_peak_kw, magnitude_tier, duration_tier, profile_kw; seed 42 fixed;
        JSON+CSV written; summary.json has pool/source mix; round-trip test passes
  - [x] Fit-slice injection impossible: `assert_injectable_slice`/`select_injections`
        reject `fit` and unknown slices; `apply_injections` raises InjectionError for any
        onset < fit_end (boundary onset == fit_end allowed); applied tune events leave all
        fit-slice values identical (`array_equal(equal_nan=True)`) — all tested
  - [x] Target volume: `events_per_slice = 60` placed in both tune and holdout
        (≥ configured min 50); sanity plot `reports/injection_sanity.png` saved (3 examples:
        small electric heater, medium long dishwasher, large dishwasher)
  - [x] `pytest`: 103 passed (10 new injection tests)

### M11 — Evaluation harness: split protocol, metrics & baselines
**Goal:** frozen, reproducible numbers: event recall, false alarms/day, detection delay.
- Deliverables: `src/energy_anomaly/evaluation.py`, `scripts/evaluate.py`,
  `baselines.rolling` + `evaluation.results_*` config, `tests/test_evaluation.py`,
  `reports/results.json`, `reports/results.csv`, `reports/results.md`,
  `reports/baseline_comparison.png`.
- Gates:
  - [x] Chronological split enforced: `chronological_slices` validates
        `data_start < fit_end < tune_end <= data_end`, returns end-exclusive
        fit/tune/holdout; bad configs raise `EvaluationError` (tested); tune-injection
        loader rejects events outside tune or before fit_end
  - [x] Event detected only if trigger in `[onset, min(onset+5min, end)]`: hand-crafted
        tests cover boundary (onset+5 detected incl., onset+6 inside a 20-min event not
        detected and not FA, trigger before onset → FA); `metrics_from_triggers` wraps
        `detector.evaluate_triggers`
  - [x] False alarm = trigger overlapping no injected event window, reported per day:
        `false_alarms_per_day = FA / days` tested (1 FA over 2 days = 0.5/day; late trigger
        inside long event not FA; extra trigger inside an event not FA)
  - [x] Metrics unit-tested on hand-crafted miss / late / false alarm / long event cases
        (`tests/test_evaluation.py`, 11 tests) + `evaluate_scores` consistency test
  - [x] Both baselines tuned to the same ≤1 FA/day budget (same grid rule, persistence 2,
        5-min window): actual tune run (62.0 days, 87,695 valid min, 60 real injections):
        - `seasonal_profile` (main for now): T=310.45, recall 0/60 (0.0%), 0 FA/day → 0 FA
        - `baseline_rolling_zscore`: T=15.50, recall 8/60 (13.3%), 56 FA = 0.903/day, delay 1.0
        - `baseline_seasonal_profile`: identical to main until M12 adds GBM (documented)
        Profile score note: cheapest point with any detection is T=60.15 → 3/60 at
        1.35 FA/day (above budget) — profile-only score is too noisy at this budget
  - [x] Holdout untouched by tuning: `ensure_tuning_slice("holdout")` raises EvaluationError
        ("frozen until M13"); results.json `tuned_on="tune"`, `holdout_used=false`,
        manifest reference `reports/injections/tune_manifest.json` only; committed-results
        test enforces these; progress log entry records it
  - [x] DB meta updated from real tune: `detector.alert_threshold=310.4469`,
        `recovery=155.2235`, `provisional=False`, `evaluation.tuned_slice=tune`,
        `holdout_used=False`, `tuned_at=2027-01-01T08:33:25Z`
  - [x] `pytest`: 114 passed (11 new evaluation tests)
- **Risk to revisit (M12/M15):** retuned threshold 310.45 > 132.3 (score of the M8 demo
  replay surge at 2015-01-06 09:47), so that old replay window no longer alerts under fresh
  thresholds. M12's GBM + re-tune (M13 freeze) must pick a new demo window/surge for M15;
  the M8 logs/screenshot stay as historical evidence.

### M12 — Gradient-boosted expected-usage model & comparison
**Goal:** HistGradientBoosting (or LightGBM) expected-usage model vs the baselines.
- Deliverables: `src/energy_anomaly/model.py` (`GradientBoostExpectedModel`,
  `train_gradient_boost_model`, save/load), `scripts/train_gbm.py`, `model:` config block,
  `tests/test_model.py`, pipeline GBM loading/history branch, updated `evaluation.py` /
  `scripts/evaluate.py` + reports, DB meta model keys.
- Gates:
  - [x] Trained on fit slice with calendar + lag/rolling features only, leakage test
        passes: 440,661 train rows (first 85% of fit) + 87,082 calibration rows (last 15%),
        all before `split.fit_end` (2014-11-30 23:59); features `minute_of_day, slot,
        weekday, is_weekend, slot_key, lag_60, rolling_mean_60, rolling_std_60` (D38);
        tests: mutating future values leaves earlier predictions unchanged, mutating the
        current reading leaves same-row expected/spread unchanged; spread fit only on
        fit-calibration residuals (189/192 slot+MAD, 3 global)
  - [x] Scored on tune slice with threshold tuned to the same ≤1 FA/day budget:
        T=13.00, recovery 6.50, recall 9/60 (15.0%), 60 FA = 0.968 FA/day, median delay 1.0
  - [x] Beats/matches both baselines on event recall at equal budget: rolling z-score
        8/60 (13.3%) at 0.903 FA/day; seasonal profile 0/60 (0.000/day); decision = keep
        GBM as main (D39, recorded in results.json/md + DB meta) — margin is narrow
        (+1 event, +0.065 FA/day) and documented honestly. Clean-tune expected accuracy:
        GBM MAE 0.3048 / median AE 0.0625 / RMSE 0.8499 / bias +0.1394 kW vs profile
        0.3420 / 0.0708 / 0.9261 / +0.2863 kW
  - [x] Training reproducible (seed 42, fixed params, early_stopping false; test: two runs
        give bit-identical predictions & calibration stats); artifact `artifacts/gbm_model
        .joblib` + meta JSON (gitignored); DB meta `model.type=gradient_boosting`,
        `model.version=hist-gbm-v1`, `model.artifact_path`, `model.trained_at`,
        `model.training`; pipeline loads GBM from DB history (test matches offline
        predictions exactly, scores tagged `hist-gbm-v1`)
  - [x] Results table + feature importance saved: `reports/results.{json,csv,md}`,
        `reports/baseline_comparison.png`, `reports/model_training.json`,
        `reports/feature_importance.{csv,png}` — top features rolling_mean_60 (+0.1625 kW),
        rolling_std_60 (+0.0308), minute_of_day (+0.0162), lag_60 (+0.0024), slot_key
        (+0.0006); threshold curves for all detectors in results.json
  - [x] `pytest`: 122 passed (8 new model tests: fit-slice metadata, determinism, spread
        rule, causality, save/load, pipeline DB-history branch, expected quality & FI)
- **Demo note:** re-running `replay_demo.py --fresh` on 2015-01-06 09:43–09:50 with the
  GBM/T=13 now yields pending 09:46 → cancelled 09:47 (0 events, 0 alerts); the old M8
  logs remain historical evidence and `reports/replay_demo_last.json` was restored to that
  state. M15 must pick a new demo window (real or seeded surge that GBM detects).

### M13 — Threshold freeze, final holdout & unseen homes
**Goal:** the reportable headline result, produced without holdout peeking.
- Deliverables: `src/energy_anomaly/final_eval.py`, `scripts/freeze_model.py`,
  `scripts/evaluate_final.py`, `tests/test_final_eval.py`, `freeze:` config block,
  `reports/freeze_manifest.json`, `reports/final_results.{json,csv,md}`,
  `reports/final_summary.png`, `reports/real_flag_review.{csv,md,json}`,
  `reports/injections/unseen_house{2,5}_manifest.json`.
- Gates:
  - [x] Thresholds + model frozen and tagged before first holdout run: `freeze_model.py`
        wrote `reports/freeze_manifest.json` (frozen_at 2027-01-01T09:50:30Z, model
        `hist-gbm-v1` artifact sha256 `b377c12a…`, alert 13.0 / recovery 6.5, persistence 2,
        window 5, budget 1.0, split, holdout homes [2,5], policy no-retune) + meta
        `freeze.frozen=True`, `freeze.holdout_evaluated_before_freeze=False`; committed
        `d17faba`, annotated tag **`v1.0-frozen`** created & pushed BEFORE holdout scoring
  - [x] Single final holdout run, no re-tuning, attested: `scripts/evaluate_final.py`
        verified freeze (artifact hash + config + thresholds; tamper tests pass),
        `ensure_holdout_not_evaluated` guard active, ran once at 2027-01-01T09:51:50Z; meta
        `evaluation.holdout_evaluated=True`; attestation block in final_results.json/md
        (`retuned_after_freeze: false`, `holdout_used_before_freeze: false`, `single_run:
        true`); no thresholds/model changed
  - [x] Headline numbers written (House 1 holdout 2015-02-01 → 2015-07-10, 159.5 days,
        189,264 valid minutes, 60 injected events): **recall 17/60 = 28.3%**, **FA 150 =
        0.941/day**, **median delay 1.0 min (IQR 1.0–1.0; min/mean/max 1.0)**; tier recall
        small 2/20, medium 8/20, large 7/20; short 7/20, medium 3/20, long 7/20
  - [x] Frozen model scored on 2 unseen REFIT homes (frozen thresholds, no domain
        adaptation, 60 deterministic injected surges each, manifests saved): House 2
        (116.3 days) **9/60 = 15.0%**, 92 FA (**0.791/day**), delay 1.0 min; House 5
        (155.7 days) **16/60 = 26.7%**, 145 FA (**0.931/day**), delay 1.0 min
  - [x] ≥ 20 real flags hand-inspected with plausibility notes: 152 clean-series holdout
        flags total; 20 evenly spaced reviewed → 5 plausible monitored appliance use
        (washing machine / electric heater), 5 suspected unmonitored electric shower
        (~10 kW plateaus), 10 plausible unmonitored 2–4 kW loads, 0 data artefacts; none
        overlapped injected events or gaps (`reports/real_flag_review.{csv,md,json}`)
  - [x] `pytest`: 129 passed (7 new final_eval tests: freeze manifest/meta/idempotency,
        freeze refused post-holdout, tamper detection, single-run guard, delay summary,
        tier breakdown, final report rendering)
- Notes: final reports `reports/final_results.{json,csv,md}`, `reports/final_summary.png`;
  freeze manifest & tag pushed; holdout results are single-run frozen-model numbers.

### M14 — Test suite, README, reproducibility & report pack
**Goal:** a stranger can clone, install, run, and trust the repo.
- Deliverables: final README, fixed pinned `requirements.txt`, `reports/README.md` report
  index, refreshed replay demo evidence & dashboard screenshot, `docs/spec.md` §11a
  deviations + D41/D42.
- Gates:
  - [x] `pytest` green (129 passed) from a clean venv following only the README: fresh
        `python -m venv` + `pip install -r requirements.txt` + `pip install -e . --no-deps`
        + `python -m pytest` → 129 passed. **Bug caught & fixed:** `requirements.txt`
        contained a self-referential `-e git+https://github.com/…@564063d…` line from the
        M0 freeze that broke clean installs; removed (57 pinned deps, no project itself,
        no playwright). Clean-venv test venv was in temp, not tracked.
  - [x] End-to-end replay demo from README on a clean DB: new default window **2015-02-12
        11:27 → 11:36** (D41; old 09:43–09:50 window no longer alerts under frozen GBM
        T=13). `python scripts/replay_demo.py --fresh --speed 0` rebuilt `data/replay.db`
        from tracked parquet (804,702 readings, thresholds 13.0/6.5): PENDING 11:30 →
        activated + dry-run alert 11:31 (**10.31 kW vs 0.25 kW expected, 41.3× usual**) →
        ACTIVE 11:32 → RESOLVED 11:33; 1 event, 1 alert, cursor 11:36. Evidence updated:
        `reports/replay_demo.log`, `reports/replay_demo_last.json`; dashboard screenshot
        refreshed from this window (`reports/dashboard.png`, "Surge active", alert
        threshold 13.00 / recovery 6.50).
  - [x] No data/DB/secret/artifact files tracked; DQ stats & limitations documented:
        tracked-file scan clean (only `data/refit_1min/` parquet + README/MANIFEST/dq
        tracked; no `docs/`, `.env`, `*.db`, `artifacts/`, caches, venv, playwright); token
        pattern scan over tracked files = none; README "Data & limitations" documents
        coverage (House 1 87.46%, 804,702 valid min, Feb 2014 gap), split, injected-proxy
        caveat, unmonitored appliances, seasonality/shift, evaluation noise, prod caveats.
  - [x] `docs/spec.md` matches built state or deviations logged: added §11a Deviations
        (docs local-only, tracked 1-min data, M5 tuning superseded, D38 GBM features/spread,
        D39 main decision, D40 freeze protocol, D41 demo window, wide dashboard layout,
        joblib artifact, 129 tests, Playwright dev-only); decisions log D36–D42.
  - [x] Final results bundle under `reports/`: 33 tracked files incl. `README.md` index,
        `final_results.{json,csv,md}`, `final_summary.png`, `freeze_manifest.json`,
        `real_flag_review.{csv,md,json}`, `results.{json,csv,md}`, `baseline_comparison.png`,
        `feature_importance.{csv,png}`, `model_training.json`, `profile_fit_summary.json`,
        `profile_fit_week.png`, `injection_sanity.png`, `injections/*` (tune, holdout,
        unseen 2 & 5 manifests/CSVs, summary), `dashboard.png`, `replay_demo.log`,
        `replay_demo_last.json`, `replay_resume.log`, `scheduler_dry_run.log`.
  - [x] `pytest`: 129 passed in both the main venv and the clean temp venv.

### M15 — Demo rehearsal & final acceptance
**Goal:** a timed, reliable demo and a closing state of this file.
- Deliverables: `docs/demo-runbook.md` (local-only), live demo evidence
  `reports/replay_demo.log`, `reports/replay_demo_last.json`,
  `reports/demo_live_dashboard.png`; README + `reports/README.md` updated; final state.
- Gates:
  - [x] Timed end-to-end run (< 10 min): 2027-01-01 15:49:54 → 15:50:41 UTC, **76.4 s**
        total (`replay_demo.py --fresh --live --speed 30`): replay DB rebuilt (804,702
        readings, thresholds 13.0/6.5); PENDING 11:30 → activated + **live Telegram alert
        11:31** (`10.31 kW vs 0.25 kW expected, 41.3× usual`, message_id **4**, sendPhoto,
        attempts 1, `alerts.ok=1`) → ACTIVE 11:32 → RESOLVED 11:33 → 1 event/1 alert,
        cursor 11:36. Dashboard on the live replay DB rendered Event #1 RESOLVED 11:30→11:33,
        peak 10.31 vs 0.25 kW, 41.3×, score 68.5, State RESOLVED, **Alert Sent**
        (`reports/demo_live_dashboard.png`); active-state screenshot `reports/dashboard.png`.
  - [x] Offline fallback documented and tested: `docs/demo-runbook.md` fallback section;
        dry-run replay on separate DB `artifacts/fallback_demo/replay.db`
        (`--fresh --speed 0`, no network) → exit 0 in **27.1 s** with dry-run alert; all
        fallback assets verified present/non-empty (`reports/replay_demo.log`,
        `replay_demo_last.json`, `dashboard.png`, `demo_live_dashboard.png`,
        `final_results.md`, `replay_resume.log`, `scheduler_dry_run.log`); live summary
        restored afterwards so tracked evidence remains the live run.
  - [x] All M0–M14 gates ticked with evidence (verified: zero unticked gate checkboxes
        remain in this file).
  - [x] Final numbers copied into README/report summary: House 1 holdout 17/60 = 28.3% at
        0.941 FA/day, median delay 1.0 min; unseen House 2 9/60 = 15.0% at 0.791/day; unseen
        House 5 16/60 = 26.7% at 0.931/day; tune comparison, feature importance, real-flag
        review summary — all in README, `reports/final_results.md`, `reports/results.md`
        and indexed in `reports/README.md`.
  - [x] `state.md` shows **16/16 done** and next action = project complete.

---

## Phase 2 milestones (M16–M27, post-v1 improvements)

> **v1 is frozen** (tag `v1.0-frozen`, commit `d17faba`). Phase 2 must leave every frozen
> v1 file/headline unchanged. Alerts/dashboard/pipeline polish (M16–M18) changes future
> behaviour only; detection experiments (M25–M27) use a fresh v2 protocol and separate
> `reports/v2/` outputs. Keep UI minimal/light (no neon, gradients, glows).

### M16 — Dashboard insights & chart polish
**Goal:** make the frozen detector's reasoning visible and fix the visual rough edges.
- Deliverables: updated `src/energy_anomaly/dashboard.py`, `tests/test_dashboard.py`,
  `dashboard.stale_after_minutes` config, refreshed screenshots; `trigger_times` surfaced in
  the data layer (`chart["triggers"]`).
- Gates:
  - [x] **Score panel:** `build_usage_figure` now uses a 2-row `make_subplots`
        (shared x-axis, height 450): usage vs expected band on top; **Residual score** line,
        **Alert threshold** dashed line (10.0 in tests / 13.0 in frozen demo), **Recovery
        threshold** dotted line, right-edge annotations, and **Confirmation** diamond markers
        at trigger times on the bottom panel; empty/unscored and single-point windows handled
        (tested: score/trace/threshold values, trigger at 01:01 for the demo DB, annotation text)
  - [x] **Band clamp:** lower band = `(expected - spread).clip(lower=0.0)`; test proves
        expected 0.2 ± 0.5 renders lower = 0.0 (not -0.3); resolved demo screenshot
        `reports/demo_live_dashboard.png` shows the band flat at 0 instead of dipping to -2 kW
  - [x] **Header/freshness polish:** new `dashboard.stale_after_minutes: 60`; staleness =
        pipeline cursor ahead of last stored score (or cursor present with no scores) →
        `stale` block in `load_dashboard_data` (`stale`, `lag_minutes`, `reason`) rendered as
        "**Data may be stale** — …"; manual **Refresh** button (columns header) beside 30 s
        auto-refresh; UTC labels consistent. Tested: fresh lag 0.0, cursor +121 min → stale
        with lag 121.0 & reason, relaxed limit clears it, unscored cursor → stale reason
        "no scores"
  - [x] Layout/accessibility check: wide single column retained, same 8-colour light palette
        (theme/palette test passes), no custom CSS/gradients/neon, legend readable at 1280 px;
        screenshots visually inspected
  - [x] Tests updated/added: 4 new dashboard tests + Streamlit `AppTest` render with Refresh
        button click (no exceptions); full **`pytest`: 133 passed**
  - [x] Screenshots refreshed on frozen replay states: `reports/dashboard.png` (active surge:
        usage + score panel with Alert 13.0 / Recovery 6.5, confirmation diamond at 11:31,
        Refresh button) and `reports/demo_live_dashboard.png` (resolved, Alert Sent, band
        clipped at 0); `reports/replay_demo_last.json` restored to live run after building the
        active demo DB.

### M17 — Dashboard event detail & filters
**Goal:** a manager can inspect one alert end-to-end from the dashboard.
- Deliverables: updated `src/energy_anomaly/dashboard.py`, `tests/test_dashboard.py`,
  refreshed `reports/dashboard.png` & `reports/demo_live_dashboard.png`, README/report index.
- Gates:
  - [x] Event selector + detail card: `load_dashboard_data` enriches events with alert
        id/status/error/channel/created/text/chart from payload; `build_event_detail` +
        `_resolve_chart_path` show event id/state/onset/resolved/duration, Actual/Expected
        kW, × usual, Score, alert status/error/channel/created, full alert message (code
        block) and chart snapshot image (`st.image`) with fallback to `alerting.chart_dir`
        by filename; graceful captions when chart/payload missing (tested: enriched events,
        detail fields, chart resolution, missing fallback, active duration vs anchor)
  - [x] Events table filters: State selectbox (All / ACTIVE / PENDING / RESOLVED) and Window
        selectbox (All time / Last 1 day / Last 7 days / Last 30 days) driven by pure
        `filter_events(events, state, last_days, anchor, start, end)` (inclusive bounds,
        explicit range priority, validation errors) with "No events match these filters."
        empty state and "Showing X of Y events" caption; pure tests + AppTest (PENDING → 0
        rows + caption; RESOLVED → 1 row)
  - [x] Read-only preserved: `mode=ro` unchanged; no send/retry/tune controls (only hint
        caption "retried with CLI `energy-anomaly retry-alerts`"); source-scan test passes;
        AppTest + browser render show no exceptions
  - [x] Tests: 4 new dashboard tests (enriched/detail, filter state/window/range, chart
        resolution & missing fallback, AppTest filters + detail card alert text/status);
        full **`pytest`: 137 passed** (18 dashboard tests)
  - [x] README dashboard section + `reports/README.md` updated; screenshots refreshed:
        `reports/dashboard.png` (active, Dry-run alert, detail card with code text + chart
        snapshot) and `reports/demo_live_dashboard.png` (resolved, Alert: Sent, detail card);
        v1 frozen files untouched.

### M18 — Alert robustness: cooldown, retries, resolution notice
**Goal:** no alert storms from oscillating loads, recover failed deliveries, close the loop.
- Deliverables: `store.py` schema v3 (`alerts.kind`, `UNIQUE(event_id, kind)`, table-rebuild
  migration), `detector.py` cooldown + resolution notice, `alerts.py`
  (`build_resolution_payload`, `format_resolution_message`, `retry_failed_alerts`),
  `cli.py` `retry-alerts`, `pipeline.py` delivers resolution notices, dashboard join
  activation-only, config keys, tests, docs.
- Gates:
  - [x] **Cooldown:** `detector.cooldown_minutes: 10` (0 disables; negative rejected)
        wired through `EventEngine` init + `from_config`; checked only when IDLE against the
        latest RESOLVED `resolved_ts`; suppressed readings return `cooldown_suppressed`
        without PENDING/ACTIVE rows or alerts; exact boundary resolved+10 allowed (minute 3
        & 11 suppressed after resolved at 2, minute 12 pending); restart-safe via events
        table (reopen: minute 5 suppressed, minute 12 allowed); PENDING/ACTIVE unaffected;
        cooldown 0 re-arms immediately — all tested
  - [x] **Resolution notice:** `alerting.notify_resolution: false` default; when true the
        RESOLVED transition inserts one `kind='resolution'` alert row (schema v3) and
        returns its id; payload builder/formatter produce "Surge ended / Time start → end /
        Duration / Peak vs expected (× usual) / Event # | Dashboard"; no chart; idempotent
        by state machine + UNIQUE(event_id, kind) (duplicate raises IntegrityError);
        default-off path creates no second row; migration rebuilds old alerts table
        preserving id/rows/cascade (tested old id 4 → activation, new resolution id 5, FK
        cascade + foreign_key_check clean); pipeline delivers activation then resolution
        text-only via Telegram session (2 calls, both `ok=1`; "Duration: 4 min"); dashboard
        activation-only join prevents duplicate event rows (tested)
  - [x] **Retry CLI:** `retry_failed_alerts` + `energy-anomaly retry-alerts [--db]
        [--alert-id N ...] [--live]`; selects `ok=0 AND error IS NOT NULL AND error !=
        dry_run`; dry-run rows and already-sent rows untouched; respects `alerting.dry_run`
        (status `skipped_dry_run`, zero network calls, rows unchanged); live retries go
        through `deliver_alert`, update `ok/error` (sanitised), handle API errors and
        missing credentials without raising (`partial_failure`), support id filter and
        `nothing_to_retry` — mocked-session tests pass
  - [x] **Dashboard URL/port:** `alerting.dashboard_url` flows through
        `EventEngine.from_config` into both activation and resolution message texts (tested
        custom `http://localhost:8502`; old alerts keep sent URL); README + runbook note to
        update `dashboard_url` when Streamlit runs on another port
  - [x] All lifecycle/pipeline/alert/dashboard/store tests green: full **`pytest`: 150
        passed**; docs/spec §5.4/§6 + decisions D45 + README updated; v1 frozen
        reports/artifacts untouched (git status shows only code/config/tests/docs/state).
- Note: cooldown/notification changes are policy-only; existing v1 reports stay historical.

### M19 — Uncertainty statistics for reports (v1 supplementary)
**Goal:** quantify noise around the headline numbers without touching frozen v1 reports.
- Deliverables: `src/energy_anomaly/uncertainty.py`, `src/energy_anomaly/frozen_guard.py`,
  `scripts/uncertainty_report.py`, `scripts/frozen_guard.py`, `uncertainty:` config block,
  `tests/test_uncertainty.py`, `tests/test_frozen_guard.py`,
  `reports/v1_uncertainty.json`, `reports/v1_uncertainty.md`,
  `reports/v1_frozen_hashes.json`.
- Gates:
  - [x] Bootstrap CI utilities (fixed seed, 95 %, validated level/n_boot):
        `bootstrap_recall_ci` (binomial over events), `bootstrap_rate_ci` (Poisson bootstrap
        from saved total FA / calendar days), `bootstrap_median_ci` (nonparametric median
        bootstrap; empty → None, constant → point interval); unit-tested on hand-crafted
        arrays incl. edge counts 0/n and invalid inputs
  - [x] `reports/v1_uncertainty.{json,md}` computed ONLY from saved `reports/final_results.json`
        (`holdout_rescored: false`, `retuned: false`, 10,000 resamples, seed 2027, 95 % CIs):
        House 1 holdout recall **28.3 % [18.3, 40.0]**, FA/day **0.940 [0.796, 1.097]**,
        median delay 1.0 [1.0, 1.0]; unseen House 2 **15.0 % [6.7, 25.0]** / **0.791
        [0.636, 0.954]**; unseen House 5 **26.7 % [15.0, 38.3]** / **0.931 [0.783, 1.085]**;
        explicit noise note "±1–2 events is within sampling noise"; notes explain Poisson
        FA bootstrap (per-day counts not stored; holdout not re-scored) and degenerate delay CI
  - [x] Guard: `reports/v1_frozen_hashes.json` pins SHA-256 of **20** frozen v1 files (tag
        `v1.0-frozen`, commit `d17faba`, incl. final_results.*, freeze_manifest.json,
        real_flag_review.*, results.*, final_summary.png, tune/holdout manifests, model/FI/
        injection summary files); `tests/test_frozen_guard.py` verifies ok (20 checked) and
        tests tamper/missing/manifest-absence detection; frozen files byte-unchanged
  - [x] README results section + `reports/README.md` reference `v1_uncertainty.md` and
        `v1_frozen_hashes.json`; docs/spec §7 + D46 updated; full **`pytest`: 159 passed**
        (9 new tests: 6 uncertainty + 3 frozen guard)

### M20 — Operating curve & explained-vs-unexplained flag analysis
**Goal:** show the manager's recall/FA trade-off and split "false alarms" into explained
appliance use vs genuinely unexplained consumption.
- Deliverables: `reports/operating_curve.{png,md}`,
  `reports/fa_breakdown.{json,md,csv}`, classifier in evaluation/analysis code, tests.
- Gates:
  - [ ] Operating-curve figure from the saved tune-slice threshold curves in
        `reports/results.json` (recall vs FA/day for gradient_boosting + both baselines,
        frozen point marked; no holdout re-scoring); markdown notes include the key readings
  - [ ] IAM-explained classifier using House 1 appliance channels (washer dryer, washing
        machine, dishwasher, electric heater + always-on fridges): a clean flag is
        "explained" when a monitored high-power channel within ±2 min accounts for a
        meaningful share of the actual load/residual; thresholds configurable and unit-tested
        on synthetic cases
  - [ ] Applied to the existing 20-flag review context (no holdout re-run) AND to clean
        tune-slice flags (allowed slice) to report explained/unexplained counts; clearly
        label the 20-flag subset vs tune-slice population
  - [ ] Frozen v1 files untouched (guard test); README / future summary mention; `pytest` green

### M21 — Evaluation tooling speedup & parity
**Goal:** make tune evaluation fast enough for painless iteration without changing results.
- Deliverables: vectorised detector/evaluation hot paths, benchmark note, parity tests.
- Gates:
  - [ ] Benchmark before/after recorded (baseline: `scripts/evaluate.py` ~2–3 min for 3
        detectors on tune slice); target < 30 s total on this machine
  - [ ] Parity: new implementation reproduces the saved `reports/results.json` thresholds,
        detected counts, FA counts, delays and threshold curves exactly (tolerance ≤1e-9 or
        exact) on the tune slice; run into a temp output dir so tracked v1 reports stay
        byte-identical
  - [ ] All existing tests (including hand-crafted `evaluate_triggers` cases) still pass;
        new performance/parity test added
  - [ ] No change to `pipeline.py` detection semantics; note speedup in state/README dev notes

### M22 — CI, licence & repo metadata
**Goal:** professional repo signals and automated test safety net.
- Deliverables: `.github/workflows/ci.yml`, `LICENSE`, README badge/licence section.
- Gates:
  - [ ] CI workflow: Python matrix (3.11 + 3.15, or nearest available), install pinned
        `requirements.txt` + `pip install -e . --no-deps`, run `pytest`; offline (tracked
        data only), no secrets, never invokes `freeze_model`/`evaluate_final`/live Telegram
  - [ ] Workflow YAML validated locally (parse) and the same commands verified green locally
        (clean venv evidence)
  - [ ] `LICENSE` committed (MIT recommended — confirm choice with user first) and README
        distinguishes code licence from REFIT data CC BY 4.0
  - [ ] README badges (CI, Python) + repo metadata; `pytest` green; commit pushed

### M23 — One-command reproduce & model fingerprint
**Goal:** make "clone → reproduce" one safe command and make model identity environment-robust.
- Deliverables: `scripts/reproduce_all.py`, canonical fingerprint support, README section,
  tests.
- Gates:
  - [ ] `scripts/reproduce_all.py` runs fit_profile → inject → train_gbm → evaluate →
        freeze_model in order; never calls `evaluate_final`; refuses to overwrite an existing
        freeze manifest/v1 state unless an explicit `--workdir`/temp path is used; smoke
        tested with a temp config/workdir
  - [ ] Canonical fingerprint = hash of model predictions on a fixed tracked probe window,
        stored in training meta; unit tests prove identical across two trainings/runs and
        independent of pickle bytes; documented for future v2 freeze (v1 manifest stays
        byte-unchanged, fingerprint not retro-fitted)
  - [ ] README reproducibility section updated (fresh clone steps, runtimes, expected
        stopping point before final eval, warnings about v1 guard); `pytest` green
  - [ ] v1 frozen files untouched (guard test)

### M24 — Final one-page report & docs polish
**Goal:** single one-page summary tying v1 results, uncertainty, trade-off and limits together.
- Deliverables: `reports/summary.md`, updated `reports/README.md`, README links, runbook
  updates for M16–M18 changes.
- Gates:
  - [ ] `reports/summary.md`: problem, method, frozen results table + CIs (M19), operating
        curve (M20), explained-vs-unexplained FA breakdown, limitations/data card, figure
        references, reproduction commands; consistent with frozen v1 numbers
  - [ ] `reports/README.md` index includes M16–M24 artifacts; README links summary + updated
        dashboard/demo notes; docs/demo-runbook updated for cooldown/retry/UI changes
  - [ ] Link/exists check script or test confirms every path referenced in summary/README
        index exists; frozen v1 file hash guard test passes
  - [ ] Optional only if user confirms: docs published to a separate branch/wiki (default:
        remain local-only per D36); `pytest` green; commit pushed

### M25 — v2 validation protocol & manifests (v1 holdout untouched)
**Goal:** a defensible, pre-registered way to test detection improvements without reusing
the spent v1 holdout.
- Deliverables: `docs/spec-v2.md` (local), decisions entry, v2 config (`config_v2.yaml` or
  `v2:` block), v2 injection manifests under `reports/v2/`, baseline reference results.
- Gates:
  - [ ] Pre-registered protocol documented: validation windows/homes (e.g. rolling-origin
        blocks inside fit+tune plus leave-one-home-out across Houses 1/2/5; v1 holdout period
        excluded from v2 tuning) + explicit success criteria for adopting v2
        (recommended: ≥ +5 events recall at same ≤1 FA/day budget on ≥2 windows/homes with
        no FA/day regression and no loss on unseen homes)
  - [ ] Fresh v2 injections (new seed, default 2027; ≥60 events per evaluation window)
        generated via `injection.py` with v2 config/paths; guards verify v1 manifests,
        frozen reports and tag unchanged (hash guard test)
  - [ ] v1 frozen model re-scored as reference under the v2 protocol → baseline table
        `reports/v2/protocol_baseline.{json,md}` (this does not alter v1 holdout results;
        it only reads data allowed by the v2 protocol)
  - [ ] v2 artifact/output paths clearly separate (`reports/v2/…`, `artifacts/v2/…`,
        model version `hist-gbm-v2` etc.); `pytest` green

### M26 — v2 detection experiments
**Goal:** test the concrete hypotheses for lifting recall at the same alert budget.
- Deliverables: experiment scripts/notes under `reports/v2/experiments.{json,md}`, reusable
  code in `model.py` / `detector.py` / new `v2` modules as appropriate, tests.
- Gates:
  - [ ] Exp 1 — score/persistence variants (e.g. score smoothing / max-over-last-K confirmation,
        spread variants) evaluated on the v2 protocol with all metrics logged
  - [ ] Exp 2 — expected-usage upgrades: extra features (lag_1440, time-of-day profile,
        longer rolling windows), alternative learners (LightGBM/XGBoost/quantile HGB),
        GBM+rolling-zscore blend/confirmation stage; fixed seeds and reproducible commands
  - [ ] Exp 3 (optional if time) — supervised confirmation/triage model trained on
        synthetic/tune events with cross-window validation
  - [ ] Results table (recall, FA/day, delay per window/home + tier breakdown) and error
        analysis in `reports/v2/`; overfitting/seed-variance check across ≥2 seeds
  - [ ] v1 frozen files untouched (guard test); no v1 holdout tuning; `pytest` green

### M27 — v2 verdict, conditional freeze & report
**Goal:** decide v2 vs v1 honestly; only promote a clear winner under the pre-registered rule.
- Deliverables: verdict write-up, conditional v2 freeze manifest/tag + single final v2
  evaluation under `reports/v2/`, updated README/state, or negative-result report.
- Gates:
  - [ ] Best v2 candidate compared against v1 baseline on the v2 protocol using the M25
        success criteria; decision recorded (adopt v2 / keep v1) before any new final holdout
        scoring
  - [ ] If adopt: train final v2 model + thresholds, freeze in `reports/v2/freeze_manifest_v2
        .json`, annotated tag `v2.0-frozen`; single final v2 evaluation; reports under
        `reports/v2/`; v1 manifest/tag/reports untouched
  - [ ] If not adopt: negative-result write-up with numbers and reasons; v1 remains main;
        no freeze/tag changes
  - [ ] README + report summary + state updated with the outcome; `pytest` green; commit &
        push (and tag if adopted)

---

## Open blockers & external prerequisites

| # | Item | Needed for | Status |
|---|---|---|---|
| B1 | Network access to REFIT data (or approved mirror) | M1 | **resolved 2026-12-31** — Zenodo record 5063428 reachable; only Houses 1–5, 11 hosted there; chose 1 (primary), 2, 5 (holdout); 3/11 avoided (solar generation on aggregate) |
| B2 | Telegram bot token + chat ID (BotFather) | M7 live test | **resolved 2026-12-31** — user filled `.env` (gitignored); live test sent, message_id 3, `sendPhoto`, DB `ok=1` |
| B3 | Python 3.11+ environment with venv | M0 | **resolved 2026-12-31** — Python 3.15.3, `.venv/` created, all deps installed |
| B4 | Confirmation that primary home has ≥ 12 months usable aggregate coverage | M1 | **resolved 2026-12-31** — House 1: 804,702 valid minutes (~559 days, 87.46 % coverage); fit slice 368.7 valid days |
| P1 | Code licence choice for `LICENSE` (M22) | M22 | **resolved 2027-01-01 — user confirmed MIT licence** (D44) |
| P2 | Optional docs publishing (separate branch/wiki) | M24 | **resolved 2027-01-01 — user confirmed keep `docs/` local-only** (D44) |
| P3 | v2 adoption success criterion sign-off (M25) | M25 | **resolved 2027-01-01 — user accepted**: ≥ +5 events recall at same ≤1 FA/day budget on ≥2 windows/homes, no FA/day or unseen-home regression (D44) |

Resolve blockers here as they clear, with date + how. Never ask for Telegram credentials before M7.

---

## Progress log (append-only, newest last)

| Date | Milestone | What changed | Evidence |
|---|---|---|---|
| 2026-12-31 | M0 | Spec, decisions, state, README, AGENTS created; `state.md` made the entry point | `state.md`, `docs/spec.md`, `docs/decisions.md` |
| 2026-12-31 | M0 | Scaffold: `pyproject.toml`, pinned `requirements.txt`, `src/energy_anomaly` (CLI + config), `config.yaml`, `.env.example`, `.gitignore` rules, smoke tests; venv installed on Python 3.15.3 | `pytest` → 3 passed; `energy-anomaly --help` exit 0; `requirements.txt` |
| 2026-12-31 | M1 | Downloaded + MD5-verified REFIT Houses 1, 2, 5 from Zenodo (`scripts/fetch_refit.py`), saved upstream readme; chose primary 1 / holdout 2,5; wrote data card (units, coverage, appliance map, split) | MD5s match Zenodo; `docs/data-card.md`; `data/refit_1min/MANIFEST.json` |
| 2026-12-31 | M2 | Implemented `data.py` (1-min mean kW, strict grid, gap policy, DQ stats) + build script; built tracked parquet `house{1,2,5}_1min.parquet` (8.3/7.0/10.4 MB) + dq json + manifest; fixed long-gap interpolation bug; added `tests/test_data.py`; set chronological split in config (fit→2014-12-01, tune→2015-02-01, holdout after) | `pytest`: 8 passed; parquet files in `data/refit_1min/`; `docs/data-card.md` |
| 2026-12-31 | — | Docs taken out of git (D36): `docs/` untracked + gitignored, kept local on disk; commit style switched to plain human-sounding messages (D37); README/AGENTS updated | `git rm -r --cached docs`; `.gitignore` |
| 2026-12-31 | M3 | Added SQLite store (`store.py`): readings/scores/events/alerts/meta/dq_summary schema, integrity constraints (one open event, one alert per event), idempotent parquet ingest, DQ upsert, meta helpers; CLI `init-db` + `ingest`; built `data/energy.db` (gitignored) with 804,702 rows | `pytest`: 18 passed; `energy-anomaly ingest` twice → 804,702 inserted then 0; `tests/test_store.py` |
| 2026-12-31 | M4 | Added causal features (`make_features`: calendar, lags, shifted rolling mean/std), `scorable_mask` cold-start rule, `SeasonalProfile` (median + fallback spread chain, thin-slot pooling, JSON artifact), `scripts/fit_profile.py`; added `profile:` config; fitted on fit slice (527,743 valid rows, 192/192 direct slots) and generated sanity week plot | `pytest`: 32 passed (14 new in `tests/test_features.py`); `artifacts/seasonal_profile.json`; `reports/profile_fit_summary.json`; `reports/profile_fit_week.png` |
| 2026-12-31 | M5 | Added `detector.py` (normalised residual score, persistence triggers, trigger/event matching, threshold grid search), `store.upsert_scores`, `scripts/tune_threshold.py`, detector/store tests; tuned provisional threshold on tune slice with 60 parametric spikes; saved thresholds + evidence in SQLite meta, scores for 87,695 tune-slice minutes, tuning report + curve plot | `pytest`: 48 passed; `meta.detector.alert_threshold=83.49`, `recovery=41.7433`, recall 10/60, 0.984 FA/day (budget met); `reports/threshold_tuning.json/.png` |
| 2026-12-31 | M6 | Added `EventEngine` (PENDING/ACTIVE/RESOLVED state machine with hits, hysteresis, one alert/event, restart-safe `last_processed_ts` guard), `alerts.py` (payload, text formatter, chart snapshot), schema v2 (`events.hits` + migration), alerting config, lifecycle tests; smoke-ran 3 tune days through the engine | `pytest`: 59 passed; smoke: 2 events + 2 alerts + charts for 2015-01-05→08; `tests/test_lifecycle.py` |
| 2026-12-31 | M7 | Added Telegram delivery: `send_telegram_alert` (sendPhoto + caption / sendMessage fallback, retries, token redaction), `deliver_alert` (dry-run default, already-sent guard, `alerts.ok/error` updates, never raises), `alerting.telegram` config, `scripts/send_test_alert.py`, 14 tests; user filled `.env`; ran dry-run then live send test | `pytest`: 73 passed; live test → `sent`, `sendPhoto`, message_id 3, attempts 1, DB ok=1; dry-run logged payload |
| 2026-12-31 | M8 | Added `pipeline.py` (Pipeline.run_once, Live/Replay/Fixed clocks, expected-model loader, `prepare_replay_db`, crash-safe pending-alert recovery before cursor advance), `scripts/replay_demo.py`, `scripts/scheduler.py` (APScheduler; fixed per-tick thread-local SQLite connection), CLI `run-once`, `pipeline:`/`replay:` config, 10 pipeline tests; dry-run now marks `error='dry_run (not sent)'`; ran real replay + scheduler + resume evidence | `pytest`: 83 passed; real replay 09:43→09:50: 1 event + 1 dry-run alert at 09:47; scheduler 8 ticks log; resume run delivered alert after re-run; `reports/replay_demo.log`, `reports/scheduler_dry_run.log`, `reports/replay_resume.log` |
| 2027-01-01 | M9 | Added read-only Streamlit dashboard (`dashboard.py`: ro SQLite loader, Plotly actual/expected band + event markers + gap bands, 10-col events/alerts table, DQ metrics, `st.fragment` auto-refresh), light minimal `.streamlit/config.toml`, `dashboard.chart_hours` config, 10 dashboard tests; demo replay to ACTIVE state at 09:47 and rendered screenshot via system Chrome/Playwright + AppTest | `pytest`: 93 passed; `reports/dashboard.png` (Surge active, Event #1 10.36 kW vs 0.23 kW, Alert Dry-run, 87.5% coverage); read-only + no-sending tests pass |
| 2027-01-01 | M10 | Added `injection.py` (real appliance-episode extraction → 12,334-episode pool, tier-stratified selection in tune/holdout, fit-slice guard, apply, manifest round-trip, artifacts writer), `scripts/inject.py`, `injection:` config, 10 tests; fixed inclusive duration tiers and forward-window baseline check caught by tests; generated 60-event manifests + CSVs + summary + sanity plot | `pytest`: 103 passed; `reports/injections/` (tune/holdout manifests 60 events each, all 9 tier cells 6–7); `reports/injection_sanity.png` |
| 2027-01-01 | M11 | Added `evaluation.py` (split/guard, metrics_from_triggers, rolling z-score baseline, profile scoring, tune evaluation orchestration, DB meta update, reports writer + comparison plot), `scripts/evaluate.py`, `baselines.rolling`/`evaluation.results_*` config, 11 tests; ran tune evaluation on real 60-event manifest (holdout NOT touched): main profile T=310.45 0/60 recall 0 FA/day, rolling z-score T=15.50 8/60 (13.3%) 0.903 FA/day, profile baseline identical; updated DB meta & wrote results files | `pytest`: 114 passed; `reports/results.{json,csv,md}`, `reports/baseline_comparison.png`; meta `detector.provisional=False`, `evaluation.holdout_used=False`, `tuned_slice=tune` |
| 2027-01-01 | M12 | Added `model.py` (HistGradientBoosting expected usage on fit slice only, 85/15 train/calibration, robust spread = max(slot spread, trailing 60-min std), joblib artifact + meta), `scripts/train_gbm.py`, `model:` config + pipeline.model=gradient_boosting, pipeline history-aware GBM branch, evaluation GBM comparison + expected-quality + feature importance + FI reports, 8 model tests; trained `hist-gbm-v1` (440,661 train / 87,082 calib rows); tune results: GBM 9/60 (15.0%) @0.968 FA/day vs rolling 8/60 (13.3%) @0.903 and profile 0/60; GBM kept as main (narrow win, D39); DB meta & reports updated; verified replay demo old window no longer alerts (demo note) | `pytest`: 122 passed; `reports/results.*`, `reports/feature_importance.{csv,png}`, `reports/model_training.json`, `reports/baseline_comparison.png`; meta thresholds 13.0/6.5, model.version=hist-gbm-v1 |
| 2027-01-01 | M13 (freeze) | Added `final_eval.py`, `scripts/freeze_model.py`, `scripts/evaluate_final.py`, `freeze:` config, 7 tests; froze hist-gbm-v1 artifact (sha256 b377c12a…) + thresholds 13.0/6.5 in manifest + meta; committed `d17faba`, tagged & pushed `v1.0-frozen` BEFORE any holdout scoring | `pytest`: 129 passed; `reports/freeze_manifest.json`; meta `freeze.frozen=True`, `evaluation.holdout_evaluated=False` |
| 2027-01-01 | M13 (final) | Single frozen evaluation run (verified freeze, guard held): House 1 holdout 17/60 (28.3%) @0.941 FA/day, delay 1.0 min; unseen House 2 9/60 (15.0%) @0.791/day; unseen House 5 16/60 (26.7%) @0.931/day; 20/152 clean holdout flags hand-reviewed (5 monitored appliance, 5 shower-like ~10 kW, 10 unmonitored 2–4 kW, 0 artefacts); final results, unseen manifests & review files written; no retuning after freeze | `reports/final_results.{json,csv,md}`, `reports/final_summary.png`, `reports/real_flag_review.{csv,md,json}`, `reports/injections/unseen_house{2,5}_manifest.json`; meta `evaluation.holdout_evaluated=True` (09:51:50Z) |
| 2027-01-01 | M14 | Rewrote README as self-contained guide (results, quick start, reproduce sequence, replay demo, dashboard, repo layout, data & limitations, attribution); created `reports/README.md` index; fixed `requirements.txt` (removed self-referential git editable line caught by clean-venv install); changed default replay window to 2015-02-12 11:27–11:36 (D41) and reran replay demo (10.31 kW vs 0.25 kW, alert 11:31, dry-run); refreshed dashboard screenshot; added `docs/spec.md` §11a deviations + D41/D42; clean temp venv pytest 129 passed; tracked-file/token hygiene scan clean | Clean venv `pytest`: 129 passed; `reports/replay_demo.log`, `reports/replay_demo_last.json`, `reports/dashboard.png` refreshed; requirements.txt fixed |
| 2027-01-01 | M15 | Final timed live demo rehearsal (76.4 s, exit 0): `replay_demo.py --fresh --live --speed 30` → pending 11:30, **live Telegram alert 11:31 (message_id=4, sendPhoto, ok=1; 10.31 kW vs 0.25 kW, 41.3×)**, active 11:32, resolved 11:33; dashboard on live replay DB captured (Event #1 RESOLVED, Alert Sent → `reports/demo_live_dashboard.png`); offline dry-run fallback tested (27.1 s, exit 0, no network) with all fallback assets verified; wrote local `docs/demo-runbook.md`; README/reports index updated; all gates verified ticked; state closed at 16/16 | `reports/replay_demo.log`, `reports/replay_demo_last.json` (delivery_mode live, alert ok=1), `reports/demo_live_dashboard.png`, `reports/dashboard.png`, `reports/final_results.md`; 93 checked gates, 0 unticked |
| 2027-01-01 | Phase 2 | User approved all improvement tracks; added Phase 2 milestones **M16–M27** (0/12 todo) with priority order: UX/alert robustness (M16–M18) → evaluation credibility & speed (M19–M21) → CI/licence/reproducibility/report (M22–M24) → v2 detection under fresh protocol (M25–M27); added immutability rule for v1.0-frozen outputs (D43) and open questions P1–P3 | `state.md` (Phase 2 section + table + blockers), `docs/decisions.md` D43; no code/data changed yet |
| 2027-01-01 | Phase 2 / M16 | Confirmed P1 MIT, P2 docs local, P3 criteria (D44). Dashboard polish: score panel (residual score + alert 13.0/recovery 6.5 lines + confirmation diamonds), expected band clipped ≥0, `dashboard.stale_after_minutes=60` stale detection + "Data may be stale" message, Refresh button, caption wording; 4 new tests incl. Streamlit AppTest; refreshed active & resolved screenshots; v1 frozen files untouched | `pytest`: 133 passed; `reports/dashboard.png`, `reports/demo_live_dashboard.png` refreshed; `src/energy_anomaly/dashboard.py`, `config.yaml` |
| 2027-01-01 | Phase 2 / M17 | Dashboard event detail & filters: enriched events with alert payload fields; `filter_events` (state + window/explicit range), `build_event_detail` + chart resolution fallback; State/Window/Inspect-event selectboxes, "Showing X of Y events" caption, detail metrics/status/alert text/chart snapshot; 4 new tests incl. AppTest filter switching & detail card; refreshed both screenshots; README + reports index updated; v1 frozen files untouched | `pytest`: 137 passed (18 dashboard tests); `reports/dashboard.png`, `reports/demo_live_dashboard.png` show filters + detail card with chart; no read-only violations |
| 2027-01-01 | Phase 2 / M18 | Alert robustness: schema v3 `alerts.kind` + `UNIQUE(event_id, kind)` with table-rebuild migration; EventEngine `cooldown_minutes=10` (suppressed within 10 min after RESOLVED, restart-safe, boundary tested) and `notify_resolution` (default off; one text-only "Surge ended" alert row; pipeline delivers both kinds; dashboard joins activation only); `retry_failed_alerts` + `energy-anomaly retry-alerts` (real failures only, respects dry_run, never raises, id filter); config keys `detector.cooldown_minutes`, `alerting.notify_resolution`; dashboard_url flow tested; 13 new/updated tests; docs/spec/decisions D45/README updated; v1 frozen files untouched | `pytest`: 150 passed; CLI `retry-alerts --help` OK; new lifecycle/alerts/pipeline/store/dashboard tests pass |
| 2027-01-01 | Phase 2 / M19 | Uncertainty report + frozen guard: `uncertainty.py` bootstrap CIs (binomial recall, Poisson FA/day, nonparametric median delay), `frozen_guard.py` SHA-256 manifest of 20 v1 frozen files (tag v1.0-frozen/commit d17faba), scripts + 9 tests; generated `reports/v1_uncertainty.{json,md}` from saved frozen results only (House1 28.3% [18.3,40.0] @0.940 [0.796,1.097]; House2 15.0% [6.7,25.0] @0.791 [0.636,0.954]; House5 26.7% [15.0,38.3] @0.931 [0.783,1.085]; delay 1.0 [1.0,1.0]); README/reports index/spec/D46 updated; v1 files byte-unchanged (20 hashes verified) | `pytest`: 159 passed; `scripts/frozen_guard.py` ok 20 checked; `reports/v1_uncertainty.*`, `reports/v1_frozen_hashes.json` |

---

## File map

| Path | Purpose |
|---|---|
| `state.md` | **Read first.** Status, milestones, gates, blockers, log (tracked) |
| `AGENTS.md` | Short agent instruction stub pointing here (tracked) |
| `docs/` | **Local-only, gitignored** (user request 2026-12-31 — never commit): `docs/spec.md` (full spec), `docs/decisions.md` (locked decisions D01–D35), `docs/data-card.md` (REFIT facts), `docs/demo-runbook.md` (created in M15) |
| `config.yaml` | Thresholds, paths, splits (created in M0) |
| `src/energy_anomaly/` | Package source |
| `scripts/` | One-shot tools: fetch/inject/evaluate/replay |
| `tests/` | Unit + integration tests |
| `reports/` | Generated tables, figures, DQ report (small files only) |
| `data/` | Gitignored raw/interim data + SQLite DB |
