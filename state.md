# Project State — READ THIS FIRST

> Entry point for every human and agent working in this repo. Read this file completely
> before touching anything else, then read `docs/spec.md` and `docs/decisions.md`.
> This file is the single source of truth for **how much is done and what is left**.

- **Last updated:** 2026-12-31
- **Current milestone:** M1 — REFIT data acquisition & home selection
- **Overall progress:** 1 / 16 milestones done (M0 done; M1 in progress: Houses 1/2/5 downloading to `data/raw/refit/`)
- **Next action:** verify MD5s and coverage, write `docs/data-card.md` + `data/raw/MANIFEST.md`, then M2 (resample to tracked 1-min parquet)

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
| M1 | REFIT data acquisition & home selection | M0 | `in_progress` |
| M2 | Cleaning, 1-min resampling & data-quality report | M1 | `todo` |
| M3 | SQLite store, schema & idempotent ingestion | M2 | `todo` |
| M4 | Features & seasonal-profile baseline | M3 | `todo` |
| M5 | Residual scoring & threshold selection | M4 | `todo` |
| M6 | Event lifecycle (persistence, dedup, re-arm) & alert payload | M5 | `todo` |
| M7 | Telegram delivery with chart snapshot & dry-run mode | M6 | `todo` |
| M8 | Minute pipeline, scheduler & accelerated replay clock | M7 | `todo` |
| M9 | Minimal Streamlit dashboard | M8 (needs M3) | `todo` |
| M10 | Anomaly injection engine (real appliance-profile replay) | M2, M3 | `todo` |
| M11 | Evaluation harness: split protocol, metrics & baselines | M5, M10 | `todo` |
| M12 | Gradient-boosted expected-usage model & comparison | M11 | `todo` |
| M13 | Threshold freeze, final holdout & unseen homes | M12 | `todo` |
| M14 | Test suite, README, reproducibility & report pack | M13 | `todo` |
| M15 | Demo rehearsal & final acceptance | M14 | `todo` |

Parallel note: after M3, a second agent can run M10 → M11 → M12 alongside M6 → M9,
provided both branches merge back before M13. Keep file ownership disjoint.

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
- Deliverables: download/fetch script or documented manual steps, `data/raw/refit/` files,
  `data/raw/MANIFEST.md` (source URLs, download date, checksums, home IDs), data card
  `docs/data-card.md` (homes, date ranges, channels, sampling, units found, missingness).
- Gates:
  - [ ] Aggregate + per-appliance CSVs present for the chosen homes; checksums recorded
  - [ ] Units verified from the files themselves (W vs Wh vs kWh) and documented
  - [ ] Primary home (cleanest coverage) + 2 holdout homes chosen and justified
  - [ ] ≥ 12 months of usable aggregate data for the primary home, or gap documented
  - [ ] Nothing under `data/raw/` is tracked by git
- Blocker to watch: REFIT download blocked by network → use documented mirror (UK-DALE
  fallback only with a logged decision), do not silently switch datasets.

### M2 — Cleaning, 1-min resampling & data-quality report
**Goal:** deterministic clean series on a strict 1-min grid for aggregate + appliance channels.
- Deliverables: `data.py` loaders, interim files under `data/interim/`, DQ report
  (`reports/data_quality.*`), tests for gap handling.
- Gates:
  - [ ] Output resampled to 1-min mean power in kW (unit conversion documented)
  - [ ] DST/timezone and duplicate timestamps handled explicitly
  - [ ] Gaps ≤ 5 min interpolated + flagged; gaps > 5 min left missing and never scored
  - [ ] Gap stats reported: count, longest gap, % coverage per channel
  - [ ] Re-running the pipeline reproduces byte-identical output (fixed seed, sorted index)
  - [ ] Unit tests for gaps, duplicates, unit conversion pass

### M3 — SQLite store, schema & idempotent ingestion
**Goal:** one SQLite DB holds readings, scores, events, alerts, meta.
- Deliverables: schema creation/migration script, `store.py`, ingestion command, store tests.
- Gates:
  - [ ] Tables for `readings`, `scores`, `events`, `alerts`, `meta` (+ DQ summary) created
  - [ ] Ingesting the same file twice creates no duplicate rows
  - [ ] Pipeline resume after restart works (missing timestamps are picked up, no re-send)
  - [ ] DB path configurable; DB file gitignored
  - [ ] Tests for idempotency and resume pass

### M4 — Features & seasonal-profile baseline
**Goal:** calendar/lag features and a robust time-of-day × weekday expected-usage profile.
- Deliverables: `features.py`, profile fit/predict functions, saved profile artifact,
  leakage tests.
- Gates:
  - [ ] Slot definition documented (e.g. 15-min time bucket × weekday/weekend grouping)
  - [ ] Robust location/spread (median + MAD/IQR) per slot, fitted on fit-slice only
  - [ ] Zero/near-zero spread slots handled explicitly (fallback scale rule)
  - [ ] Cold-start rule defined (minimum history before scoring; warm-up skipped)
  - [ ] Test proves no future data leaks into a timestamp's features/profile
  - [ ] Sanity plot of actual vs expected on a fit-week saved to `reports/`

### M5 — Residual scoring & threshold selection
**Goal:** normalized residual score and a threshold that spends the ≤1 false alarm/day budget.
- Deliverables: `detector.py` scoring function, threshold tuning script, chosen threshold
  + date written to `meta`, initial scoring results.
- Gates:
  - [ ] `score = (actual − expected) / slot_spread`; negative scores never alert
  - [ ] Threshold selected on the tune slice as the best event recall with false alarms ≤ 1/day
  - [ ] If budget is unreachable, the closest achievable point and its FA/day are documented
  - [ ] Score/threshold unit tests (hand-computed cases, zero-spread, missing reading) pass
  - [ ] Threshold + tuning evidence stored in `meta`/`reports/`

### M6 — Event lifecycle & alert payload
**Goal:** glitch suppression, exactly one alert per event, clean re-arm, explanatory payload.
- Deliverables: event state machine in `detector.py`/`alerts.py`, payload builder +
  chart-snapshot generator, lifecycle tests.
- Gates:
  - [ ] Single anomalous reading → no alert; 2 consecutive → one ACTIVE event + alert
  - [ ] Continued anomaly sends no further alerts; recovery re-arms; a later surge alerts again
  - [ ] Hysteresis: recovery requires score < recovery threshold (lower than alert threshold)
  - [ ] Payload contains: timestamp, actual vs expected kW, ×-usual multiplier, duration,
        one-line advice, link/placeholder to dashboard, chart PNG path
  - [ ] Event state persists in SQLite and survives process restart
  - [ ] All lifecycle tests pass

### M7 — Telegram delivery with chart snapshot & dry-run mode
**Goal:** real Telegram alerts when credentials exist; safe logged dry-run otherwise.
- Deliverables: `alerts.py` sender, retry/error logging, `.env` usage, manual test evidence.
- Gates:
  - [ ] Message + chart photo delivered through the Bot API (mocked test passes)
  - [ ] Live test evidence recorded in progress log (message sent with a test token) — or
        explicitly marked "pending credentials" as an open blocker, not silently skipped
  - [ ] Missing/failed Telegram never crashes the pipeline; failure logged in `alerts`
  - [ ] Dry-run mode prints/logs the exact payload without sending
  - [ ] No token/chat-id in code, logs, or git history

### M8 — Minute pipeline, scheduler & accelerated replay clock
**Goal:** one command scores each new minute; the same path runs live or in replay.
- Deliverables: `pipeline.py` (`run_once`), `scripts/replay_demo.py`, scheduler entry
  (APScheduler or documented cron/Task Scheduler command), clock abstraction.
- Gates:
  - [ ] `run_once` is idempotent per timestamp and safe to run every minute
  - [ ] Replay of N minutes reproduces offline scores exactly (same code path, injected clock)
  - [ ] Replay reaches a seeded surge and triggers the M7 alert path (dry-run acceptable)
  - [ ] Scheduler dry-run evidence captured (one run, log excerpt)
  - [ ] Killing mid-replay and restarting resumes without duplicates or lost alerts

### M9 — Minimal Streamlit dashboard
**Goal:** a calm, minimal light-theme dashboard fed only from SQLite.
- Deliverables: `dashboard.py`, `.streamlit/config.toml` (light theme), screenshot in `reports/`.
- Gates:
  - [ ] Shows: actual vs expected band, flagged points, event/alert table with status,
        data-quality summary; refresh reflects new DB rows
  - [ ] Style checklist: light neutral background, dark grey text, one muted accent,
        restrained red for anomalies, no neon/gradients/glows, system sans-serif
  - [ ] Works from a demo DB with at least one seeded event; screenshot saved
  - [ ] No alert-sending logic in the dashboard; it only reads

### M10 — Anomaly injection engine (real appliance-profile replay)
**Goal:** realistic labelled spikes for evaluation, never touching training data.
- Deliverables: `scripts/inject.py` / `evaluation` module, injection manifests (JSON/CSV)
  for tune and holdout slices, sanity plots in `reports/`.
- Gates:
  - [ ] Real high-power appliance episodes (kettle/shower/heater/etc.) extracted from REFIT
        per-appliance channels and resampled to 1-min kW
  - [ ] Episodes added to aggregate at contextually unusual timestamps, preserving units
  - [ ] Tiers cover small/medium/large magnitudes and short/medium/long durations
  - [ ] Manifests record onset, end, source appliance, added kW, slice; fixed seed
  - [ ] Injection is impossible on the fit slice (guard + test)
  - [ ] Target volume set and met (default ≥ 50 events per slice) or justified in spec

### M11 — Evaluation harness: split protocol, metrics & baselines
**Goal:** frozen, reproducible numbers: event recall, false alarms/day, detection delay.
- Deliverables: `scripts/evaluate.py`, baseline implementations (rolling z-score,
  seasonal-profile-only), results table in `reports/results.*`.
- Gates:
  - [ ] Chronological split defined in config (fit / tune / holdout) and enforced in code
  - [ ] Event is "detected" if a confirmed alert occurs within 5 min of onset and overlaps it
  - [ ] False alarm = ACTIVE alert overlapping no injected event; reported per day
  - [ ] Metrics unit-tested on hand-crafted cases (miss, late, false alarm, long event)
  - [ ] Both baselines tuned to the same ≤ 1 FA/day budget as the main detector
  - [ ] Holdout slice is untouched by tuning (verified by config/notes)

### M12 — Gradient-boosted expected-usage model & comparison
**Goal:** HistGradientBoosting (or LightGBM) expected-usage model vs the baselines.
- Deliverables: `model.py` train/predict, model artifact + version, comparison table,
  feature-importance/short error analysis.
- Gates:
  - [ ] Trained on fit slice with calendar + lag/rolling features only (leakage test passes)
  - [ ] Scored on tune slice with threshold tuned to the same budget
  - [ ] Beats or matches both baselines on event recall at equal FA/day; decision either way
        is documented (keep simpler model if GBM does not clearly win)
  - [ ] Training reproducible (seed, pinned env); artifact version stored in `meta`
  - [ ] Results table + feature importance saved to `reports/`

### M13 — Threshold freeze, final holdout & unseen homes
**Goal:** the reportable headline result, produced without holdout peeking.
- Deliverables: final results table + figures, real-flag review notes, extra-home results.
- Gates:
  - [ ] Threshold(s) frozen and tagged before the first holdout run; recorded in `meta`
  - [ ] Single final holdout evaluation run; no re-tuning afterwards (attested in log)
  - [ ] Headline numbers written: event recall, FA/day, median delay (± spread)
  - [ ] Frozen model scored on 2 unseen REFIT homes; per-home recall/FA/day reported
  - [ ] ≥ 20 real (non-injected) flags hand-inspected; notes on plausibility recorded

### M14 — Test suite, README, reproducibility & report pack
**Goal:** a stranger can clone, install, run, and trust the repo.
- Deliverables: full test suite, final README (install → fetch data → train → evaluate →
  demo), pinned requirements, report tables/figures.
- Gates:
  - [ ] `pytest` green from a clean venv following only the README
  - [ ] End-to-end replay demo runs from the README on a clean DB
  - [ ] No data/DB/secret/artifact files tracked; DQ stats and limitations documented
  - [ ] `docs/spec.md` matches what was actually built, or deviations are logged in decisions
  - [ ] Final results bundle present under `reports/`

### M15 — Demo rehearsal & final acceptance
**Goal:** a timed, reliable demo and a closing state of this file.
- Deliverables: demo runbook (`docs/demo-runbook.md`), fallback plan, final state update.
- Gates:
  - [ ] Timed end-to-end run (< 10 min): replay → surge → Telegram received → dashboard updates
  - [ ] Offline fallback (saved replay output/screenshots) documented and tested
  - [ ] All M0–M14 gates ticked with evidence
  - [ ] Final numbers copied into README/report summary
  - [ ] `state.md` shows 16/16 done and next action = project complete

---

## Open blockers & external prerequisites

| # | Item | Needed for | Status |
|---|---|---|---|
| B1 | Network access to REFIT data (or approved mirror) | M1 | **resolved 2026-12-31** — Zenodo record 5063428 reachable; only Houses 1–5, 11 hosted there; chose 1 (primary), 2, 5 (holdout); 3/11 avoided (solar generation on aggregate) |
| B2 | Telegram bot token + chat ID (BotFather) | M7 live test | **deferred by user (2026-12-31): will provide when asked; ask at start of M7, use dry-run until then** |
| B3 | Python 3.11+ environment with venv | M0 | **resolved 2026-12-31** — Python 3.15.3, `.venv/` created, all deps installed |
| B4 | Confirmation that primary home has ≥ 12 months usable aggregate coverage | M1 | open — verify from downloaded CSVs |

Resolve blockers here as they clear, with date + how. Never ask for Telegram credentials before M7.

---

## Progress log (append-only, newest last)

| Date | Milestone | What changed | Evidence |
|---|---|---|---|
| 2026-12-31 | M0 | Spec, decisions, state, README, AGENTS created; `state.md` made the entry point | `state.md`, `docs/spec.md`, `docs/decisions.md` |
| 2026-12-31 | M0 | Scaffold: `pyproject.toml`, pinned `requirements.txt`, `src/energy_anomaly` (CLI + config), `config.yaml`, `.env.example`, `.gitignore` rules, smoke tests; venv installed on Python 3.15.3 | `pytest` → 3 passed; `energy-anomaly --help` exit 0; `requirements.txt` |
| 2026-12-31 | M1 | Started REFIT download from Zenodo (record 5063428): House 1 complete (400,840,083 B), Houses 2 & 5 in progress → `data/raw/refit/`; `CLEAN_READ_ME_081116.txt` saved | `data/raw/refit/` (gitignored) |

---

## File map

| Path | Purpose |
|---|---|
| `state.md` | **Read first.** Status, milestones, gates, blockers, log |
| `AGENTS.md` | Short agent instruction stub pointing here |
| `docs/spec.md` | Full specification (scope, data, model, alerts, evaluation, architecture, UI, conventions) |
| `docs/decisions.md` | Locked decisions D01–D30 with rationale |
| `docs/data-card.md` | Created in M1: dataset facts, homes, units, coverage |
| `docs/demo-runbook.md` | Created in M15 |
| `config.yaml` | Thresholds, paths, splits (created in M0) |
| `src/energy_anomaly/` | Package source |
| `scripts/` | One-shot tools: fetch/inject/evaluate/replay |
| `tests/` | Unit + integration tests |
| `reports/` | Generated tables, figures, DQ report (small files only) |
| `data/` | Gitignored raw/interim data + SQLite DB |
