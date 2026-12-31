# Specification — Energy Usage Anomaly Detection

Status: locked baseline (2026-12-31). Changes require an entry in `docs/decisions.md`.
Progress is tracked in `state.md`; read that first.

---

## 1. Purpose & scope

**One-liner.** Watch a single building's 1-minute electricity readings, learn what is normal
for that hour on that weekday, flag sudden upward surges that exceed that expectation, and
send exactly one explainable Telegram alert per surge to the building manager — with an
evaluation based on real appliance profiles replayed as spikes and an accelerated replay
mode for the live demo.

**In scope**
- One building (one primary REFIT dwelling), electricity only.
- Sudden upward spikes/surges (not drops, not slow drift, not step-change detection).
- 1-minute readings; alert within minutes.
- Expected-usage modelling from the building's own history (time-of-day × weekday context).
- Persistence + dedup event lifecycle, Telegram delivery with chart snapshot.
- Minute-scheduled micro-batch scoring, SQLite storage, minimal Streamlit dashboard.
- Offline evaluation with injected realistic anomalies, chronological split, baselines.
- Reproducible package, focused tests, README, report artifacts.

**Out of scope (do not add without a logged decision)**
- Deep learning (LSTM/Transformer/autoencoder), NILM/disaggregation, multi-energy
  (gas/water), multi-building fleet/peer comparison, real streaming (Kafka/MQTT), SMS/email,
  severity tiers, mobile app, auth/user accounts, hardware/IoT sensors, novelty/research
  claims, production deployment/cloud, Docker, CI pipelines.

**Hard constraints:** no mandated algorithm; evaluation is on a working system, report,
and demo. Human estimate: solo, 3–5 weeks. Agent work is split into sprints in `state.md`.

---

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR1 | Load REFIT aggregate + appliance channels, resample to strict 1-min mean power (kW). |
| FR2 | Repair short gaps (≤ 5 min, interpolate + flag); leave longer gaps missing and never score them. |
| FR3 | Store readings, scores, events, alerts, and meta in SQLite; ingestion is idempotent. |
| FR4 | Produce expected usage per timestamp from own history keyed on time-of-day × weekday. |
| FR5 | Compute anomaly score = (actual − expected) / robust slot spread; ignore negative scores. |
| FR6 | Confirm a surge only after 2 consecutive readings above the alert threshold. |
| FR7 | Send exactly one Telegram alert per event with explanation + chart snapshot; re-arm on recovery. |
| FR8 | Run scoring on a 1-minute schedule and support an accelerated replay of held-out data. |
| FR9 | Provide a minimal light dashboard: actual vs expected, flagged points, alert history, DQ summary. |
| FR10 | Evaluate with injected real appliance profiles: event recall, false alarms/day, detection delay. |
| FR11 | Compare against rolling z-score and seasonal-profile-only baselines at the same alert budget. |
| FR12 | Score the frozen model on 2 unseen REFIT homes as a generalization check. |

---

## 3. Definition of an anomaly

- **Target:** sudden **upward** spike/surge in aggregate consumption.
- **Context-relative:** abnormal means "much higher than this building's own normal for this
  time-of-day and weekday", not merely "high".
- **Score:** `score = (actual_kw − expected_kw) / spread_kw`, where `expected_kw` is the
  expected-usage model's output and `spread_kw` is a robust residual scale for that slot.
  Negative scores never alert.
- **Confirmation:** 2 consecutive anomalous readings (persistence). A single bad sample is a
  glitch, not an alert.
- **Recovery:** score falls below a recovery threshold (hysteresis; lower than the alert
  threshold). Only then does the detector re-arm.
- **Not anomalies:** missing readings, sensor gaps, downward drops, normal daily ramps that
  match the slot expectation.

---

## 4. Data specification

- **Source:** REFIT (UK household smart-meter CSVs), one primary home + 2 holdout homes.
  Raw files live under `data/raw/refit/` (gitignored); `data/raw/MANIFEST.md` records URLs,
  download date, checksums.
- **Tracked dataset (D33):** the 1-min resampled Parquet for the 3 selected homes
  (`data/refit_1min/house{N}_1min.parquet`, 1-min mean kW, aggregate + appliance channels)
  **is committed to git** because the user needs the data in the remote. Later milestones
  read from these tracked files, not from raw. Keep each file < 50 MB.
- **Units:** verify from the files at M1 and record the conversion in `docs/data-card.md`.
  Target representation: mean power in **kW** per 1-minute interval.
- **Grid:** strict 1-min UTC/naive-uniform grid (timezone/DST policy documented in M2).
- **Gaps:** ≤ 5 min → interpolate and flag `interpolated = 1`; > 5 min → missing rows are
  absent/skipped by the scorer. Absence of data never creates an anomaly.
- **Cleaning:** drop duplicate timestamps (document rule), handle zeros that are really
  missing vs true zero, report gap stats (count, longest gap, coverage %).
- **Chronological split of the primary home:** fit slice (earliest) to learn the baseline
  and train the model; tune slice to choose thresholds; future holdout untouched until the
  final evaluation (M13). Never inject anomalies into the fit slice. No random splits.
- **Holdout homes:** 2 extra REFIT homes, scored only with the frozen model/threshold.
- **Privacy:** public data only; no personal consumption data.

---

## 5. Model & detector specification

### 5.1 Features (computed from data available at or before timestamp `t`)
- Calendar: minute-of-day bucket (e.g. 15-min bucket), weekday/weekend, weekday index,
  optional holiday flag if trivially derivable (must be known in advance — no future peeks).
- Lags/rolling: lagged readings (e.g. 1, 5, 15, 60 min), rolling mean/std over short
  windows (e.g. 15/60 min), all shifted so `t`'s value is never used.
- Any weather feature is out of scope (not available in REFIT).

### 5.2 Expected-usage models
1. **Seasonal-profile baseline (must exist):** robust median per slot (time-of-day bucket ×
   weekday/weekend group), spread from MAD/IQR with a documented fallback for zero-spread
   slots. Fitted on the fit slice only. Cold-start rule: no scoring until enough history
   (define minimum in config, e.g. 7 days).
2. **Main model:** gradient-boosted regressor (`HistGradientBoostingRegressor` or LightGBM)
   predicting expected kW from calendar + lag features, fitted on the fit slice.
   Keep it only if it beats or matches both baselines at the same alert budget; otherwise
   keep the simpler model and document the decision.

### 5.3 Anomaly score & thresholds
- `score = (actual − expected) / spread`, spread from the slot's robust residual scale.
- **Alert threshold** `T_alert`: selected on the tune slice as the highest event recall
  subject to **≤ 1 false alarm/day** (with the M10 injections). If unattainable, pick the
  closest achievable point and report its FA/day.
- **Recovery threshold** `T_recover` < `T_alert` for re-arm hysteresis.
- Thresholds are frozen after tuning (stored in `meta` with date + evidence) before the
  holdout is touched.

### 5.4 Event lifecycle (state machine)
```
IDLE ──abnormal reading──► PENDING ──2nd consecutive abnormal──► ACTIVE (send 1 alert)
  ▲                            │                                    │
  └────── normal reading ◄─────┘                                    │ score < T_recover
                                                                     ▼
                                                              RESOLVED → IDLE (re-armed)
```
- PENDING → IDLE silently if the next reading is not abnormal.
- ACTIVE sends no duplicate alerts while the event continues.
- All transitions and the alert record are persisted in SQLite; state survives restarts.

---

## 6. Alerting specification

- **Channel:** Telegram Bot API (token + chat id from environment/`.env`; never in git).
- **Message (explainable, concise):**
  - header: unusual electricity surge detected,
  - local time (e.g. `Tue 03:12`),
  - `actual kW vs expected kW` and `× usual for this hour`,
  - duration so far in minutes,
  - one neutral advice line (e.g. "Check whether high-power equipment is running
    unexpectedly"), no invented safety/electrical prescriptions,
  - event/alert id and dashboard reference.
- **Attachment:** small chart snapshot PNG (recent readings, expected, threshold, flagged point).
- **Delivery:** once per ACTIVE event; retries limited, failures logged in `alerts` table
  and never crash the pipeline; dry-run mode logs the payload without sending.
- **No alerts** for missing data, glitches (1 reading), drops, or recovered PENDING states.

---

## 7. Evaluation specification

- **Injection (M10):** extract real activation episodes from REFIT per-appliance channels
  (high-power appliances such as kettle, shower, heater), resample to 1-min mean kW, add
  them to the aggregate series at contextually unusual timestamps (e.g. shower-shaped load
  at 3 a.m.). Tiers across magnitude (small/medium/large) and duration (short/medium/long);
  target ≥ 50 events per evaluated slice, fixed seed, manifests with onset/end/source/added
  kW. Injection is forbidden on the fit slice and guarded by code + test.
- **Detection definition:** an injected event is detected if a confirmed (ACTIVE) alert
  occurs within **5 minutes** of onset and overlaps the event window.
- **Metrics:**
  - **Event recall** = detected injected events / injected events (primary).
  - **False alarms per day** = confirmed alerts overlapping no injected event (and not in
    the hand-approved real list) ÷ days in the slice.
  - **Detection delay** = alert confirmation time − onset (median + spread).
- **Baselines:** (a) rolling-window z-score (no calendar awareness), (b) seasonal-profile
  threshold without GBM — each tuned to the same ≤ 1 FA/day budget.
- **Sets:** tune slice for threshold selection; future holdout for final numbers (single
  run, no re-tuning); 2 unseen homes for generalization.
- **Sanity:** hand-inspect ≥ 20 real flags on the holdout; note plausibility and any
  systematic false-alarm causes.
- **Report:** results table in `reports/` with recall, FA/day, delay for main model and
  baselines at equal budget, plus the DQ summary.

---

## 8. Architecture & components

```
REFIT CSVs ─► data.py clean/resample ─► SQLite readings
                                             │
     clock (live minute | replay) ─► pipeline.run_once()
                                             │
             features.py ─► model.py (expected kW) ─► detector.py (score, threshold,
                                                           persistence, event state)
                                             │
                          ┌──────────────────┴──────────────────┐
                          ▼                                     ▼
                   alerts.py (Telegram)                 dashboard.py (Streamlit, read-only)
```

**Module map (`src/energy_anomaly/`)**
| Module | Responsibility |
|---|---|
| `data.py` | Fetch/load REFIT, clean, resample 1-min, gap handling, DQ report |
| `store.py` | SQLite schema, idempotent writes, queries, meta |
| `features.py` | Calendar/lag features, seasonal-profile fit/predict, spread |
| `model.py` | GBM training/prediction, artifact save/load, versioning |
| `detector.py` | Score, thresholds, persistence, event state machine |
| `alerts.py` | Payload text, chart snapshot, Telegram send/dry-run, logging |
| `pipeline.py` | `run_once` (ingest new readings → score → event → alert), clock abstraction |
| `dashboard.py` | Streamlit read-only UI |
| `config.py` | Load `config.yaml` + env; no secrets in code |

**SQLite (conceptual schema)**
- `readings(ts PRIMARY KEY, power_kw REAL NOT NULL, interpolated INTEGER NOT NULL DEFAULT 0)`
- `scores(ts PRIMARY KEY, actual_kw, expected_kw, spread_kw, score, model_version)`
- `events(id PRIMARY KEY, onset_ts, resolved_ts, state, peak_ts, peak_kw, expected_kw, score, multiplier)`
- `alerts(id PRIMARY KEY, event_id, created_at, channel, ok INTEGER, error, payload)`
- `meta(key PRIMARY KEY, value)` — config snapshot, thresholds, model version, split dates
- `dq_summary` or report artifact for data-quality stats

**Scheduling & replay:** `pipeline.py run_once` is idempotent per timestamp; a scheduler
(APScheduler or documented cron / Windows Task Scheduler command) calls it every minute.
`scripts/replay_demo.py` swaps in a replay clock that feeds held-out minutes through the
same code path (optionally accelerated). No separate "demo mode" logic in the detector.

**Config (`config.yaml`):** paths, home IDs, split boundaries, slot bucket size, windows,
thresholds (or pointer to meta), persistence count, K-minute detection window, replay
speed, dashboard refresh. Secrets only via `.env`.

---

## 9. UI specification (minimal, no neon)

- **Theme:** light, neutral, calm. Background `#FFFFFF` / panels `#F7F7F5`; text `#1F2328`;
  muted `#6B7280`; gridlines `#E5E7EB`; accent `#2F6F4E` (muted green) for expected/actual;
  anomaly/alert `#B42318` (restrained red). No dark mode default, no neon, no saturated
  gradients, no glow/shadow effects, no emoji-heavy headings, no animated widgets.
- **Type:** system sans-serif stack; sizes 12–14px body, 20–24px title; sentence case labels.
- **Layout:** single column, max-width content, generous whitespace, plain section headings.
  Streamlit `.streamlit/config.toml` sets a custom light theme; avoid custom CSS beyond
  that unless necessary.
- **Pages/sections (one page is fine):**
  1. Header: building/home label, data freshness, current status (OK / surge active).
  2. Usage chart: actual line vs expected line with a light band, anomaly markers, gap
     markers; simple hover; no busy animations.
  3. Events & alerts table: onset, duration, peak kW, expected kW, ×usual, score, status,
     alert sent (yes/no). Plain dataframe.
  4. Data-quality summary: coverage, gap count, longest gap, slice dates.
- **Behavior:** read-only from SQLite, auto-refresh interval configurable, handles empty DB
  with a plain "no data yet" message. No alert sending or tuning controls in the UI.
- Charts: Plotly/Altair defaults with the palette above; legend labels plain words.

---

## 10. Conventions & engineering standards

- **Language/runtime:** Python 3.11+, pinned `requirements.txt` (or `pyproject.toml` with
  pinned lock), venv-based setup.
- **Repo layout:** `src/energy_anomaly/`, `scripts/`, `tests/`, `docs/`, `reports/`,
  `notebooks/` (EDA only), `data/` (gitignored).
- **Notebooks:** exploration only; nothing production depends on a notebook.
- **Tests:** focused unit/integration tests for gap handling, idempotent ingest, leakage,
  scoring math, lifecycle (no dup / re-arm), threshold selection, metrics on hand-crafted
  cases, alert dry-run. `pytest` must pass before a milestone is marked done.
- **Determinism:** fixed seeds, sorted outputs, recorded dataset checksums.
- **Secrets:** `.env` (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) gitignored; `.env.example`
  committed with placeholders; never log tokens.
- **Git:** small conventional commits referencing the milestone (e.g. `M4: add slot
  profile fit`); one milestone in progress at a time per `state.md`; update `state.md`
  in the same commit as the work.
- **No raw data in git:** `data/raw/`, `data/interim/`, `*.db`, `*.sqlite`, model
  artifacts, `.venv/`, `.env` are ignored. Exception (D33): `data/refit_1min/*.parquet`
  is intentionally tracked.
- **Docs:** every milestone that changes behavior updates `docs/spec.md` if it deviates,
  or logs a decision in `docs/decisions.md`.

---

## 11. Assumptions & risks

| # | Assumption / risk | Mitigation |
|---|---|---|
| A1 | REFIT is downloadable and contains ≥ 12 months of usable aggregate data for a home | M1 gate; fallback mirror only with logged decision |
| A2 | REFIT units are resolvable to kW without ambiguity | verify from files in M1, document in data card |
| A3 | Telegram bot can be created; credentials may arrive late | M7 dry-run mode; credential acquisition tracked as blocker B2 |
| A4 | Real appliance profiles are a credible proxy for real surges | state explicitly in evaluation; hand-check real flags |
| A5 | ≤ 1 FA/day is achievable with seasonal baseline | if not, report closest achievable operating point and its FA/day |
| A6 | 1-min resampling of 8-s REFIT data preserves meaningful surges | document aggregation choice; sanity-plot injected profiles |
| A7 | Agent sprint scope stays inside 150–200 requests | split a milestone in `state.md` if it grows |

---

## 12. Project definition of done

- All M0–M15 gates in `state.md` ticked with evidence.
- Clean clone → install → fetch data → replay demo works from README alone.
- Headline results present: event recall, false alarms/day, detection delay for main model
  and both baselines at equal budget, plus unseen-home results and DQ summary.
- Telegram alert received live during the timed demo; dashboard updates and stays minimal.
- No data, DB, secrets, or artifacts tracked in git; `pytest` green.
- `state.md` shows all milestones done and no open blockers.
