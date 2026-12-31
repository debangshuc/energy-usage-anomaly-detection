# Decision Log

Locked decisions from project scoping (2026-12-31). Each entry is binding until a later
entry explicitly supersedes it. Append new decisions at the bottom; never rewrite history.

| ID | Area | Decision | Why / rejected alternative |
|---|---|---|---|
| D01 | Scope | One building, electricity only | Easiest real data + clear story. Rejected: per-appliance/NILM, multi-building fleet, multi-energy (too much for 3–5 weeks). |
| D02 | Users | Building manager / facilities staff receive alerts | They can act on a surge; fits "precautionary measures". |
| D03 | Anomaly | Sudden **upward** spike/surge only | Clean scope, matches precautionary use. Drops, level shifts, all-of-the-above rejected as scope creep. |
| D04 | Latency | 1-minute readings; alert within minutes | "Abrupt" needs a time budget; hot-path streaming (seconds) and 15-min/hourly batch both rejected as wrong fit. |
| D05 | Data source | Public REFIT dataset, one dwelling treated as "the building" | Reproducible, free, CSV, ~20 homes. Rejected: own meter (access risk), custom sensor (hardware project), synthetic only (weak evidence). |
| D06 | Labels | None available; evaluate via injected real appliance profiles + hand-check real flags | No ground truth exists. Rejected: appliance-derived labels as primary, external labelled datasets, manual labelling at scale. |
| D07 | Baseline of normal | Own history, time-of-day × weekday | 6 a.m. spike is normal, 3 p.m. same jump is not. Rejected: rolling window only, static global threshold. |
| D08 | Method | Expected-usage model + residual check | Transparent, explainable, easy to evaluate. Rejected: pure unsupervised ML, hybrid two-stage, supervised on injections. |
| D09 | Alert channel | Telegram bot | Free, instant, demo-friendly. Rejected: email (slow/spam), dashboard-only (no push), SMS (cost/keys). |
| D10 | Alert budget | ≤ ~1 false alarm/day | Keeps manager trust; gives a concrete tuning target. |
| D11 | Lifecycle | 2-reading persistence, one alert per event, re-arm on recovery | Kills single-sample glitches and alert spam. Rejected: alert every reading, repeat reminders, severity tiers. |
| D12 | Processing | Minute-scheduled micro-batch (cron/APScheduler) | Meets minutes-latency with no streaming infrastructure. Rejected: Kafka/MQTT, manual scoring, ad-hoc file watcher. |
| D13 | Stack | Python + SQLite + Streamlit | One language, zero servers, DB file + simple dashboard. Rejected: Postgres/Grafana, FastAPI/React, files-only CLI. |
| D14 | Dataset | REFIT | CSV, ~20 homes, ~2 years, aggregate + appliance channels. Rejected: UK-DALE (HDF5), Pecan Street (registration). |
| D15 | Homes | One primary home + 2 extra homes as unseen holdout check | Depth on one home, plus a generalization check. Rejected: one-home-only, all 20 as fleet, 3–5 homes. |
| D16 | Headline metrics | Event-level recall + false alarms/day + detection delay | Matches manager experience; not inflated by long events. Rejected: PR-AUC, point F1, ROC-AUC as headline. |
| D17 | Split | Chronological: fit → tune → future holdout | Mirrors deployment; random splits leak the future. |
| D18 | Expected model | Robust seasonal-profile baseline + gradient-boosted regressor | Real ML contribution with a statistical baseline to isolate its value. Rejected: profile-only, deep sequence model, STL/ARIMA/Prophet. |
| D19 | Score | Residual ÷ robust slot spread, negative scores ignored | Same jump means more at quiet hours; interpretable as "× usual". Rejected: global quantile, quantile bounds, fixed-watt residual. |
| D20 | Injection | Replay real high-power appliance profiles at unusual times | Realistic shapes, known onsets, grounded in REFIT channels. Rejected: parametric-only, random point spikes. |
| D21 | Baselines | Rolling z-score + seasonal-profile-only threshold, each at the same budget | Shows value of calendar context and of GBM separately. |
| D22 | Alert content | Rich explanation (actual vs expected, ×usual, duration, advice line) + chart snapshot + dashboard record | Self-explanatory without a data scientist. Rejected: score-only, severity tiers, link-only. |
| D23 | Demo | Accelerated replay of held-out data through the production scoring path | Real code path, deterministic and demo-safe. Rejected: offline charts only, live meter, fake UI button. |
| D24 | Missing data | Strict 1-min grid; interpolate gaps ≤ 5 min + flag; skip longer gaps | Missing ≠ anomaly. Rejected: drop gap rows, fill everything, alert on missing data. |
| D25 | Engineering bar | Clean package, focused tests, pinned deps, README; notebooks for EDA only | Balanced polish for 3–5 weeks. Rejected: full CI/Docker setup, loose scripts, notebook-first. |
| D26 | Capacity | Solo, 3–5 weeks human estimate; agent work split into single-sprint milestones | Each milestone ~150–200 agent requests; see `state.md`. |
| D27 | College constraints | None mandated | Free to pick simplest working method; no novelty claim. |
| D28 | Priority | Vertical slice first (ingest → score → alert → dashboard), then deepen evaluation | Always demo-able; time goes to credible numbers. |
| D29 | UI | Minimal, light, neutral theme; no neon, gradients, glows, or flashy animation | Calm, readable, quick to build; polish later only if needed. |
| D30 | Agent workflow | `state.md` is the single source of truth and must be read first; milestones have hard exit gates | Any agent can see done/remaining work and verify completion. |
| D31 | Evaluation aggressiveness | Threshold tuned to ≤ 1 FA/day target; if unattainable report closest operating point | Avoids silently missing the budget or over-tuning. |
| D32 | Scope guard | Out-of-scope list in `docs/spec.md` is binding; additions require a logged decision | Protects the timeline from scope creep. |
| D33 | Data in git (supersedes the blanket "no data in git" for 1-min data) | **User request 2026-12-31: REFIT must be in the remote.** Raw 8-s CSVs (~400 MB/home) exceed GitHub's 100 MB/file limit and stay untracked in `data/raw/refit/`. The 1-min resampled Parquet for the 3 selected homes (1-min mean kW, aggregate + appliance columns) is committed under `data/refit_1min/house{N}_1min.parquet` and is the canonical dataset for all later milestones. Each file must stay < 50 MB; if larger, drop to required columns/split by year and log it. | Remote gets everything needed to run M3+ without external downloads; raw stays re-fetchable from Zenodo. |
| D34 | Telegram credentials timing | User will supply bot token/chat-id on request; ask only at the start of M7. Until then `alerting.dry_run: true` and tests use mocks. | Unblocks M6–M8 without waiting; no credential requests before M7. |
| D35 | REFIT homes | Primary = House 1 (4-bed detached, has electric heater for injection); holdouts = House 2 (kettle, washer, dishwasher) and House 5 (tumble dryer, washer, kettle). Houses 3 & 11 avoided (solar generation affects aggregate); Zenodo record only hosts Houses 1–5, 11. | Enough high-power appliance channels for injection; avoids solar-contaminated aggregates. |
