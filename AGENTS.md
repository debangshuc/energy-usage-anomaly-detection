# Agent Instructions

**Read [`state.md`](state.md) first — before anything else.** It is the single source of
truth for project status, the current milestone, exit gates, and open blockers.

Then read:
- `docs/spec.md` — what we are building and how
- `docs/decisions.md` — locked decisions; do not reverse one without a new logged entry

Rules in short:
- Work on one milestone at a time (the `in_progress` one, or the next `todo` whose
  dependencies are `done`). Each milestone is one sprint (~150–200 requests).
- Only mark a milestone `done` when every exit gate in `state.md` has evidence.
- Update `state.md` (gates, status, progress log, current milestone, next action) in the
  same commit as your work.
- Never commit raw data, SQLite DBs, model artifacts, `.env`, or secrets. Exception:
  `data/refit_1min/*.parquet` is intentionally tracked (decision D33).
- Do not ask the user for Telegram credentials before milestone M7 (decision D34).
- Stay inside `docs/spec.md` scope. UI stays minimal and light — no neon, gradients, or glows.
- `docs/` is **local-only**: it is gitignored and never committed. Keep working notes there
  on disk, but don't add them back to git.
- Commit messages should read like a human wrote them: plain, specific subject in the
  imperative mood (e.g. `Add SQLite store for readings, events and alerts`), no milestone
  prefixes; mention the milestone in the body if useful.
