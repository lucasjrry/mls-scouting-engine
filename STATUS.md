# Status

Living tracker for solo development. `AGENTS.md` locks the stack. This file locks what is finished. Update it at the end of every completed task.

## Current Phase

Phase 1 / Sprint 1 (Weeks 1–2), data warehouse and entity resolution. S1-01 (ASA raw Parquet pull) and S1-02 (Transfermarkt DuckDB adapter) are complete. The active task is S1-03.

## In Progress

- **S1-03.** Playwright and BeautifulSoup adapter for post-July 2026 Transfermarkt windows, behind the same `TransfermarktSource` interface as S1-02.

## Up Next (Sprint 1 Queue: S1-01 through S1-04)

- **S1-04.** `rapidfuzz` entity resolution plus `pipeline/config/player_overrides.yaml` into `core.dim_players`. Overrides win. Unmatched players stay out of training joins.

## Backlog (Planned Sprints 2–5 Deliverables)

### Sprint 2 — Feature Store & U21 Trajectory ML (Weeks 3–4)
- **S2-01.** Rolling 365-day per-90 feature pipeline + Empirical Bayes shrinkage toward positional priors for players under 450 minutes.
- **S2-02.** Age-curve delta features and senior minutes velocity (tracking MLS NEXT Pro to MLS progression).
- **S2-03.** LightGBM Quantile Regressor predicting P10 (floor), P50 (median), and P90 (upside) future `goals_added` per 90 at `t+1` and `t+2` seasons, enforcing strict temporal splits (`train < T`, `val == T`) and logged in MLflow.
- **S2-04.** Batch scoring job writing `upside_score` and pre-computed SHAP feature attributions (`JSONB`) to `ml.pred_player_potential`.

### Sprint 3 — Ex-Ante Valuation & Ex-Post Transfer Grading (Weeks 5–6)
- **S3-01.** XGBoost Ex-Ante transfer fee model conditioned on age, contract months remaining, position, and underlying `goals_added` output.
- **S3-02.** Ex-Post Transfer Grader (12–18 months post-move) computing composite Surplus Value (`Actual g+ - Expected g+ for Cost + Resale Valuation Delta`), incorporating MLSPA guaranteed compensation and MLS U22 Initiative / DP / Homegrown roster economics.
- **S3-03.** Batch scoring job writing predicted fees, `ex_ante_surplus_eur`, `ex_post_grade` (`A+` to `F`), and SHAP drivers (`JSONB`) to `ml.pred_transfer_grades`.

### Sprint 4 — Serving API & Next.js Scouting MVP (Weeks 7–8)
- **S4-01.** FastAPI serving layer (`/wonderkids`, `/transfers/grades`, `/players/{id}`) reading pre-computed predictions from Postgres.
- **S4-02.** **U21 Wonderkid Radar** page: sortable/filterable leaderboard by age, position, minutes threshold, and Upside Score.
- **S4-03.** **Transfer Value Scatter Plot** page: Actual Fee vs. Model-Predicted Fair Value highlighting historical MLS steals and overpays.
- **S4-04.** **Player Tear-Sheet** page: age-curve development trajectory vs. historical MLS-to-Europe benchmarks + SHAP driver breakdown.

### Sprint 5 — Production Launch & Data Science Blog (Weeks 9–10)
- **S5-01.** Cloud deployment: Next.js to Vercel, Postgres to Neon/Supabase, FastAPI serving, and GitHub Actions weekly in-season batch pipeline cron.
- **S5-02.** Integrated MDX Data Science Blog (`/blog` inside `web/`) embedding live interactive Recharts components from the dashboard.
- **S5-03.** Publish launch case-study posts:
  1. *Entity Resolution Across Soccer Data Sources*
  2. *Quantile Regression for U21 Soccer Potential (Why Averages Lie)*
  3. *Grading MLS U22 Initiative Transfers: Surplus Value vs. Market Hype*

## Icebox / Future Ideas

- League-strength factors and ingestion adapters for competitions beyond MLS and MLS NEXT Pro (e.g., Championship, Eredivisie, Liga MX), once `dim_competitions` has real MLS and MLS NEXT Pro rows.
- CONCACAF Champions Cup and Leagues Cup minutes/performance integration into workload and trajectory features.
- Anything that would score a model inside an HTTP request. Predictions stay batch-only.

## Completed

- **Sprint 0 repo.** `git init`, `.gitignore`, `pipeline/` and `api/` uv projects on Python 3.12 with `ruff` and `pytest`. `uv run pytest` and `uv run ruff check .` passed in both.
- **Sprint 0 agent config.** `AGENTS.md` and `.cursor/rules/python-ml.mdc` (`globs: pipeline/**/*.py`, `alwaysApply: false`).
- **Sprint 0 docs, first pass.** `README.md`, `docs/ARCHITECTURE.md`, `docs/DATA_DICTIONARY.md`, `docs/SPRINTS.md`.
- **Sprint 0 docs, stack lock-in.** Rewrote the files above to the full stack, multi-league warehouse, MLS roster economics, and the 10-week / five-phase roadmap. Added this tracker.
- **Sprint 0 Postgres.** `infra/docker-compose.yml` runs `postgres:16-alpine` with database `mls_scouting`, a persistent volume, and `infra/init.sql`. Init creates schemas `core`, `facts`, and `ml` only. `docker compose -f infra/docker-compose.yml config` passed. `.env.example` documents `DATABASE_URL`.
- **S1-01 ASA raw Parquet pull.** `pipeline/ingest/` pulls MLS and MLS NEXT Pro goals-added (outfield + goalkeeper), xPass, players, and teams through `itscalledsoccer`, plus MLS salaries. Writes hive-style Parquet under `data/raw/asa/`. CLI: `uv run python -m ingest pull --competitions mls mlsnp --season-start 2018 --season-end 2026`.
- **S1-02 Transfermarkt DuckDB adapter.** `TransfermarktSource` is the swappable contract (`load_players`, `load_clubs`, `load_transfers`, `load_valuations`). `DuckDBTransfermarktSource` reads the July 2026 `transfermarkt-datasets.duckdb` snapshot, keeps MLS (`MLS1`) and MLS NEXT Pro (`MNP3`) clubs plus anyone who has played in MLS, and writes hive-style Parquet under `data/raw/tm/`. CLI: `uv run python -m ingest tm pull --audit`.

### Notes

- System Python on this machine is 3.9. Both projects pin 3.12 and uv has provisioned CPython 3.12.12.
- ASA data is licensed CC BY-SA 4.0.
- `roster_designation` is null in the ASA salary extract. Neither ASA nor the MLSPA guide publishes DP / TAM / U22 / Homegrown. Fill later from MLS club roster profiles.
- MLS NEXT Pro salaries return 404. Salary Parquet is written for `mls` only.
- Fouling is a real outfield goals-added component and is stored as `goals_added_fouling`. Goalkeeper-only actions are kept as separate columns.
- Raw Parquet landings are gitignored. Postgres table DDL is still a later load step. S1-02 writes Parquet only.
- A full live pull across 2018–2026 was not run in this task; fixture and mocked-client tests cover normalization and empty seasons. A live 2025 MLS pull confirmed player reference writes.
- `itscalledsoccer` returns player `season_name` as Polars `Object` (mixed list/str/empty dict). Empty `{}` values are coerced to null in `PlayerRow` before validation.
- `tzdata` is a pipeline dependency so UTC-aware Polars timestamps work on Windows.
- The public Transfermarkt snapshot (`data/external/transfermarkt-datasets.duckdb`) stops on 6 July 2026. `MNP3` is not on that dataset's competition allowlist, so a real `--audit` reports zero MLS NEXT Pro clubs until S1-03. The adapter still filters for `MNP3`.
- `players.contract_expiration_date` is the current profile, not the contract in force on a historical `transfer_date`. Rows carry `contract_source=snapshot_current`. `contract_months_remaining` is whole months and is null when expiration is missing or already past. Player-level months use the snapshot cutoff 2026-07-06. Transfer-level months use `transfer_date`.
- Snapshot `transfer_fee` is null when undisclosed and 0 when free. `fee_eur` is null in both cases; `fee_kind` keeps `fee`, `free`, and `undisclosed`. The snapshot has no loan flag.
- Club ids are varchar on `clubs` and integer on `transfers`. The adapter compares them as strings.
- Raw Parquet and the snapshot file stay gitignored. Tests build a tiny DuckDB file and do not download the public snapshot.
- DuckDB 2's Polars export imports `pyarrow`, which this project does not depend on. The adapter uses `fetchall` and builds the Polars frame itself.
