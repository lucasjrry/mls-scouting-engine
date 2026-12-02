# MLS Scouting Engine

MLS player potential and transfer valuation platform. Batch models estimate U21 trajectory and whether a transfer was cheap or expensive after salary-cap cost and resale. The API and UI only read those precomputed results.

This file is the source of truth for the tech stack and domain guardrails. `STATUS.md` is the source of truth for what is done and what is next.

## Monorepo layout

- `pipeline/` — batch ETL, entity resolution, and ML. Writes `facts` and `ml`.
- `api/` — FastAPI serving layer. Reads canonical players and precomputed predictions.
- `web/` — Next.js scouting UI and MDX blog.
- `infra/` — Docker Compose Postgres (`core`, `facts`, `ml`).
- `docs/` — architecture, data dictionary, and the 10-week roadmap.
- `STATUS.md` — living solo-dev tracker. Update it at the end of every completed task.

## Tech stack

Install a library in the sprint that first uses it, with `uv` for Python. Do not substitute packages.

### Data ingestion and storage

- Python 3.12, managed with `uv`.
- `itscalledsoccer` for the American Soccer Analysis v1 API.
- `duckdb` for local Parquet and Transfermarkt snapshot queries.
- `beautifulsoup4` parsers plus a warm `playwright` browser session (default) for Transfermarkt window updates after July 2026 (MLS competition transfers and club `plus/1` squad pages); `httpx` remains an optional transport. Both adapters implement the same `TransfermarktSource` read interface as the DuckDB snapshot reader.
- PostgreSQL schemas `core`, `facts`, and `ml`.

### Entity resolution

- `rapidfuzz` for name and club matching.
- `pydantic` for source payloads and match decisions.
- Manual overrides in `pipeline/config/player_overrides.yaml`, mapping external ASA and Transfermarkt ids to canonical `player_id`.
- Resolved players live in `core.dim_players`. Never join ASA to Transfermarkt on display name.

### ML and experimentation

- `polars` or `pandas` for frames. Annotate public functions with the concrete frame type.
- `scikit-learn` for shared preprocessing and metrics.
- `lightgbm` quantile regression at P10, P50, and P90 for U21 potential.
- `xgboost` for ex-ante transfer fee regression.
- `shap` explanations computed in batch and stored as JSONB. Do not compute SHAP inside an API request.
- `mlflow` for local experiment tracking.

### Backend API

- `FastAPI`, `SQLAlchemy`, and `Pydantic`.
- Routes serve precomputed predictions only. No live ML inference.

### Frontend and blog

- `Next.js` App Router, `TypeScript`, `Tailwind CSS`, and `Recharts`.
- Integrated `MDX` blog at `/blog` that embeds the same live dashboard components used in the app.

### Tooling and deployment

- Docker Compose for local Postgres.
- GitHub Actions for CI lint and weekly in-season batch runs.
- `ruff` and `pytest`.
- Vercel for `web/`.
- Neon or Supabase for cloud Postgres.

From `pipeline/` or `api/`:

```bash
uv run pytest
uv run ruff check .
```

## Domain guardrails

1. **Temporal splits.** For prediction season `T`, training rows have `season < T` and validation rows have `season == T`. Do not fit features, priors, or models on `season > T`, and do not put season `T` in the training set.
2. **Canonical `player_id`.** Resolve ASA and Transfermarkt identities before any cross-source join. Overrides in `pipeline/config/player_overrides.yaml` win over `rapidfuzz`.
3. **Batch predictions only.** LightGBM quantiles, XGBoost ex-ante fees, ex-post grades, and SHAP JSONB are written by `pipeline/` into `ml`. API routes must not load boosters or call the trainer.
4. **Low-minute shrinkage.** Players under 450 minutes are Empirical-Bayes shrunk toward a positional prior before they enter features or rankings.

## Workflow

At the end of every completed task, update `STATUS.md` before finishing the turn:

- Move finished work to `Completed`.
- Log notes and caveats.
- Keep `Current Phase`, `In Progress`, and `Up Next` current.
