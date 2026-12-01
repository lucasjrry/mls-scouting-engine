# MLS Scouting Engine

Identify undervalued MLS talent by combining U21 potential with transfer valuation. The platform estimates a player's goals-added trajectory, what an ex-ante fee should have been, and whether the club captured surplus after MLSPA compensation, roster designation, and resale.

Batch jobs write Postgres. FastAPI and Next.js only read those rows.

## Architecture

1. **Ingest.** ASA v1 via `itscalledsoccer`, plus Transfermarkt through DuckDB snapshots or a Playwright adapter.
2. **Resolve.** `rapidfuzz`, Pydantic, and `pipeline/config/player_overrides.yaml` produce canonical `player_id` values in `core.dim_players`.
3. **Model.** LightGBM P10/P50/P90 potential and XGBoost ex-ante fees, with an ex-post grade that includes salary-cap cost. Train on `season < T`, validate on `season == T`.
4. **Serve.** FastAPI and a Next.js scouting UI, plus an MDX blog at `/blog`.

The locked stack lives in [AGENTS.md](AGENTS.md). Schema, roster economics, and guardrails live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The 10-week plan is [docs/SPRINTS.md](docs/SPRINTS.md). What is actually done is [STATUS.md](STATUS.md).

## Local setup

Requires Git and [uv](https://docs.astral.sh/uv/). Projects pin Python 3.12.

```bash
uv sync --directory pipeline
uv sync --directory api
uv run --directory pipeline pytest
uv run --directory pipeline ruff check .
uv run --directory api pytest
uv run --directory api ruff check .
```

Start local Postgres with `docker compose -f infra/docker-compose.yml up -d`. Copy `.env.example` to `.env` for `DATABASE_URL`.

Pull ASA raw Parquet (MLS + MLS NEXT Pro, 2018–2026) from `pipeline/`:

```bash
uv run --directory pipeline python -m ingest pull --competitions mls mlsnp --season-start 2018 --season-end 2026 -v
```

Output lands in `data/raw/asa/` (gitignored).

Pull historical Transfermarkt rows from the July 2026 DuckDB snapshot. Save it as `data/external/transfermarkt-datasets.duckdb` (gitignored):

https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb

```bash
uv run --directory pipeline python -m ingest tm pull --audit -v
```

That snapshot stops on 6 July 2026 and does not include MLS NEXT Pro (`MNP3`). `--audit` prints club coverage, missing fees, and contract-month fill. Normalized Parquet lands in `data/raw/tm/`. The same `TransfermarktSource` interface is what the post-July 2026 scraper will implement. Model training and the Next.js app are still ahead.
