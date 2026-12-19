# MLS Scouting Engine

Identify undervalued MLS talent by combining U21 potential with transfer valuation. The platform estimates a player's goals-added trajectory, what an ex-ante fee should have been, and whether the club captured surplus after MLSPA compensation, roster designation, and resale.

Batch jobs write Postgres. FastAPI and Next.js only read those rows.

## Architecture

1. **Ingest.** ASA v1 via `itscalledsoccer`, plus Transfermarkt through DuckDB snapshots or a BeautifulSoup scraper behind a warm Playwright session (`httpx` optional).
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

That snapshot stops on 6 July 2026 and does not include MLS NEXT Pro (`MNP3`). `--audit` prints club coverage, missing fees, and contract-month fill. Normalized Parquet lands in `data/raw/tm/source=duckdb/`.

For post-July 2026 MLS windows, scrape competition transfer tables or the ~30 club detailed squad pages (no per-player crawls). Each UTC day writes `data/raw/tm/source=scrape/as_of=YYYY-MM-DD/` and does not replace the DuckDB history or an earlier scrape day. HTML is cached under `data/raw/tm/html_cache/YYYY-MM-DD/`. Default transport is a warm Playwright session (httpx/auto still available):

```bash
# Manual: detailed MLS latest-transfers page. Nothing schedules this yet.
uv run --directory pipeline python -m ingest tm scrape --mode latest --audit -v

# Weekly season In/Out reconciliation (Jan–Apr, Jul–Aug); monthly otherwise
uv run --directory pipeline python -m ingest tm scrape --mode transfers --audit -v

# Quarterly / post-window market values + contract expiry (~30 requests)
uv run --directory pipeline python -m ingest tm scrape --mode valuations --audit -v

# One-time for Playwright fallback: uv run --directory pipeline playwright install chromium
# If AWS WAF / cookie consent blocks headless Chromium, use a visible window once
# (Accept & continue is clicked automatically; cookies are saved for later runs):
uv run --directory pipeline python -m ingest tm scrape --mode transfers \
  --transport playwright --headed --no-cache --timeout 120 --audit -v
```

Official MLS club roster profiles, from `pipeline/`. Manual; nothing schedules this pull. PDFs cache under `data/raw/mls/roster_profiles/_pdf/`. Parsed rows land in `data/raw/mls/roster_profiles/as_of=<date>/`:

```bash
uv run --directory pipeline python -m ingest mls profiles -v
```

`python -m load` matches those names to ASA ids inside each club and season, then fills `facts.fact_player_salaries.roster_designation`. Each MLSPA release uses the latest profile dated on or before that release. Unmatched names write `data/audit/unmatched_roster_profiles.parquet`.

```bash
uv run --directory pipeline python -m load -v
```

Feature and model jobs, from `pipeline/`:

```bash
uv run python -m features
uv run python -m potential
uv run python -m potential score
uv run python -m fees
uv run python -m grades
uv run python -m transfer_scores
```

`python -m fees` walk-forwards the ex-ante fee model and logs MLflow. It does not write predicted fees. `python -m grades` walk-forwards the ex-post grader for closed paid MLS arrivals and logs MLflow. It does not write `ml.pred_transfer_grades`. `python -m transfer_scores` writes predicted fees, fee avoided, letter grades, and SHAP to `ml.pred_transfer_grades`. The Next.js app is still ahead.
