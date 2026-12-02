# Architecture

MLS Scouting Engine is a four-layer batch system. Ingestion, resolution, and training write durable Postgres tables. The serving layer never refits a model or scores a row in-process. The warehouse is multi-league from the start: MLS and MLS NEXT Pro ship first, and later competitions plug in through `competition_id` plus a league-strength factor.

```mermaid
flowchart LR
  sources[ASA_and_Transfermarkt] --> resolve[EntityResolution]
  resolve --> models[BatchModels]
  models --> serve[FastAPI_Next_and_MDX]
```

## Layers

### 1. Sources

`pipeline/` lands source-shaped rows in `facts`. Every fact table carries `competition_id`.

- American Soccer Analysis v1, via `itscalledsoccer`: `goals_added` and the dribbling, passing, receiving, shooting, and interrupting components, `xPass`, minutes, and MLSPA salaries.
- Transfermarkt history from local Parquet, queried with `duckdb`: `fee_eur`, `tm_market_value_eur`, and `contract_months_remaining`.
- Transfermarkt updates after July 2026 go through a polite HTML scrape (`beautifulsoup4` parsers) behind a warm `playwright` browser session by default; `httpx` remains an optional transport. Scrapes stay low-volume (MLS transfer tables + ~30 club detailed squad pages). That reader sits behind the same `TransfermarktSource` adapter as the DuckDB snapshot reader, so model code does not care which one filled the table.

Payloads are validated with Pydantic at the boundary. Field names are the warehouse contract in [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

### 2. Entity resolution

`rapidfuzz` proposes matches between ASA and Transfermarkt identities. A human override file, `pipeline/config/player_overrides.yaml`, maps external ids to canonical `player_id` and wins on conflict. Accepted links are written to `core.dim_players` and a source crosswalk. Unmatched names stay out of training joins. No feature query joins the two sources on display name.

### 3. Batch models

Fitting happens offline in `pipeline/` for a declared prediction season `T`, and is tracked in local MLflow.

- **Potential.** LightGBM quantile regression at P10, P50, and P90 for U21 goals-added trajectory. Features use rolling 365-day per-90 rates.
- **Ex-ante fee.** XGBoost regression of transfer fee from information knowable before the transfer timestamp.
- **Ex-post grade.** Surplus after the fact, using the fee, the resale delta, and MLS roster economics: MLSPA guaranteed compensation and `roster_designation` (U22 Initiative, Homegrown, DP, TAM). A cheap fee that consumes a Designated Player slot is not graded like a U22 Initiative signing.
- **Explanations.** SHAP values are computed in the batch job and stored as JSONB on the prediction row.

Outputs live in `ml`, keyed by `player_id`, `competition_id`, and `T`.

### 4. Serving

`api/` is FastAPI with SQLAlchemy and Pydantic. `web/` is Next.js (App Router, TypeScript, Tailwind, Recharts). An MDX blog at `/blog` embeds the same dashboard components. All three read `core` and `ml`. None of them load LightGBM, XGBoost, or SHAP.

Local Postgres is Docker Compose under `infra/`. Production is Vercel for the web app and Neon or Supabase for Postgres. GitHub Actions lints on pull requests and runs the in-season batch weekly.

## ML guardrails

- **Temporal split.** Training rows have `season < T`. Validation rows have `season == T`. Rows with `season > T` are unused for that run. Priors, scalers, and shrinkage targets are fit on the training window only.
- **Minutes shrinkage.** A player under 450 minutes is Empirical-Bayes shrunk toward the positional prior for that competition and season before the rate is ranked or used as a feature. Raw per-90 rates are not a sort key for those players.

## PostgreSQL schemas

League strength is a property of the competition, not a hardcoded MLS branch in the models. `core.dim_competitions.league_strength_factor` rescales cross-league rates. MLS and MLS NEXT Pro are the first two rows; other leagues are additional rows rather than new tables.

### `core`

- `dim_competitions` — `competition_id`, name, `league_strength_factor`.
- `dim_players` — canonical `player_id`, display name, birth date, primary position.
- `dim_clubs` — club id, name, `competition_id`.
- `dim_seasons` — season key used by the temporal split.
- `player_source_ids` — `player_id` to ASA id and Transfermarkt id, match method (`rapidfuzz` or `override`), and review status.

### `facts`

Source-shaped. `player_id` is null until resolution. `competition_id` is required on every table below.

- `player_seasons` — goals-added total and components, `xpass`, minutes, position, club, season.
- `salaries` — MLSPA `guaranteed_compensation`, base salary, and `roster_designation` (`u22_initiative`, `homegrown`, `dp`, `tam`).
- `transfers` — `fee_eur`, clubs, date, `tm_market_value_eur` at the move.
- `market_values` — `tm_market_value_eur` and valuation date.
- `contracts` — `contract_months_remaining` as of an observed date.

Ex-post grading reads `salaries` and `transfers` together so cap designation and guaranteed compensation sit beside the fee and the later resale delta.

### `ml`

Batch outputs only. One row per `player_id`, `competition_id`, and prediction season `T`.

- `pred_g_plus_p10`, `pred_g_plus_p50`, `pred_g_plus_p90` from LightGBM.
- `upside_score` derived from the gap between the upper quantile and the median.
- `ex_ante_surplus_eur` from the XGBoost fair fee versus the observed `fee_eur`.
- `ex_post_grade` after fee, resale delta, guaranteed compensation, and roster designation.
- `shap_explanation` JSONB, precomputed.

Model binaries stay on local disk and out of git. MLflow's local tracking directory is gitignored.
