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
- Official MLS club roster profile PDFs, pulled manually with `uv run python -m ingest mls profiles`. Each snapshot writes raw Parquet under `data/raw/mls/roster_profiles/as_of=<date>/`. `pypdf` extracts the club pages. Nothing schedules this pull.
- Transfermarkt history from local Parquet, queried with `duckdb`: `fee_eur`, `tm_market_value_eur`, and `contract_months_remaining`.
- Transfermarkt updates after July 2026 go through a polite HTML scrape (`beautifulsoup4` parsers) behind a warm `playwright` browser session by default; `httpx` remains an optional transport. The manual pull is the detailed MLS latest-transfers page. Nothing schedules it yet. The season In/Out tables and the ~30 club squad pages stay weekly. A profile pull reads one player's transfer history and profile page, including the upcoming block, and writes `source=scrape/as_of=<UTC date>/profile=<id>/`. `--mode latest` writes that day's latest-transfers file, then profile-pulls each player id on that transfer table. `--mode profile --player-id` is the manual pull. Transfermarkt 404s a slugless player path, so the scrape uses `/-/transfers/spieler/{id}` and `/-/profil/spieler/{id}`. The transfer-history table is rendered in a shadow root; the Playwright session copies that DOM into the cached HTML before BeautifulSoup parses it. That reader sits behind the same `TransfermarktSource` adapter as the DuckDB snapshot reader, so model code does not care which one filled the table.

Payloads are validated with Pydantic at the boundary. Field names are the warehouse contract in [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

### 2. Entity resolution

`rapidfuzz` proposes matches between ASA and Transfermarkt identities. A human override file, `pipeline/config/player_overrides.yaml`, maps external ids to canonical `player_id` and wins on conflict. The next tiers are an exact normalized name plus a birth date within one day, then a fuzzy score guarded by that birth date or by a shared club-season. The fuzzy score is the stronger of token-sort similarity and plain similarity, so a one-letter given-name change still matches when the birth date agrees. Before that cascade, resolve and load append the latest scrape day that wrote a squad, then read the July 2026 snapshot for players the MLS transfer filter dropped: one exact normalized name and exact birth date in the snapshot, not already in the extract. Their valuation history is loaded with them. Nickname pairs below the fuzzy threshold stay in the override file. Roster-profile names match ASA ids inside one club and season, with optional pins in `pipeline/config/roster_overrides.yaml`. Accepted links are written to `core.dim_players` and `core.player_source_ids` with `review_status = accepted`. Quarantined players stay in `dim_players` so single-source season stats can load; cross-source training joins must filter on `review_status = accepted`. No feature query joins the two sources on display name. Club identity is the explicit map in `pipeline/config/club_crosswalk.yaml`.

### 3. Batch models

Fitting happens offline in `pipeline/` for a declared prediction season `T`, and is tracked in local MLflow.

- **Potential.** LightGBM quantile regression at P10, P50, and P90 for U21 goals-added trajectory. Features use rolling 365-day per-90 rates. ASA has no match dates, so that window is the previous season: `ml.feat_player_season.season` is the as-of season `T`, and the rates describe `T - 1`. Players under 450 minutes are shrunk toward a positional prior fit on `season < T`. `age_curve_delta` compares that shrunk rate with a positional age curve fit on earlier seasons. `mls_minutes_velocity` is the change in MLS minutes from the season before that, including players who never played MLS NEXT Pro. MLS NEXT Pro minutes are a separate series. A competition-season with no rows stays null instead of zero. `uv run python -m potential` fits P10, P50, and P90 for outfield players in the birth-year class, one and two seasons ahead in the same competition, and logs raw pinball plus validation coverage of the calibrated quantiles in local MLflow. A stored season is the year it ends, and the oldest class is that year minus 23. The 2027 season's oldest class is 2004. The 2027/28 European season ends in 2028, so it will be stored as 2028 and its oldest class is 2005. A future season under 450 minutes is unlabeled. `uv run python -m potential score` refits the one-year quantiles for each as-of season that has earlier labels, scores every in-class outfield row (including players who never reach 450 minutes afterward), and writes the birth year, P10, P50, P90, `upside_score` (`P90 - P50`), and P50 SHAP JSON to `ml.pred_player_potential`. Horizon 2 stays in the backtest. Goalkeepers and players born before the oldest class are omitted. Stored quantiles are shifted from the latest training season and sorted so P10, P50, and P90 stay in order. Upside is that ordered gap. SHAP explains the raw P50 fit. After the scores are written, and again after each warehouse load, a forward MLS forecast is marked `departed` when that player's open club spell is outside MLS. An open spell is outside MLS when its `competition_id` is not `mls`. A forecast is forward when that competition has no season-stats rows for the prediction season. The completed season row stays. The quantiles stay on the departed row.
- **Ex-ante fee.** XGBoost regression of disclosed transfer fee from information knowable before `transfer_date`. `uv run python -m fees` walk-forwards calendar years 2021–2026, trains on `log1p(fee_eur)` for years before `T`, and scores euro MAE on year `T`. Features are age on the transfer day, position, prior-season shrunk goals-added, last Transfermarkt market value dated before the move, and direction into MLS, out of MLS, or between MLS clubs. `contract_months_remaining` stays on the design matrix and is stored null while the source is a current profile. Free and undisclosed fees stay out of the fit. The backtest logs MLflow and does not write `ml.pred_transfer_grades`. `uv run python -m transfer_scores` refits that fee model on paid years before `T` and writes predicted fees.
- **Ex-post grade.** Surplus after the window closes, for disclosed paid moves into MLS and between MLS clubs. ASA goals-added is a regular-season total, so the 12–18 month window is the arrival season and the next completed MLS season. `uv run python -m grades` fits expected window goals-added from the fee, window guaranteed compensation, arrival `roster_designation`, age, position, and direction, training on closed transfer years before `T`. Production surplus is actual buying-club goals-added minus that expectation. Resale is a disclosed sale fee if the buying spell ends inside the window, otherwise the last market value in months 12–18. The composite adds the training-window z-scores of production surplus and the euro resale delta, because goals and euros are different units. A 2024+ null designation is undesignated. A pre-May 2024 designation stays unknown. Free and undisclosed fees stay out. The backtest logs MLflow and does not write `ml.pred_transfer_grades`. `uv run python -m transfer_scores` maps that composite onto `A+` through `F` with percentile cuts fit on closed composites from years before `T`. A cheap fee that consumes a Designated Player slot is not graded like a U22 Initiative signing.
- **Transfer scores.** `uv run python -m transfer_scores` writes `ml.pred_transfer_grades`. One row is one transfer key: `tm_player_id`, `transfer_date`, `from_tm_club_id`, and `to_tm_club_id`. The scored set is every accepted paid MLS-touching transfer and every accepted free arrival into MLS or between MLS clubs, once an earlier paid year exists. A paid row stores `pred_fee_eur` and `ex_ante_surplus_eur` (`pred_fee_eur - fee_eur`). A free arrival stores the predicted fair fee as `fee_avoided_eur` and as `ex_ante_surplus_eur`, because the club paid €0. Free rows stay out of the fee-model training label. Undisclosed fees, free outbound moves, unresolved ids, and quarantined links stay out. `composite_surplus` and `ex_post_grade` are stored only on a closed paid `in` or `intra` row that can be scored from earlier closed years. Open windows, outbound paid rows, free rows, and 2017 closed rows keep a null grade. Letter cuts are the training P90, P75, P50, P25, and P10; a tie takes the higher letter. `shap_explanation` holds the fee SHAP payload and, when the grade model is the boosted fit, the expected-g+ SHAP payload. Fee SHAP is on the `log1p` scale. The 2018 median fallback stores a letter and a null grade SHAP.
- **Explanations.** SHAP values are computed in the batch job and stored as JSONB on the prediction row.

Potential forecasts live in `ml.pred_player_potential`, keyed by `player_id`, `competition_id`, and `T`. Transfer scores live in `ml.pred_transfer_grades`, keyed by the transfer.

### 4. Serving

`api/` is FastAPI with SQLAlchemy and Pydantic. `web/` is Next.js (App Router, TypeScript, Tailwind, Recharts). An MDX blog at `/blog` embeds the same dashboard components. All three read `core` and `ml`. None of them load LightGBM, XGBoost, or SHAP.

Local Postgres is Docker Compose under `infra/`. Production is Vercel for the web app and Neon or Supabase for Postgres. GitHub Actions lints on pull requests and runs the in-season batch weekly.

## ML guardrails

- **Temporal split.** Training rows have `season < T`. Validation rows have `season == T`. Rows with `season > T` are unused for that run. Priors, scalers, and shrinkage targets are fit on the training window only.
- **Minutes shrinkage.** A player under 450 minutes is Empirical-Bayes shrunk toward the positional prior for that competition and season before the rate is ranked or used as a feature. Raw per-90 rates are not a sort key for those players.

## PostgreSQL schemas

League strength is a property of the competition, not a hardcoded MLS branch in the models. `core.dim_competitions.league_strength_factor` rescales cross-league rates. MLS and MLS NEXT Pro are the first two rows; other leagues are additional rows rather than new tables.

### `core`

- `dim_competitions` — `competition_id`, name, `tm_competition_id`, `league_strength_factor`. MLS is `1.0`. MLS NEXT Pro stays null until a later sprint calibrates it.
- `dim_teams` — `team_id`, ASA team id, Transfermarkt club id, names, `competition_id`.
- `dim_players` — canonical `player_id`, display name, birth date, primary position, `link_status`.
- `player_source_ids` — one row per ASA id and per Transfermarkt id, with `match_method` (`override`, `exact_name_dob`, `fuzzy`, `unmatched`), `match_score`, and `review_status` (`accepted` or `quarantined`).

`season` is an integer on the fact rows. There is no `dim_seasons` table.

### `facts`

Source-shaped, except `fact_club_spells`, which is derived from `fact_transfers`. Every resolved source id, including quarantined ones, has a `player_id`. `competition_id` is required on every table below except `fact_market_values`, where a valuation outside MLS is null, and `fact_club_spells`, where a stay outside MLS and MLS NEXT Pro is null.

- `fact_player_season_stats` — goals-added total and components, `xpass`, minutes, position, club, season, and `entity` (`player` or `goalkeeper`).
- `fact_player_salaries` — MLSPA `guaranteed_compensation`, base salary, `mlspa_release`, and `roster_designation` (`u22_initiative`, `homegrown`, `dp`, `tam`). Load attaches the latest roster-profile snapshot dated on or before `mlspa_release` in the same season. ASA salary Parquet stays null. A missing profile root leaves every designation null.
- `fact_transfers` — `fee_eur`, `fee_kind`, clubs, date, `tm_market_value_eur`, and `contract_months_remaining`. Loaded from the DuckDB snapshot plus each scrape transfer day, including profile partitions. A profile row fills a transfer key the snapshot and earlier scrape days do not already have, so a historical fee and the contract at that move stay on the earlier row. A 1 July scrape stand-in is omitted when the same player and clubs have another date. An upcoming profile move keeps its real future date.
- `fact_market_values` — `tm_market_value_eur` and valuation date. Loaded from the DuckDB snapshot, the latest scrape day that wrote squad-page valuations, and one profile scrape-day row for that player and club.
- `fact_player_profile` — one row per player per profile scrape day: current club, `tm_market_value_eur`, `contract_expiration_date`, and `contract_months_remaining` measured from the scrape date.
- `fact_club_spells` — one continuous stay, rebuilt from `fact_transfers` on each load. `end_date` is the next move. A null `end_date` is the current club. A loan is its own spell. A move and its exact reverse on the same date are ignored. A transfer dated after the UTC load day stays in `fact_transfers` and does not close the open spell. A move to Without Club (`515`), Unknown (`75`), Retired (`123`), Career break (`2113`), or Ban (`2077`) closes the stay and does not open one. A same-club contract extension does not. `competition_id` is `mls` or `mlsnp` when the arrival is in that league, and null otherwise. `tm_competition_id` is `MLS1` or `MNP3` for those arrivals.

`contract_months_remaining` lives on `fact_transfers` for the profile at that move, and on `fact_player_profile` for the current contract. There is no `contracts` table. Latest-transfer rows, season In/Out scrape rows, and profile transfer rows load into `fact_transfers`. Squad-page market values load from the latest scrape day that wrote a valuations panel.

Ex-post grading reads `fact_player_salaries` and `fact_transfers` together so cap designation and guaranteed compensation sit beside the fee and the later resale delta.

### `ml`

Batch outputs only. Potential rows are one `player_id`, one `competition_id`, and one prediction season `T`. Transfer-score rows are one transfer key.

- `pred_g_plus_p10`, `pred_g_plus_p50`, `pred_g_plus_p90` from LightGBM.
- `upside_score` is ordered `pred_g_plus_p90 - pred_g_plus_p50` on the horizon-1 forecast.
- `departed` is true on a forward MLS forecast whose open club spell is outside MLS. An open spell is outside MLS when its `competition_id` is not `mls`.
- `ex_ante_surplus_eur` from the XGBoost fair fee versus the observed `fee_eur`. On a free arrival this is the predicted fair fee.
- `fee_avoided_eur` on a free MLS arrival, equal to the predicted fair fee.
- `ex_post_grade` after the window closes, `A+` through `F`, from the S3-02 composite and training-window percentile cuts.
- `shap_explanation` JSONB, precomputed. A transfer-score fee payload explains the `log1p` booster output.

Model binaries stay on local disk and out of git. MLflow's local tracking directory is gitignored.
