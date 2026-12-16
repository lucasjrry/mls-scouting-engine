# Status

Living tracker for solo development. `AGENTS.md` locks the stack. This file locks what is finished. Update it at the end of every completed task.

## Current Phase

Phase 2 / Sprint 2 is complete. Next is transfer freshness, TF-01, so MLS moves after the July 2026 snapshot accumulate before the fee model. Sprint 3 (S3-01) follows that. Sprint 6 stays deferred until the transfer grades are written.

## In Progress

- (none)

## Up Next

- **TF-01.** Parse the MLS latest-transfers page once a day into the existing transfer schema.

## Backlog (Planned Sprints 2–6 Deliverables)

### Transfer freshness (before Sprint 3)

The July 2026 snapshot cannot see a later move, and today's season In/Out scrape is manual and does not load `facts`. This runs first so each new window is in the warehouse before fee grading.

- **TF-01.** Parse `/major-league-soccer/letztetransfers/wettbewerb/MLS1` into the existing transfer schema. Run once a day, year-round, on the current warm Playwright session. This is one page. The thirty squad-page valuation scrape stays on its own cadence.
- **TF-02.** Load those rows into `facts.fact_transfers`. A real date from the latest page replaces a 1 July season proxy for the same player and clubs. The full season In/Out scrape stays a weekly reconciliation. Squad valuations stay weekly.
- **TF-03.** Derive club spells from `facts.fact_transfers`. A spell is one continuous stay at one club: `player_id`, Transfermarkt club id and name, raw Transfermarkt competition id, mapped `competition_id` when the club is MLS or MLS NEXT Pro, start date, and end date. The end date is the next move. The latest spell has no end date and is the current club. A loan is its own spell. A move to no club closes the previous spell. A contract extension at the same club does not open one. Spells for one player do not overlap.
- **TF-04.** On-demand profile scrape for one Transfermarkt player id. Run it for each player named on that day's latest-transfers page, and from a manual pull. Rebuild that player's spells, current market value, and contract expiry from the profile. A social post is only a reason to run the pull. The stored club and date stay Transfermarkt's.
- **TF-05.** When the open spell is outside MLS, mark that player's forward MLS forecast as departed. The completed season row stays.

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

### Sprint 6 — Career minutes outside MLS (deferred)

Parked until Sprint 3 has written basic transfer grades. It does not block Sprints 4–5. The index is context for who was trusted abroad. It is not a second goals-added model.

- **S6-01.** Senior minutes outside MLS and MLS NEXT Pro, from the July 2026 Transfermarkt `appearances` table, for seasons before the forecast. A player page is pulled only when that player is missing from the snapshot. Historical arrivals are filled in the same pass, so the feature is not empty on past seasons and populated only for 2027.
- **S6-02.** A fixed league factor (MLS = 1.0; top European leagues above 1; Liga MX and similar leagues near 1; second divisions below; youth and reserve competitions at 0) and an age weight for trust. A minute at 18 in a league at or above MLS counts more than a minute at 23 in a weak league. This weight is separate from `age_curve_delta`. Minutes rise quickly through the first 900 and level off near a full season. The factors are outside priors and are not fit on the MLS seasons being scored.
- **S6-03.** Write `senior_minutes_index` on the feature row. Store 0 when the lookup ran and there is no senior career outside MLS and MLS NEXT Pro. Store null when the player was not looked up. A second column, `senior_goal_index`, is goals and assists per 90 in those minutes times the same league factor, and only once that season clears a few hundred minutes.
- **S6-04.** Refit the birth-class quantile model with the new columns. Keep them only if held-out median pinball drops and horizon-1 coverage for 2026 stays near 0.10 / 0.50 / 0.90.

## Icebox / Future Ideas

- **Union squad-page market values into `facts`.** Transfer rows are TF-02. Squad valuations still land only under `source=scrape/as_of=<date>/`. The load that unions those value panels, deduped on player, date, and club, is still ahead. Needed before resale-delta features rely on scrape-era market-value changes.
- **In-season form from ASA game rows.** Goals-added in `facts` is one total per player, club, and season. That season snapshot is the v1 feature for a preseason ranking. A true trailing form window needs a later pull with `split_by_games` joined to game dates. Worth doing once ratings should move during the season, not before the first trajectory model.
- **Playing time, then production.** The v1 label exists only when the player later plays at least 450 minutes in the same competition, so a player who loses the role or changes leagues drops out of the sample. A later model can predict that minutes threshold, then goals-added per 90 given they clear it.
- **MLS outcomes for MLS NEXT Pro rows.** Same-competition goals added is the v1 target. Only 146 MLS NEXT Pro U21s later played 450 MLS minutes, which is too thin for a senior-production label. Revisit once that promoted sample is large enough.
- **xPass on the feature row.** xPass is already in `facts` and is not a trajectory feature. A later refit can add per-90 xPass beside goals added.
- **Goalkeeper quantiles.** MLS U21 keepers do not have enough 450-minute labels for a separate P10, P50, and P90 fit. Outfield-only stays the model until that sample grows.
- League-strength factors and ingestion adapters for competitions beyond MLS and MLS NEXT Pro (e.g., Championship, Eredivisie, Liga MX), once `dim_competitions` has real MLS and MLS NEXT Pro rows. The Sprint 6 career index uses snapshot appearances and a fixed factor table. It does not replace those adapters.
- CONCACAF Champions Cup and Leagues Cup minutes/performance integration into workload and trajectory features.
- MLS NEXT Pro (`MNP3`) Transfermarkt scrape (S1-03 is MLS1-only).
- Anything that would score a model inside an HTTP request. Predictions stay batch-only.

## Completed

- **S2-05.** Calibrated quantiles before upside is stored. Each fit is shifted by the alpha-quantile of `label - raw prediction` on the latest training season, then sorted so `P10 ≤ P50 ≤ P90`. Season `T` is not used for the shift. A holdout under 30 rows keeps a zero shift. Raw pinball metrics are unchanged, so they still compare with the earlier runs: held-out median pinball stayed between 0.022 and 0.028. The backtest also logs coverage, the share of validation labels at or below the calibrated prediction. Horizon-1 coverage for 2026 was 0.130 / 0.532 / 0.920 against targets 0.10 / 0.50 / 0.90. The two-year 2024 check was the farthest off, at 0.060 / 0.415 / 0.700. SHAP still explains the raw P50 fit. The rescore wrote the same 4,444 rows, and none has a negative upside. CLI: `uv run python -m potential` and `uv run python -m potential score`.

- **Birth-year classes.** The scouting pool is a birth class, not age on July 1. `birth_year` is the calendar year of birth. A stored season is the year that season ends, and the oldest class is `season - 23`, the players who turn 23 during that year. The 2027 season's oldest class is 2004. The European 2027/28 season ends in 2028 and will be stored as 2028, so its oldest class will be 2005. Missing birth years stay out. `birth_year` is stored on the feature row and the forecast, and it is not a model input. `age_years` remains the July 1 age used by the age curve. The same cutoff is used for training and scoring. The reload kept 11,617 feature rows. The rescore wrote 4,444 forecasts for 2020–2027, including 851 for 2027 (226 MLS, 625 MLS NEXT Pro). The 2004 class in that season is 163 players, and the 2007 class is 139. The walk-forward was logged again: horizon 1 for 2020–2026 and horizon 2 for 2021–2025. Held-out median pinball was between 0.022 and 0.028 goals added per 90. The 2026 one-year run used 1,267 training rows and 361 validation rows, with median pinball 0.026.

- **S2-04.** Horizon-1 scores in `ml.pred_player_potential`. For each as-of season that has earlier labels, the job refits P10, P50, and P90 on horizon-1 labels realized before that season, then scores every U21 outfield row, including players who never reach 450 minutes afterward. Goalkeeper-entity rows and ages over 21 are omitted. `upside_score` is `pred_g_plus_p90 - pred_g_plus_p50` and is not clipped. P50 SHAP is stored as JSONB: `model` `"p50"`, `base_value`, and every model input with `name`, `value` (null when missing), and `shap`, sorted by absolute SHAP. Horizon 2 stays in the MLflow backtest. The quantiles are not calibrated. The load wrote 3,946 rows for prediction seasons 2020–2027, including 761 rows for 2027, which has features and no realized label. One row has a negative upside because the independent fits crossed. A second load wrote the same 3,946 rows. The age cap in this load was later replaced by the birth-year class. CLI: `uv run python -m potential score`.

- **S2-03.** LightGBM quantile regression for U21 outfield trajectory. For an as-of row in season `T`, horizon 1 is raw goals-added per 90 in that same competition during `T`, and horizon 2 is that rate during `T + 1`. The label requires at least 450 minutes in the future season. Players older than 21 and goalkeepers are left out. Training labels are realized before `T`; validation rows are `season = T`. The walk-forward logged 12 MLflow runs: horizon 1 for 2020–2026 and horizon 2 for 2021–2025. Held-out median pinball stayed between 0.024 and 0.031 goals added per 90. The 2026 one-year backtest used 1,103 training rows and 326 validation rows. The backtest does not write `ml.pred_player_potential`. CLI: `uv run python -m potential`.

- **S2-02.** Age-curve delta and minutes velocity on `ml.feat_player_season`. `age_years` is the age on July 1 of the feature season. `age_curve_per_90` is a quadratic of raw goals-added per 90 on age, fit for each competition, entity, and position on seasons before `T` and on players with at least 450 minutes. Thin samples fall back to the position mean, then the competition mean. `age_curve_delta` is the shrunk per-90 minus that curve. `mls_minutes_velocity` is the change in MLS regular-season minutes from the previous season, including debuts that skipped MLS NEXT Pro. `mlsnp_minutes_velocity` is the same difference for MLS NEXT Pro. A competition-season with no regular-season rows stays null, so only a player missing from an observed season is stored as 0. MLS NEXT Pro has no rows before 2022: those 2,619 feature rows keep null MLS NEXT Pro minutes, and all 1,519 feature-season-2022 rows keep a null MLS NEXT Pro velocity. The reload kept 11,617 rows. All 608 rows whose feature season is 2018 have a null MLS velocity. 11,391 rows have an age. CLI remains `uv run python -m features`.

- **S2-01.** Season-ahead per-90 goals-added features in `ml.feat_player_season`. ASA has no match dates, so the 365-day window is the previous season: `season` is the as-of season `T` and the rates describe `T - 1`. Players with at least 450 minutes keep the raw per-90. Players under 450 are shrunk toward a minutes-weighted positional prior fit only on `season < T` and only on players with at least 450 minutes. Priors are separate by competition, entity, and `general_position`. xPass, age, and game-level form stay out of this table. CLI: `uv run python -m features`. The loaded table has 11,617 rows (3,813 shrunk) for as-of seasons 2019–2027. A second load wrote the same 11,617 rows.

- **S1-04.** Entity resolution into `core.dim_players` and an idempotent load of `core` and `facts`. Cascade: YAML override, exact normalized name plus birth date within one day, `token_sort_ratio` >= 90 with that birth-date guard, then `token_sort_ratio` >= 98 with a shared club-season. `pipeline/config/player_overrides.yaml` pins 15 same-birth-date pairs the fuzzy threshold does not accept (Awodesu, Anunga, Emiro/Carlos Garcés, the Jake Davis row that has 2025 minutes, and the William/Ted/Nico/Aziel/Maxi/Jeffrey/Samuel/Gabe/Chris/Santiago/Edward pairs). The duplicate zero-minute Jake Davis ASA id stays quarantined. `pipeline/config/club_crosswalk.yaml` maps all 31 ASA teams; Chivas USA has no Transfermarkt club. Resolve also reads the July 2026 snapshot for players the MLS transfer filter dropped: one exact normalized name and exact birth date, unique in the snapshot. That recovered 413 players and 8,477 valuations (Guzan, Malanda, Petretta, Kevin Long, and others). Darlington Nagbe has no snapshot row. On the current extract the resolver wrote 1,842 exact links, 15 overrides, 60 fuzzy links, 1,724 ASA-only rows, and 79 Transfermarkt-only rows (3,720 players). The audit is `data/audit/unmatched_players.parquet` (1,803 rows, minutes descending). Of 850 players with 2025 minutes, 30 remain unmatched (9,764 minutes), almost all veterans with no snapshot identity or a different given name. Cross-source training joins must filter `core.player_source_ids.review_status = 'accepted'`. CLIs: `uv run python -m resolve` and `uv run python -m load`.

- **Sprint 0 repo.** `git init`, `.gitignore`, `pipeline/` and `api/` uv projects on Python 3.12 with `ruff` and `pytest`. `uv run pytest` and `uv run ruff check .` passed in both.
- **Sprint 0 agent config.** `AGENTS.md` and `.cursor/rules/python-ml.mdc` (`globs: pipeline/**/*.py`, `alwaysApply: false`).
- **Sprint 0 docs, first pass.** `README.md`, `docs/ARCHITECTURE.md`, `docs/DATA_DICTIONARY.md`, `docs/SPRINTS.md`.
- **Sprint 0 docs, stack lock-in.** Rewrote the files above to the full stack, multi-league warehouse, MLS roster economics, and the 10-week / five-phase roadmap. Added this tracker.
- **Sprint 0 Postgres.** `infra/docker-compose.yml` runs `postgres:16-alpine` with database `mls_scouting`, a persistent volume, and `infra/init.sql`. Init creates schemas `core`, `facts`, and `ml` only. `docker compose -f infra/docker-compose.yml config` passed. `.env.example` documents `DATABASE_URL`.
- **S1-01 ASA raw Parquet pull.** `pipeline/ingest/` pulls MLS and MLS NEXT Pro goals-added (outfield + goalkeeper), xPass, players, and teams through `itscalledsoccer`, plus MLS salaries. Writes hive-style Parquet under `data/raw/asa/`. CLI: `uv run python -m ingest pull --competitions mls mlsnp --season-start 2018 --season-end 2026`.
- **S1-02 Transfermarkt DuckDB adapter.** `TransfermarktSource` is the swappable contract (`load_players`, `load_clubs`, `load_transfers`, `load_valuations`). `DuckDBTransfermarktSource` reads the July 2026 `transfermarkt-datasets.duckdb` snapshot, keeps MLS (`MLS1`) and MLS NEXT Pro (`MNP3`) clubs plus anyone who has played in MLS, and writes hive-style Parquet under `data/raw/tm/`. CLI: `uv run python -m ingest tm pull --audit`.
- **S1-03 Transfermarkt HTTP scraper.** `ScrapedTransfermarktSource` implements the same `TransfermarktSource` contract for post-July 2026 MLS windows. Default transport is a warm Playwright Chrome session (reused across club/page navigations) with 3–6s jitter; httpx remains available via `--transport httpx|auto`. BeautifulSoup parses cached HTML into the S1-02 Pydantic schemas. Modes: `tm scrape --mode transfers` (MLS competition tables) and `--mode valuations` (~30 club `plus/1` squad pages). Date-keyed HTML cache under `data/raw/tm/html_cache/`. Mode-scoped Parquet writes do not blank sibling datasets inside that scrape root. MLS club registry in `pipeline/ingest/tm/clubs_mls.yaml`. Offline fixture tests; no live network in pytest.
- **S1-05 Separate Transfermarkt raw roots.** `tm pull` writes `data/raw/tm/source=duckdb/`. `tm scrape` writes `data/raw/tm/source=scrape/as_of=<UTC date>/`. A scrape does not replace the snapshot or an earlier scrape day. `--raw-root` still means the exact directory you pass. The `facts` union of the two roots is still a later load. Existing `data/raw/tm/dataset=*` files from the first snapshot pull were moved under `source=duckdb/`.

### Notes

- System Python on this machine is 3.9. Both projects pin 3.12 and uv has provisioned CPython 3.12.12.
- ASA data is licensed CC BY-SA 4.0.
- `roster_designation` is null in the ASA salary extract. Neither ASA nor the MLSPA guide publishes DP / TAM / U22 / Homegrown. Fill later from MLS club roster profiles.
- MLS NEXT Pro salaries return 404. Salary Parquet is written for `mls` only.
- Fouling is a real outfield goals-added component and is stored as `goals_added_fouling`. Goalkeeper-only actions are kept as separate columns.
- Raw Parquet landings and `data/audit/` are gitignored. Table DDL is `infra/migrations/001_init_tables.sql`, applied by the loader because Docker init does not re-run on an existing volume.
- A second `python -m load` against Docker Postgres left the row counts unchanged at 3,721 players and 30,727 market values, then the Emiro/Carlos Garcés pin reloaded to 3,720 players (the Transfermarkt-only row was absorbed). Source ids stay 5,637. Teams 31, season rows 882, salaries 1,828, transfers 3,635, market values 30,727. The extra source ids and market values are the 413 snapshot players recovered by exact name and birth date, plus 8,477 of their valuations. ASA season stats and salaries on disk were MLS 2025 only at that point. The 2025 xPass file has no pass-distance or completion-over-expected columns, so those fact columns are null until a fresh pull. Twenty salary rows have a null `asa_team_id` and are not loaded; the salary key requires a team. Scrape Parquet is still not unioned into `facts`. Femi Awodesu is linked but the snapshot has no valuation rows for him. Darlington Nagbe is not in the snapshot at all.
- The existing ASA pull was rerun for 2018–2026 (`mls` and `mlsnp`) and reloaded. MLS NEXT Pro goals-added starts in 2022; 2018–2021 are empty. Salaries remain MLS only. After that load: 5,706 players, 7,719 source ids, 62 teams, 11,841 season rows, 13,119 salaries, 3,635 transfers, 30,990 market values. The pull wrote 13,275 salary rows; 156 have a null team and are not loaded. `localhost:5432` now reaches the Docker database; the separate Windows Postgres service is stopped.
- A full live pull across 2018–2026 was not run in this task; fixture and mocked-client tests cover normalization and empty seasons. A live 2025 MLS pull confirmed player reference writes.
- `itscalledsoccer` returns player `season_name` as Polars `Object` (mixed list/str/empty dict). Empty `{}` values are coerced to null in `PlayerRow` before validation.
- `tzdata` is a pipeline dependency so UTC-aware Polars timestamps work on Windows.
- The public Transfermarkt snapshot (`data/external/transfermarkt-datasets.duckdb`) stops on 6 July 2026. `MNP3` is not on that dataset's competition allowlist, so a real `--audit` reports zero MLS NEXT Pro clubs. S1-03 also scrapes MLS1 only; MNP3 remains open.
- `players.contract_expiration_date` is the current profile, not the contract in force on a historical `transfer_date`. Rows carry `contract_source=snapshot_current` from the DuckDB adapter and `contract_source=scrape_current` from the scraper. `contract_months_remaining` is whole months and is null when expiration is missing or already past. Player-level months use the snapshot cutoff 2026-07-06 (DuckDB) or the scrape UTC date. Transfer-level months use `transfer_date`.
- Snapshot `transfer_fee` is null when undisclosed and 0 when free. `fee_eur` is null in both cases; `fee_kind` keeps `fee`, `free`, and `undisclosed`. The snapshot has no loan flag. Scrape fee text maps into the same semantics.
- Club ids are varchar on `clubs` and integer on `transfers`. The adapter compares them as strings.
- Raw Parquet, HTML cache, and the snapshot file stay gitignored. Tests build a tiny DuckDB file and trimmed HTML fixtures; they do not download the public snapshot or hit Transfermarkt.
- DuckDB 2's Polars export imports `pyarrow`, which this project does not depend on. The adapter uses `fetchall` and builds the Polars frame itself.
- Scrape valuations are one point-in-time panel per UTC day under `source=scrape/as_of=<date>/`. They do not replace `source=duckdb/` or an earlier scrape day. Re-running the same UTC day replaces that day's partition. The `facts` union is still ahead.
- Live Playwright fallback needs a one-time `uv run playwright install chromium` from `pipeline/`.
- Transfermarkt fronts AWS WAF (often HTTP 202 + `AwsWafIntegration`) and a Sourcepoint cookie iframe (`Accept & continue`). Live scrapes default to Playwright (httpx alone almost always gets 202). The client keeps one browser session for the run, never caches challenge pages, ignores poisoned/empty kader cache entries, waits for `table.items`, auto-clicks consent (including inside `iframe[title="SP Consent Message"]`), prefers system Chrome, and persists cookies to `data/raw/tm/playwright_state.json`. Stale HTTP 202 after WAF clears no longer rejects real MLS HTML. If headless still fails: `--transport playwright --headed --no-cache --timeout 120`.
- Live MLS transfers HTML uses per-club `div.responsive-table` In/Out tables (not `table.items`) and often omits exact dates; the parser uses those tables and defaults undated rows to `date(saison_id, 7, 1)`. A successful live parse produced 495 transfer rows from the cached 2026 page. Empty parses of HTML that still contains player links now raise instead of overwriting Parquet.
- MLS kader dropdown labels are `saison_id + 1` (UI "2026" → `--season 2025`; `saison_id=2026` is UI "2027" and often returns Yii `No information`). Valuations default season is UTC year − 1. Empty kader grids are not cached, are ignored if already cached, and fail the scrape instead of writing zero-row players/valuations.
