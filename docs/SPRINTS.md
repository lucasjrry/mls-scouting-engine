# Sprints

Ten-week plan in five build phases, plus a two-day foundation. Acceptance criteria are the definition of done. Progress is tracked in [STATUS.md](../STATUS.md), not here.

## Sprint 0 (Days 1–2) — Foundation

Repo, agent instructions, living status, local Postgres, and these docs.

Acceptance:

- Git is initialized and Python 3.12 uv projects exist for `pipeline/` and `api/`, with `ruff` and `pytest`.
- `AGENTS.md` locks the stack and the guardrails: temporal split (`train < T`, `val == T`), canonical `player_id`, batch-only inference, and sub-450-minute shrinkage.
- `STATUS.md` exists and is updated at the end of each completed task.
- `infra/` starts Postgres with Docker Compose and creates `core`, `facts`, and `ml`.
- `docs/ARCHITECTURE.md`, `docs/DATA_DICTIONARY.md`, and this file match that stack.

## Phase 1 / Sprint 1 (Weeks 1–2) — Data warehouse and entity resolution

ASA v1 and Transfermarkt land in `facts`. Identities land in `core.dim_players`.

Acceptance:

- S1-01. `itscalledsoccer` loads ASA goals-added components, `xpass`, minutes, MLSPA `guaranteed_compensation`, and `roster_designation` through Pydantic. Each row has `competition_id`.
- S1-02. A DuckDB adapter reads local Transfermarkt Parquet into `fee_eur`, `tm_market_value_eur`, and `contract_months_remaining`.
- S1-03. A BeautifulSoup adapter behind a warm Playwright session (`httpx` optional) fills the same tables for post-July 2026 MLS windows. Callers depend on the adapter interface, not on DuckDB or the browser.
- S1-04. `rapidfuzz` plus `pipeline/config/player_overrides.yaml` writes `core.dim_players`. Overrides beat fuzzy matches. Unmatched players are excluded from later training extracts.
- S1-05. DuckDB snapshot Parquet and scrape Parquet use separate roots (`source=duckdb` and `source=scrape/as_of=<date>`). A scrape does not replace the July 2026 history or an earlier scrape day. The `facts` union of those roots is a later load.

## Phase 2 / Sprint 2 (Weeks 3–4) — Feature store and U21 trajectory

Acceptance:

- Rolling per-90 rates are built only from seasons available at the feature as-of date. ASA goals-added is a player-club-season total, so the v1 window is the previous season. Game-level form is a later pull, not part of this sprint.
- Players under 450 minutes are shrunk toward a positional prior fit on `season < T`.
- `age_curve_delta` compares the shrunk rate with a positional age curve fit on `season < T`. MLS and MLS NEXT Pro minutes velocity are separate series. A competition-season with no rows stays null.
- LightGBM writes `pred_g_plus_p10`, `pred_g_plus_p50`, and `pred_g_plus_p90` for U21 players.
- A test fails if any training row has `season >= T` or any validation row has `season != T`.
- Runs are logged in local MLflow. Model binaries stay out of git.

## Transfer freshness (before Sprint 3)

Runs before fee grading so moves after 6 July 2026 accumulate in `facts`. The latest-transfers command reads the detailed page. It is manual until a later schedule. Squad valuations stay weekly.

Acceptance:

- TF-01. `/major-league-soccer/letztetransfers/wettbewerb/MLS1/plus/1` parses into the existing transfer schema. The command is manual. A daily schedule is deferred, because a GitHub-hosted runner is blocked by Transfermarkt.
- TF-02. Those rows load into `facts.fact_transfers`. A real date from the latest page replaces a 1 July season proxy for the same player and clubs. The full season In/Out scrape remains a weekly reconciliation.
- TF-03. Club spells are derived from `facts.fact_transfers`. A spell is one continuous stay at one club, with the Transfermarkt club, the raw competition id, a mapped `competition_id` for MLS and MLS NEXT Pro, a start date, and an end date. The latest spell has no end date and is the current club. A loan is its own spell. A move to no club closes the previous spell. A same-club contract extension does not open one. Spells for one player do not overlap.
- TF-04. An on-demand profile scrape for one Transfermarkt player id rebuilds that player's spells, current market value, and contract expiry. It runs for each player named on that day's latest-transfers page, and from a manual pull. A social post is only a reason to run the pull.
- TF-05. A forward MLS forecast is marked `departed` when the open spell is outside MLS. An open spell is outside MLS when its `competition_id` is not `mls`. The completed season row stays. A forecast is forward when that competition has no season-stats rows for the prediction season.

## Phase 3 / Sprint 3 (Weeks 5–6) — Transfer valuation and grading

Acceptance:

- XGBoost writes an ex-ante fee and `ex_ante_surplus_eur` using only information from before `transfer_date`. Free MLS arrivals are scored with that paid-fee model, and fee avoided is the predicted fair fee.
- Ex-post grading scores a closed paid MLS arrival from actual goals-added minus expected goals-added for fee, guaranteed compensation, and roster designation, plus the resale delta. The scoring job maps that composite to `A+` through `F` and writes `ml.pred_transfer_grades`.
- SHAP values for both models are stored as `shap_explanation` JSONB on the `ml` row during the batch, not during a request.
- The same temporal split as Sprint 2 applies.

## Before Sprint 4 — data completeness

These tickets sit before the scouting UI. NP-01, DQ-02, and DQ-03 do not block the ex-ante fee model. DQ-01 is done: the grader reads `roster_designation` from the 2024–2026 roster profiles. The July 2026 snapshot has no `MNP3` clubs, and S1-03 scrapes MLS1 only.

Acceptance:

- NP-01. MLS NEXT Pro (`MNP3`) Transfermarkt squad pages land in the existing scrape root. Those clubs are on the club crosswalk. Resolve links the new Transfermarkt ids, copies a Transfermarkt birth date onto `core.dim_players` when the ASA birth date is null, and the load writes the squad-page market values. Players Transfermarkt does not list stay ASA-only.
- DQ-01. `facts.fact_player_salaries.roster_designation` is filled from MLS club roster profiles. DP, TAM, U22 Initiative, and Homegrown are present where the club publishes them.
- DQ-02. A scrape transfer dated 1 July is replaced when a profile pull finds the real date for those clubs. The remaining stand-in rows are only moves whose profile still has no date.
- DQ-03. A Transfermarkt id on a scrape transfer has a `player_id` after the squad refresh or profile pull and the reload. A player Transfermarkt does not list stays unresolved.

## Phase 4 / Sprint 4 (Weeks 7–8) — Serving and scouting MVP

Acceptance:

- FastAPI, SQLAlchemy, and Pydantic return potential quantiles, `upside_score`, `ex_ante_surplus_eur`, and `ex_post_grade` from `ml`. No route loads a model.
- Next.js shows three views: a U21 Wonderkid Radar, a Transfer Steals vs. Overpays scatter plot, and a player tear-sheet.
- Empty `ml` data renders an empty state. The UI does not invent a score.

## Phase 5 / Sprint 5 (Weeks 9–10) — Production and the data science blog

Acceptance:

- `web/` deploys on Vercel. Postgres deploys on Neon or Supabase with the same `core`, `facts`, and `ml` schemas.
- GitHub Actions lints `pipeline/` and `api/` on pull requests and runs the in-season batch weekly.
- `/blog` is MDX and embeds the live Recharts components from the scouting app, reading the same API.

## Sprint 6 (deferred) — Career minutes outside MLS

Parked until Sprint 3 has written basic transfer grades. It does not block Sprints 4–5. One career index gives the quantile model and the ex-ante fee model context about who was trusted abroad. Foreign minutes stay minutes and goals/assists, scaled by league and age. ASA goals-added stays the MLS and MLS NEXT Pro production measure.

Acceptance:

- S6-01. Senior minutes outside MLS and MLS NEXT Pro come from the July 2026 Transfermarkt `appearances` table, for seasons before the forecast and, on a fee row, for seasons before `transfer_date`. A player page is pulled only when that player is missing from the snapshot. Historical arrivals and historical transfers are filled in the same pass.
- S6-02. A fixed league factor (MLS = 1.0) and an age weight for trust scale those minutes. The minutes score rises through the first 900 and levels off near a full season. Youth and reserve competitions contribute 0. The factors are outside priors and are not fit on the MLS seasons being scored. The age weight is separate from `age_curve_delta`.
- S6-03. `senior_minutes_index` is 0 when the lookup found no senior career outside MLS and MLS NEXT Pro, and null when the player was not looked up. `senior_goal_index` is goals and assists per 90 in those minutes times the same league factor, and only after that season clears a few hundred minutes. The same two columns join the fee-model row, using only seasons completed before `transfer_date`.
- S6-04. The birth-class quantile model is refit with the new columns. They stay only if held-out median pinball drops and horizon-1 coverage for 2026 stays near 0.10 / 0.50 / 0.90.
- S6-05. The ex-ante fee model is refit with the new columns. They stay only if held-out euro MAE drops, including on paid moves into MLS.
