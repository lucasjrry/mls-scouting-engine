# Data dictionary

Warehouse column names for ingestion and model outputs. ASA JSON keys and Transfermarkt HTML labels are mapped into these names at the Pydantic boundary. Do not join sources on player name. Resolve both to `player_id` first. Every `facts` table includes `competition_id`. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Keys

| Field | Meaning |
| --- | --- |
| `player_id` | Canonical id in `core.dim_players`. Required once a row is allowed into a model join. |
| `competition_id` | League key. Initial values are MLS and MLS NEXT Pro. |
| `asa_player_id` | American Soccer Analysis player id. Not `player_id`. |
| `tm_player_id` | Transfermarkt player id. Not `player_id`. |
| `season` | Integer season. For prediction season `T`, training uses `season < T` and validation uses `season == T`. |
| `prediction_season` | The `T` stored on `ml` rows. |

## American Soccer Analysis

Player-season grain unless the extract is already one row per player and season.

| Field | Meaning |
| --- | --- |
| `goals_added` | Total goals added (g+), sum of `goals_added_raw` action components. |
| `goals_added_dribbling` | Dribbling component of goals added. |
| `goals_added_fouling` | Fouling component of goals added (outfield). |
| `goals_added_passing` | Passing component of goals added. |
| `goals_added_receiving` | Receiving component of goals added. |
| `goals_added_shooting` | Shooting component of goals added. |
| `goals_added_interrupting` | Interrupting component of goals added. |
| `goals_added_claiming` | Goalkeeper claiming component. Null for outfield rows. |
| `goals_added_fielding` | Goalkeeper fielding component. Null for outfield rows. |
| `goals_added_handling` | Goalkeeper handling component. Null for outfield rows. |
| `goals_added_shotstopping` | Goalkeeper shotstopping component. Null for outfield rows. |
| `goals_added_sweeping` | Goalkeeper sweeping component. Null for outfield rows. |
| `xpass` | Expected pass completion (`xpass_completion_percentage`, 0–1). |
| `pass_completion_percentage` | Observed pass completion rate (0–1). |
| `passes_completed_over_expected` | Completed passes above or below xPass expectation. |
| `passes_completed_over_expected_p100` | Same, per 100 attempted passes. |
| `avg_distance_yds` | Average pass distance in yards. |
| `avg_vertical_distance_yds` | Average vertical (upfield) pass distance in yards. |
| `share_team_touches` | Player share of team touches (0–1). |
| `attempted_passes` | Pass attempts in the extract window. |
| `count_games` | Games in the extract window. |
| `minutes` | Minutes played. Rates with `minutes < 450` are Empirical-Bayes shrunk toward the positional prior. |
| `position` | Position used to choose that prior (`general_position` on ASA stats). |
| `player_name` | Display name from the players reference extract. Matching input only. |

Outfield and goalkeeper goals-added come from separate ASA routes and are stored with `entity` = `player` or `goalkeeper`. Use `goals_added_raw`, never `goals_added_above_avg`.

### MLSPA salaries and roster designation

Grain: one player, one club, one season, one `competition_id`, one `mlspa_release`. MLS only. MLS NEXT Pro has no public salary route.

| Field | Meaning |
| --- | --- |
| `guaranteed_compensation` | MLSPA guaranteed compensation in USD. This is the cap-cost input to ex-post grading. |
| `base_salary` | Base salary in USD when the release splits it from guaranteed compensation. |
| `mlspa_release` | MLSPA release date for the row. Keep every release; do not collapse a season. |
| `roster_designation` | One of `u22_initiative`, `homegrown`, `dp`, `tam`. ASA salary Parquet stores null. `python -m load` fills the column from official MLS club roster profile PDFs. Each MLSPA release takes the latest profile dated on or before that release in the same season. A release before the first snapshot of its season stays null. Seasons 2018–2023 stay null. Homegrown is filled only when the profile designation cell prints `Homegrown Player`. |

## MLS club roster profiles

Official league PDFs, one file per snapshot. Raw Parquet lands in `data/raw/mls/roster_profiles/as_of=<date>/`. The printed as-of date is the snapshot date. The February 2025 roster-compliance PDF prints 3 March 2025.

| Field | Meaning |
| --- | --- |
| `as_of_date` | Date printed on the club page. |
| `season` | Calendar year of `as_of_date`. |
| `club_header` | Club name printed on the profile. Mapped to `asa_team_id` in `pipeline/config/roster_profile_snapshots.yaml`. |
| `player_name` | Name printed on the roster row. Matching input only. |
| `raw_designation` | Designation cell as printed, including blank, `Generation adidas`, and professional-development labels. |
| `roster_designation` | Mapped label: `Designated Player` and `Young Designated Player` → `dp`, `U22 Initiative` → `u22_initiative`, `TAM Player` → `tam`, `Homegrown Player` → `homegrown`. Any other label stays null. A dual label keeps the cap label. |
| `roster_slot` | `senior`, `supplemental`, `spot_31`, or `off_roster`. |

Profile names match ASA ids inside one club and season. Exact normalized name wins, then a unique fuzzy match. Ambiguous and unmatched names stay in `data/audit/unmatched_roster_profiles.parquet`. Optional pins live in `pipeline/config/roster_overrides.yaml`. Model joins use `asa_player_id`, never display name.

## Transfermarkt

| Field | Meaning |
| --- | --- |
| `fee_eur` | Reported transfer fee in euros. Null when the move is free, a loan, or undisclosed. |
| `tm_market_value_eur` | Transfermarkt market value in euros, either on the transfer or on a valuation date. |
| `contract_months_remaining` | Whole months left on the contract as of `as_of_date`. On `fact_player_profile`, `as_of_date` is the profile scrape day. |
| `transfer_date` | Date the fee was agreed. Ex-ante features must be knowable before this instant. |
| `as_of_date` | Date a market value or months-remaining figure was observed. |

`facts.fact_market_values` keeps the snapshot history, the latest squad-page scrape panel, and any profile scrape-day value. A later row wins on the same player, date, and club.

A profile transfer row is stored only when `fact_transfers` does not already have that player, date, and club pair. The current contract from the profile scrape lives on `facts.fact_player_profile`, which is the current club, market value, and contract expiry from a profile scrape. The primary key is `tm_player_id` and `as_of_date`. One row is stored per player per scrape day. `tm_club_id` is the profile club. `contract_months_remaining` is whole months from the scrape date until `contract_expiration_date`, and null when the expiry is missing or already past. `player_id` is null when the Transfermarkt id is unresolved.

`facts.fact_club_spells` is one continuous stay at one Transfermarkt club, rebuilt from `fact_transfers` on each load. The primary key is `tm_player_id`, `tm_club_id`, and `start_date`. `end_date` is the next move. The latest spell has a null `end_date` and is the current club. A stay ends on the day the next one starts, so spells for one player do not overlap. A loan is its own spell. A same-club contract extension does not open one. A move and its exact reverse on the same date are ignored. A transfer dated after the UTC load day stays in `fact_transfers` and does not close the open spell. A move to Without Club, Unknown, Retired, Career break, or Ban closes the open spell and does not open one. The origin club of a player's first move is not a spell. `player_id` is null when the Transfermarkt id is unresolved. `competition_id` is `mls` or `mlsnp` when the arrival was in that league, and null otherwise. `tm_competition_id` is `MLS1` or `MNP3` for those arrivals, and null for every other league.

## Feature store

`ml.feat_player_season` is the season-ahead feature table. `season` is the as-of season `T`. `feature_season` is `T - 1`. `goals_added_per_90_raw` is the unshrunk rate. `goals_added_per_90` equals that raw rate at 450 minutes or more, and otherwise blends it with `prior_goals_added_per_90`. The same pair of columns exists for each goals-added action. `shrunk` is true when the total rate was blended. xPass is not in this table.

`age_years` is the player's age on July 1 of `feature_season`. `birth_year` is the calendar year of the birth date and is the scouting class. It is not a model input. `age_curve_per_90` is the expected raw per-90 for that competition, entity, position, and age, fit on seasons before `T`. `age_curve_delta` is the shrunk per-90 minus that curve. `mls_minutes` and `mlsnp_minutes` are regular-season minutes in `feature_season`; the `_prev` columns are the season before that, and `_velocity` is the difference. A competition-season with no regular-season rows leaves that side null, and the velocity is null when either side is null. A player who did not appear in a season that has rows is stored as 0, including a debut that skipped MLS NEXT Pro. MLS NEXT Pro is its own minutes series, not a required path into MLS.

The trajectory backtest reads this table and does not write predictions. A stored `season` is the year that season ends. The pool is every outfield row whose `birth_year` is at least `season - 23`, so the oldest class turns 23 during that year. The 2027 season ends in 2027 and its oldest class is 2004. The European 2027/28 season ends in 2028 and will be stored as 2028, which moves the oldest class to 2005. A missing birth year stays out. Horizon 1 is raw `goals_added_per_90` in the same competition during `season`, and horizon 2 is that rate during `season + 1`. The label is kept only when that future season has at least 450 minutes. For prediction season `T`, training labels are realized before `T` and validation rows have `season = T`. Goalkeepers are not in this fit. The stored forecast is horizon 1 only. Horizon 2 stays in the MLflow backtest.

The ex-ante fee backtest builds one row per disclosed paid transfer. `season` is the calendar year of `transfer_date`. Training rows have `season < T` and validation rows have `season == T`. `age_years` is whole years from birth date to `transfer_date`. Position is the matched feature-row `general_position`, else `dim_players.primary_position`. `goals_added_per_90`, `minutes`, and `shrunk` come from `ml.feat_player_season` for that transfer year, preferring the MLS row when both MLS and MLS NEXT Pro exist. Those rates describe the previous completed season and stay null when the player has no such row. `tm_market_value_eur` is the last `facts.fact_market_values` value with `as_of_date < transfer_date`. `contract_months_remaining` is stored null when `contract_source` is a current profile. `direction` is `in`, `out`, or `intra`. The label is `log1p(fee_eur)`. The backtest does not write predicted fees.

The ex-post grade backtest builds one row per disclosed paid arrival at an MLS club, inbound or intra-MLS, once `transfer_date + 18 months` has passed and the next MLS season exists in `facts.fact_player_season_stats`. Free, undisclosed, unresolved, and outbound rows stay out. `actual_gplus` is the sum of MLS regular-season `goals_added` at the buying club in the arrival season and the next season. A missing club-season row is 0 when that MLS season exists. Window `guaranteed_compensation` is the latest buying-club release in each of those two seasons, summed, ignoring a release dated after the window. Arrival `roster_designation` is the first buying-club release on or after `transfer_date`. `designation_known` is false when that release is before 1 May 2024. Resale value is the disclosed sale fee when the buying spell ends inside the window on that paid move, else the last market value dated in months 12–18. Expected goals-added is fit on closed years before `T`. The composite surplus is the sum of the training-window z-scores of `actual_gplus - expected_gplus` and the euro resale delta. The backtest does not write `ml.pred_transfer_grades`.

The transfer scoring job writes `ml.pred_transfer_grades`. Grain: one `tm_player_id`, one `transfer_date`, one `from_tm_club_id`, one `to_tm_club_id`. A scored row is an accepted paid MLS-touching transfer, or an accepted free arrival into MLS or between MLS clubs, in a year that has at least one earlier paid training row. Undisclosed fees, free outbound moves, unresolved ids, and quarantined links stay out. The fee model for year `T` is fit on paid rows with `season < T`. Free rows are scored and stay out of that training label. `pred_fee_eur` is the euro prediction. On a paid row, `ex_ante_surplus_eur` is `pred_fee_eur - fee_eur`, and `fee_avoided_eur` is null. On a free arrival, `fee_eur` is null, and both `fee_avoided_eur` and `ex_ante_surplus_eur` are the predicted fair fee. `composite_surplus` and `ex_post_grade` are filled only when the paid `in` or `intra` window is closed and earlier closed grades exist. The letter uses training-composite percentiles from years before `T`: `A+` at or above P90, `A` at or above P75, `B` at or above P50, `C` at or above P25, `D` at or above P10, and `F` below P10. A tie takes the higher letter. Open windows, outbound paid rows, free rows, and closed 2017 rows keep a null grade. `shap_explanation` stores `fee` and `grade` payloads. Fee SHAP explains the `log1p` booster output, not the euro prediction. `grade` is null when no letter is stored, and also when that year used the designation-median fallback.

## ML outputs

Potential grain: one `player_id`, one `competition_id`, one `prediction_season`. That row is the one-year forecast: goals-added per 90 in the same competition during `prediction_season`. `prediction_season` is the feature row's as-of season. The scoring job writes every in-class outfield row for that season, including players who never reach 450 minutes afterward, and stores that row's `birth_year`. Goalkeepers and birth years older than `prediction_season - 23` are omitted. A missing birth year stays out. Each quantile is then shifted by the alpha-quantile of `label - raw prediction` on the latest training season, and the three values are sorted so `P10 ≤ P50 ≤ P90`. Season `T` is not used for that shift. A holdout under 30 rows, or a single training season, keeps a zero shift. SHAP explains the raw P50 fit, which can differ from the stored P50 by the shift and the sort. `departed` is refreshed after scoring and after each warehouse load.

| Field | Meaning |
| --- | --- |
| `birth_year` | Calendar birth class copied from the feature row. Players in the same year are the comparison group. |
| `pred_g_plus_p10` | Calibrated, ordered P10 of horizon-1 goals added per 90. Written by the scoring job, not by training. |
| `pred_g_plus_p50` | Calibrated, ordered P50 of horizon-1 goals added per 90. Written by the scoring job, not by training. |
| `pred_g_plus_p90` | Calibrated, ordered P90 of horizon-1 goals added per 90. Written by the scoring job, not by training. |
| `upside_score` | Ordered `pred_g_plus_p90 - pred_g_plus_p50`. The score is zero or positive. |
| `departed` | True on a forward MLS forecast whose open club spell is outside MLS. A forecast is forward when that competition has no season-stats rows for `prediction_season`. An open spell counts as outside MLS when its `competition_id` is not `mls`, including MLS NEXT Pro and a null competition. Completed seasons, MLS NEXT Pro forecast rows, a missing open spell, and an open MLS spell stay false. The quantiles stay on the row. |
| `shap_explanation` | Precomputed SHAP payload, as JSONB. Written by the batch job, never by the API. A potential row stores one object: `model` is `"p50"`, `base_value` is the explainer's expected value, and `features` lists every model input with `name`, the row's `value` (`null` when missing), and `shap`, sorted by absolute SHAP descending. |

Transfer-score grain: one `tm_player_id`, one `transfer_date`, one `from_tm_club_id`, one `to_tm_club_id`. That row is one accepted paid MLS-touching transfer or one accepted free MLS arrival.

| Field | Meaning |
| --- | --- |
| `pred_fee_eur` | Walk-forward XGBoost fair fee in euros, written by the transfer scoring job. |
| `ex_ante_surplus_eur` | XGBoost fair fee minus observed `fee_eur`, in euros. Positive means the buyer paid less than the model fee. On a free arrival the observed fee is €0, so this equals the predicted fair fee. |
| `fee_avoided_eur` | Predicted fair fee on a free MLS arrival. Null on a paid row. |
| `composite_surplus` | S3-02 walk-forward composite on a closed paid MLS arrival. Null when the window is open, the move is outbound or free, or no earlier closed grade year exists. |
| `ex_post_grade` | Letter grade after the window closes: `A+`, `A`, `B`, `C`, `D`, or `F`. Null in the same cases as `composite_surplus`. The fee residual `ex_ante_surplus_eur` is not an input to that composite. |
| `shap_explanation` | Precomputed SHAP payload, as JSONB. Written by the batch job, never by the API. A transfer-score row stores `fee` in the same feature shape as the potential payload, plus `grade` in that shape when a boosted expected-g+ fit produced the letter. Fee SHAP values are on the `log1p` scale. `grade` is null when the letter is null or the year used the median fallback. |
