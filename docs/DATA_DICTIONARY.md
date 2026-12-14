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
| `roster_designation` | One of `u22_initiative`, `homegrown`, `dp`, `tam`. Not published by ASA or the MLSPA guide. Stored as null until a later roster-profile source fills it. |

## Transfermarkt

| Field | Meaning |
| --- | --- |
| `fee_eur` | Reported transfer fee in euros. Null when the move is free, a loan, or undisclosed. |
| `tm_market_value_eur` | Transfermarkt market value in euros, either on the transfer or on a valuation date. |
| `contract_months_remaining` | Whole months left on the contract as of `as_of_date`. |
| `transfer_date` | Date the fee was agreed. Ex-ante features must be knowable before this instant. |
| `as_of_date` | Date a market value or months-remaining figure was observed. |

## Feature store

`ml.feat_player_season` is the season-ahead feature table. `season` is the as-of season `T`. `feature_season` is `T - 1`. `goals_added_per_90_raw` is the unshrunk rate. `goals_added_per_90` equals that raw rate at 450 minutes or more, and otherwise blends it with `prior_goals_added_per_90`. The same pair of columns exists for each goals-added action. `shrunk` is true when the total rate was blended. xPass is not in this table.

`age_years` is the player's age on July 1 of `feature_season`. `age_curve_per_90` is the expected raw per-90 for that competition, entity, position, and age, fit on seasons before `T`. `age_curve_delta` is the shrunk per-90 minus that curve. `mls_minutes` and `mlsnp_minutes` are regular-season minutes in `feature_season`; the `_prev` columns are the season before that, and `_velocity` is the difference. A competition-season with no regular-season rows leaves that side null, and the velocity is null when either side is null. A player who did not appear in a season that has rows is stored as 0, including a debut that skipped MLS NEXT Pro. MLS NEXT Pro is its own minutes series, not a required path into MLS.

The U21 trajectory fit reads this table and does not write predictions. For an outfield row with `age_years` of 21 or under, horizon 1 is raw `goals_added_per_90` in the same competition during `season`, and horizon 2 is that rate during `season + 1`. The label is kept only when that future season has at least 450 minutes. For prediction season `T`, training labels are realized before `T` and validation rows have `season = T`. Goalkeepers are not in this fit.

## ML outputs

Grain: one `player_id`, one `competition_id`, one `prediction_season`.

| Field | Meaning |
| --- | --- |
| `pred_g_plus_p10` | LightGBM P10 prediction of future goals added. Written by the scoring job, not by training. |
| `pred_g_plus_p50` | LightGBM P50 prediction of future goals added. Written by the scoring job, not by training. |
| `pred_g_plus_p90` | LightGBM P90 prediction of future goals added. Written by the scoring job, not by training. |
| `upside_score` | Spread of upside, derived from `pred_g_plus_p90` versus `pred_g_plus_p50`. |
| `ex_ante_surplus_eur` | XGBoost fair fee minus observed `fee_eur`, in euros. Positive means the buyer paid less than the model fee. |
| `ex_post_grade` | Grade after the window closes, combining `ex_ante_surplus_eur`, resale delta, `guaranteed_compensation`, and `roster_designation`. |
| `shap_explanation` | Precomputed SHAP payload as JSONB. Written by the batch job, never by the API. |
