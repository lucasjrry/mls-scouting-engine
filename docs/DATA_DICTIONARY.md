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
| `goals_added` | Total goals added (g+). |
| `goals_added_dribbling` | Dribbling component of goals added. |
| `goals_added_passing` | Passing component of goals added. |
| `goals_added_receiving` | Receiving component of goals added. |
| `goals_added_shooting` | Shooting component of goals added. |
| `goals_added_interrupting` | Interrupting component of goals added. |
| `xpass` | Expected pass completion (xPass) on the same grain. |
| `minutes` | Minutes played. Rates with `minutes < 450` are Empirical-Bayes shrunk toward the positional prior. |
| `position` | Position used to choose that prior. |
| `player_name` | Display name. Matching input only. |

### MLSPA salaries and roster designation

Grain: one player, one club, one season, one `competition_id`.

| Field | Meaning |
| --- | --- |
| `guaranteed_compensation` | MLSPA guaranteed compensation in USD. This is the cap-cost input to ex-post grading. |
| `base_salary` | Base salary in USD when the release splits it from guaranteed compensation. |
| `roster_designation` | One of `u22_initiative`, `homegrown`, `dp`, `tam`. Ex-post grading treats these as different cap prices for the same fee. |

## Transfermarkt

| Field | Meaning |
| --- | --- |
| `fee_eur` | Reported transfer fee in euros. Null when the move is free, a loan, or undisclosed. |
| `tm_market_value_eur` | Transfermarkt market value in euros, either on the transfer or on a valuation date. |
| `contract_months_remaining` | Whole months left on the contract as of `as_of_date`. |
| `transfer_date` | Date the fee was agreed. Ex-ante features must be knowable before this instant. |
| `as_of_date` | Date a market value or months-remaining figure was observed. |

## ML outputs

Grain: one `player_id`, one `competition_id`, one `prediction_season`.

| Field | Meaning |
| --- | --- |
| `pred_g_plus_p10` | LightGBM P10 prediction of future goals added. |
| `pred_g_plus_p50` | LightGBM P50 prediction of future goals added. |
| `pred_g_plus_p90` | LightGBM P90 prediction of future goals added. |
| `upside_score` | Spread of upside, derived from `pred_g_plus_p90` versus `pred_g_plus_p50`. |
| `ex_ante_surplus_eur` | XGBoost fair fee minus observed `fee_eur`, in euros. Positive means the buyer paid less than the model fee. |
| `ex_post_grade` | Grade after the window closes, combining `ex_ante_surplus_eur`, resale delta, `guaranteed_compensation`, and `roster_designation`. |
| `shap_explanation` | Precomputed SHAP payload as JSONB. Written by the batch job, never by the API. |
