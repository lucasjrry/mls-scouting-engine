CREATE TABLE IF NOT EXISTS ml.pred_player_potential (
    player_id text NOT NULL REFERENCES core.dim_players (player_id) ON DELETE CASCADE,
    competition_id text NOT NULL,
    prediction_season integer NOT NULL,
    birth_year integer,
    pred_g_plus_p10 double precision,
    pred_g_plus_p50 double precision,
    pred_g_plus_p90 double precision,
    upside_score double precision,
    shap_explanation jsonb,
    PRIMARY KEY (player_id, competition_id, prediction_season)
);

COMMENT ON TABLE ml.pred_player_potential IS
    'Horizon-1 U21 outfield goals-added per 90 forecasts. Raw quantiles, before calibration.';
