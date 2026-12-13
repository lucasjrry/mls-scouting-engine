-- Season-ahead per-90 goals-added features.
-- season is the as-of season T. Rates describe feature_season, which is T-1.
-- Players under 450 minutes are shrunk toward a positional prior fit on season < T.

CREATE SCHEMA IF NOT EXISTS ml;

CREATE TABLE IF NOT EXISTS ml.feat_player_season (
    player_id text NOT NULL REFERENCES core.dim_players (player_id) ON DELETE CASCADE,
    competition_id text NOT NULL,
    entity text NOT NULL,
    season integer NOT NULL,
    feature_season integer NOT NULL,
    general_position text,
    minutes integer NOT NULL,
    goals_added_per_90_raw double precision,
    goals_added_per_90 double precision,
    goals_added_dribbling_per_90_raw double precision,
    goals_added_dribbling_per_90 double precision,
    goals_added_fouling_per_90_raw double precision,
    goals_added_fouling_per_90 double precision,
    goals_added_interrupting_per_90_raw double precision,
    goals_added_interrupting_per_90 double precision,
    goals_added_passing_per_90_raw double precision,
    goals_added_passing_per_90 double precision,
    goals_added_receiving_per_90_raw double precision,
    goals_added_receiving_per_90 double precision,
    goals_added_shooting_per_90_raw double precision,
    goals_added_shooting_per_90 double precision,
    goals_added_claiming_per_90_raw double precision,
    goals_added_claiming_per_90 double precision,
    goals_added_fielding_per_90_raw double precision,
    goals_added_fielding_per_90 double precision,
    goals_added_handling_per_90_raw double precision,
    goals_added_handling_per_90 double precision,
    goals_added_shotstopping_per_90_raw double precision,
    goals_added_shotstopping_per_90 double precision,
    goals_added_sweeping_per_90_raw double precision,
    goals_added_sweeping_per_90 double precision,
    prior_goals_added_per_90 double precision,
    shrunk boolean NOT NULL,
    PRIMARY KEY (player_id, competition_id, entity, season)
);
