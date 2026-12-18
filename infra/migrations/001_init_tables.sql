-- Core and facts tables for resolved players and source rows.
-- Cross-source training joins must filter player_source_ids.review_status = 'accepted'.
-- ASA-only players stay in dim_players so season stats can load.

CREATE SCHEMA IF NOT EXISTS core;
CREATE SCHEMA IF NOT EXISTS facts;
CREATE SCHEMA IF NOT EXISTS ml;

CREATE TABLE IF NOT EXISTS core.dim_competitions (
    competition_id text PRIMARY KEY,
    name text NOT NULL,
    tm_competition_id text,
    league_strength_factor numeric(8, 4)
);

CREATE TABLE IF NOT EXISTS core.dim_teams (
    team_id text PRIMARY KEY,
    competition_id text NOT NULL REFERENCES core.dim_competitions (competition_id),
    team_name text NOT NULL,
    team_short_name text,
    team_abbreviation text,
    asa_team_id text,
    tm_club_id text,
    tm_club_name text,
    CONSTRAINT dim_teams_asa_team_id_key UNIQUE (asa_team_id),
    CONSTRAINT dim_teams_tm_club_id_key UNIQUE (tm_club_id)
);

CREATE TABLE IF NOT EXISTS core.dim_players (
    player_id text PRIMARY KEY,
    display_name text NOT NULL,
    birth_date date,
    primary_position text,
    broad_position text,
    nationality text,
    height_ft double precision,
    height_in double precision,
    weight_lb double precision,
    link_status text NOT NULL,
    CONSTRAINT dim_players_link_status_check CHECK (
        link_status IN ('override', 'exact', 'fuzzy', 'asa_only', 'tm_only')
    )
);

CREATE TABLE IF NOT EXISTS core.player_source_ids (
    source text NOT NULL,
    source_player_id text NOT NULL,
    player_id text NOT NULL REFERENCES core.dim_players (player_id),
    match_method text NOT NULL,
    match_score double precision,
    review_status text NOT NULL,
    PRIMARY KEY (source, source_player_id),
    CONSTRAINT player_source_ids_method_check CHECK (
        match_method IN ('override', 'exact_name_dob', 'fuzzy', 'unmatched')
    ),
    CONSTRAINT player_source_ids_review_check CHECK (
        review_status IN ('accepted', 'quarantined')
    )
);

CREATE TABLE IF NOT EXISTS facts.fact_player_season_stats (
    competition_id text NOT NULL,
    asa_player_id text NOT NULL,
    asa_team_id text NOT NULL,
    season integer NOT NULL,
    stage_name text NOT NULL,
    entity text NOT NULL,
    player_id text REFERENCES core.dim_players (player_id) ON DELETE SET NULL,
    team_id text REFERENCES core.dim_teams (team_id) ON DELETE SET NULL,
    general_position text,
    minutes integer,
    goals_added double precision,
    goals_added_dribbling double precision,
    goals_added_fouling double precision,
    goals_added_interrupting double precision,
    goals_added_passing double precision,
    goals_added_receiving double precision,
    goals_added_shooting double precision,
    goals_added_claiming double precision,
    goals_added_fielding double precision,
    goals_added_handling double precision,
    goals_added_shotstopping double precision,
    goals_added_sweeping double precision,
    xpass double precision,
    pass_completion_percentage double precision,
    passes_completed_over_expected double precision,
    passes_completed_over_expected_p100 double precision,
    avg_distance_yds double precision,
    avg_vertical_distance_yds double precision,
    share_team_touches double precision,
    attempted_passes integer,
    count_games integer,
    pulled_at timestamptz,
    PRIMARY KEY (competition_id, asa_player_id, asa_team_id, season, stage_name, entity)
);

CREATE TABLE IF NOT EXISTS facts.fact_player_salaries (
    competition_id text NOT NULL,
    asa_player_id text NOT NULL,
    asa_team_id text NOT NULL,
    season integer NOT NULL,
    mlspa_release text NOT NULL,
    player_id text REFERENCES core.dim_players (player_id) ON DELETE SET NULL,
    team_id text REFERENCES core.dim_teams (team_id) ON DELETE SET NULL,
    position text,
    base_salary double precision,
    guaranteed_compensation double precision,
    roster_designation text,
    pulled_at timestamptz,
    PRIMARY KEY (competition_id, asa_player_id, asa_team_id, season, mlspa_release)
);

CREATE TABLE IF NOT EXISTS facts.fact_transfers (
    tm_player_id text NOT NULL,
    transfer_date date NOT NULL,
    from_tm_club_id text NOT NULL,
    to_tm_club_id text NOT NULL,
    player_id text REFERENCES core.dim_players (player_id) ON DELETE SET NULL,
    transfer_season text,
    from_club_name text,
    to_club_name text,
    from_competition_id text,
    to_competition_id text,
    competition_id text NOT NULL,
    fee_eur bigint,
    fee_kind text NOT NULL,
    tm_market_value_eur bigint,
    contract_expiration_date date,
    contract_months_remaining integer,
    contract_source text,
    pulled_at timestamptz,
    PRIMARY KEY (tm_player_id, transfer_date, from_tm_club_id, to_tm_club_id)
);

CREATE TABLE IF NOT EXISTS facts.fact_market_values (
    tm_player_id text NOT NULL,
    as_of_date date NOT NULL,
    tm_club_id text NOT NULL,
    player_id text REFERENCES core.dim_players (player_id) ON DELETE SET NULL,
    tm_market_value_eur bigint,
    club_name text,
    competition_id text,
    pulled_at timestamptz,
    PRIMARY KEY (tm_player_id, as_of_date, tm_club_id)
);

-- One continuous stay at a club, derived from fact_transfers. A null end_date is the current club.
CREATE TABLE IF NOT EXISTS facts.fact_club_spells (
    tm_player_id text NOT NULL,
    tm_club_id text NOT NULL,
    start_date date NOT NULL,
    player_id text REFERENCES core.dim_players (player_id) ON DELETE SET NULL,
    club_name text,
    tm_competition_id text,
    competition_id text,
    end_date date,
    PRIMARY KEY (tm_player_id, tm_club_id, start_date),
    CONSTRAINT fact_club_spells_end_after_start CHECK (end_date IS NULL OR end_date >= start_date)
);

CREATE UNIQUE INDEX IF NOT EXISTS fact_club_spells_one_open
    ON facts.fact_club_spells (tm_player_id)
    WHERE end_date IS NULL;

-- Profile scrape: current club, market value, and contract expiry for one player on one scrape day.
CREATE TABLE IF NOT EXISTS facts.fact_player_profile (
    tm_player_id text NOT NULL,
    as_of_date date NOT NULL,
    player_id text REFERENCES core.dim_players (player_id) ON DELETE SET NULL,
    tm_club_id text,
    club_name text,
    competition_id text,
    tm_market_value_eur bigint,
    contract_expiration_date date,
    contract_months_remaining integer,
    pulled_at timestamptz,
    PRIMARY KEY (tm_player_id, as_of_date)
);
