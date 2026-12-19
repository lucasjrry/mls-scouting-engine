CREATE TABLE IF NOT EXISTS ml.pred_transfer_grades (
    tm_player_id text NOT NULL,
    transfer_date date NOT NULL,
    from_tm_club_id text NOT NULL,
    to_tm_club_id text NOT NULL,
    player_id text NOT NULL REFERENCES core.dim_players (player_id) ON DELETE CASCADE,
    competition_id text NOT NULL,
    season integer NOT NULL,
    direction text NOT NULL,
    fee_kind text NOT NULL,
    fee_eur double precision,
    pred_fee_eur double precision,
    ex_ante_surplus_eur double precision,
    fee_avoided_eur double precision,
    composite_surplus double precision,
    ex_post_grade text,
    shap_explanation jsonb,
    PRIMARY KEY (tm_player_id, transfer_date, from_tm_club_id, to_tm_club_id),
    CONSTRAINT pred_transfer_grades_letter_check CHECK (
        ex_post_grade IS NULL OR ex_post_grade IN ('A+', 'A', 'B', 'C', 'D', 'F')
    )
);

COMMENT ON TABLE ml.pred_transfer_grades IS
    'Walk-forward transfer scores. Letter grades exist only on closed paid MLS arrivals.';
