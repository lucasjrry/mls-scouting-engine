-- Forward MLS forecast whose open club spell is outside MLS.

ALTER TABLE ml.pred_player_potential
    ADD COLUMN IF NOT EXISTS departed boolean NOT NULL DEFAULT false;

COMMENT ON COLUMN ml.pred_player_potential.departed IS
    'True on a forward MLS forecast whose open club spell is outside MLS. An open spell is outside MLS when competition_id is not mls. Completed seasons stay false.';
