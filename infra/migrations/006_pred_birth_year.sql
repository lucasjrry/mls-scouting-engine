-- Birth class on the horizon-1 forecast, copied from the feature row.

ALTER TABLE ml.pred_player_potential ADD COLUMN IF NOT EXISTS birth_year integer;
