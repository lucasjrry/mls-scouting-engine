-- Calendar birth year, the scouting class. Not a model input.
-- A stored season is the year that season ends. The oldest class for that
-- season is birth_year = season - 23. The 2027/28 European season ends in
-- 2028 and will be stored as 2028.

ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS birth_year integer;
