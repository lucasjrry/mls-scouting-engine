-- Age-curve delta and minutes velocity on the season-ahead feature row.
-- Age is measured on July 1 of feature_season. The curve uses only season < T.
-- Minutes velocity is MLS and MLS NEXT Pro separately. A competition-season
-- with no regular-season rows is unknown, so those minutes and the velocity
-- that depends on them stay null. A player missing from an observed season is 0.

ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS age_years integer;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS age_curve_per_90 double precision;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS age_curve_delta double precision;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS mls_minutes integer;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS mls_minutes_prev integer;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS mls_minutes_velocity integer;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS mlsnp_minutes integer;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS mlsnp_minutes_prev integer;
ALTER TABLE ml.feat_player_season ADD COLUMN IF NOT EXISTS mlsnp_minutes_velocity integer;
