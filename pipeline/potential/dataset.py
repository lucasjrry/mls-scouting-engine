"""Labeled outfield rows and the walk-forward split.

A feature row with `season` T is the view at the start of season T. Horizon 1
is raw goals-added per 90 during T. Horizon 2 is that rate during T + 1.
Both labels stay in the same competition and use only a future season with at
least 450 minutes.

The scouting pool is a birth-year class. `season` is the year that season ends,
so the oldest class is `season - 23`: those players turn 23 during that year.
The European 2027/28 season ends in 2028 and will be stored as 2028. The 2027
season already in the warehouse ends in 2027, so its oldest class is 2004.
"""

from __future__ import annotations

import polars as pl

from features.rates import MINUTES_THRESHOLD
from ingest.schemas import ACTION_COLUMN, OUTFIELD_ACTIONS

CLASS_MAX_AGE = 23
OUTFIELD_ENTITY = "player"
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
HORIZONS: tuple[int, ...] = (1, 2)
LABEL_COLUMN = "label_goals_added_per_90"
LABEL_SEASON = "label_season"

OUTFIELD_RATE_FEATURES: tuple[str, ...] = tuple(
    f"{ACTION_COLUMN[action]}_per_90" for action in OUTFIELD_ACTIONS
)
NUMERIC_FEATURES: tuple[str, ...] = (
    "goals_added_per_90",
    *OUTFIELD_RATE_FEATURES,
    "age_years",
    "age_curve_delta",
    "minutes",
    "mls_minutes",
    "mls_minutes_prev",
    "mls_minutes_velocity",
    "mlsnp_minutes",
    "mlsnp_minutes_prev",
    "mlsnp_minutes_velocity",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("general_position", "competition_id")
FEATURE_COLUMNS: tuple[str, ...] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
ROW_KEYS: tuple[str, ...] = ("player_id", "competition_id", "entity", "season")


def season_end_year(season: int) -> int:
    """Year the stored season ends.

    Calendar-year seasons end in the same year as their label. A season that
    spans two calendar years is stored as the year it ends, so 2027/28 is 2028.
    """
    return season


def oldest_birth_year(season: int) -> int:
    """Oldest birth class that turns 23 during the year `season` ends."""
    return season_end_year(season) - CLASS_MAX_AGE


def in_birth_class() -> pl.Expr:
    """Rows whose birth year is still in the class for that row's season."""
    return pl.col("birth_year").is_not_null() & (
        pl.col("birth_year") >= pl.col("season") - CLASS_MAX_AGE
    )


def build_labeled_frame(features: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """Keep in-class outfield rows whose future season clears the minutes floor.

    Outcomes are taken from the full frame, including older classes, so a
    player who ages out can still label the previous season.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be 1 or 2, got {horizon}")
    if features.is_empty():
        return features

    outcomes = features.select(
        "player_id",
        "competition_id",
        "entity",
        pl.col("feature_season").alias(LABEL_SEASON),
        pl.col("minutes").alias("_label_minutes"),
        pl.col("goals_added_per_90_raw").alias(LABEL_COLUMN),
    )
    candidates = features.filter(
        (pl.col("entity") == OUTFIELD_ENTITY) & in_birth_class()
    ).with_columns((pl.col("season") + (horizon - 1)).alias(LABEL_SEASON))
    labeled = candidates.join(
        outcomes,
        on=["player_id", "competition_id", "entity", LABEL_SEASON],
        how="inner",
    )
    return (
        labeled.filter(
            (pl.col("_label_minutes") >= MINUTES_THRESHOLD) & pl.col(LABEL_COLUMN).is_not_null()
        )
        .drop("_label_minutes")
        .sort(["season", "competition_id", "player_id"])
    )


def split_labeled(labeled: pl.DataFrame, season: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Train on labels realized before `season`. Validate feature rows from `season`.

    Horizon 2 labels a row with `season + 1`, so a training row must also satisfy
    `label_season < season`. Validation keeps its future label.
    """
    train = labeled.filter((pl.col("season") < season) & (pl.col(LABEL_SEASON) < season))
    validation = labeled.filter(pl.col("season") == season)
    return train, validation


def eligible_seasons(labeled: pl.DataFrame) -> list[int]:
    """Seasons that have both a training set and a labeled validation set."""
    if labeled.is_empty() or "season" not in labeled.columns:
        return []
    seasons = labeled.get_column("season").unique().sort().to_list()
    kept: list[int] = []
    for season in seasons:
        train, validation = split_labeled(labeled, int(season))
        if not train.is_empty() and not validation.is_empty():
            kept.append(int(season))
    return kept
