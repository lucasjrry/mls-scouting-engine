"""Per-90 goals-added rates for the season ahead, with low-minute shrinkage.

ASA stores a season, not a match date, so the 365-day window is the previous
season. For as-of season T the rate uses only season T-1. The positional prior
uses every earlier season, and only players with at least 450 minutes.
"""

from __future__ import annotations

import polars as pl

from ingest.asa import REGULAR_SEASON_STAGE
from ingest.normalize import GOALS_ADDED_ACTION_COLUMNS

MINUTES_THRESHOLD = 450
RATE_METRICS: tuple[str, ...] = ("goals_added", *GOALS_ADDED_ACTION_COLUMNS)
PLAYER_KEYS: tuple[str, ...] = ("player_id", "competition_id", "entity", "season")
_POSITION_KEY = "_position_key"


def build_features(stats: pl.DataFrame) -> pl.DataFrame:
    """Build one feature row per player for each as-of season that has a prior season.

    `season` is the as-of season T. The rates describe season T-1. Season T
    itself never enters the rate or the prior.
    """
    seasons = build_player_seasons(stats)
    if seasons.is_empty():
        return _empty_features()

    features = _with_position_key(seasons).rename({"season": "feature_season"}).with_columns(
        (pl.col("feature_season") + 1).alias("season")
    )
    features = features.with_columns(
        [
            _raw_per_90(metric).alias(f"{metric}_per_90_raw")
            for metric in RATE_METRICS
        ]
    )
    features = features.join(
        _positional_priors(seasons),
        on=["competition_id", "entity", _POSITION_KEY, "season"],
        how="left",
    )
    features = features.with_columns(
        [_shrunk_rate(metric) for metric in RATE_METRICS]
        + [
            (
                (pl.col("minutes") < MINUTES_THRESHOLD)
                & pl.col("prior_goals_added_per_90").is_not_null()
            ).alias("shrunk")
        ]
    )
    return features.select(list(_feature_schema())).sort(
        ["season", "competition_id", "entity", "player_id"]
    )


def build_player_seasons(stats: pl.DataFrame) -> pl.DataFrame:
    """Sum regular-season minutes and goals added across clubs."""
    if stats.is_empty() or "player_id" not in stats.columns:
        return _empty_seasons()

    frame = stats
    for metric in RATE_METRICS:
        if metric not in frame.columns:
            frame = frame.with_columns(pl.lit(None).cast(pl.Float64).alias(metric))
    frame = frame.filter(
        (pl.col("stage_name") == REGULAR_SEASON_STAGE)
        & pl.col("player_id").is_not_null()
        & pl.col("minutes").is_not_null()
        & (pl.col("minutes") > 0)
    )
    if frame.is_empty():
        return _empty_seasons()

    ordered = frame.sort(
        ["minutes", "general_position"],
        descending=[True, False],
        nulls_last=True,
    )
    positions = ordered.group_by(list(PLAYER_KEYS), maintain_order=True).agg(
        pl.col("general_position").first().alias("general_position")
    )
    totals = frame.group_by(list(PLAYER_KEYS)).agg(
        pl.col("minutes").sum().alias("minutes"),
        *[pl.col(metric).sum().alias(metric) for metric in RATE_METRICS],
    )
    return totals.join(positions, on=list(PLAYER_KEYS), how="left")


def _positional_priors(seasons: pl.DataFrame) -> pl.DataFrame:
    """Minutes-weighted prior for each as-of season, fit on season < T and 450+ minutes."""
    as_of = seasons.select((pl.col("season") + 1).alias("season")).unique()
    qualified = seasons.filter(pl.col("minutes") >= MINUTES_THRESHOLD)
    if qualified.is_empty():
        return _empty_priors()

    history = _with_position_key(qualified).rename({"season": "history_season"})
    usable = history.join(as_of, how="cross").filter(pl.col("history_season") < pl.col("season"))
    if usable.is_empty():
        return _empty_priors()

    return usable.group_by(["competition_id", "entity", _POSITION_KEY, "season"]).agg(
        [_prior_expr(metric) for metric in RATE_METRICS]
    )


def _raw_per_90(metric: str) -> pl.Expr:
    return pl.col(metric).cast(pl.Float64) / pl.col("minutes").cast(pl.Float64) * 90


def _prior_expr(metric: str) -> pl.Expr:
    weight = pl.when(pl.col(metric).is_not_null()).then(pl.col("minutes")).otherwise(None)
    return (pl.col(metric).sum() / weight.sum() * 90).alias(f"prior_{metric}_per_90")


def _shrunk_rate(metric: str) -> pl.Expr:
    raw = pl.col(f"{metric}_per_90_raw")
    prior = pl.col(f"prior_{metric}_per_90")
    minutes = pl.col("minutes").cast(pl.Float64)
    return (
        pl.when(raw.is_null() | (pl.col("minutes") >= MINUTES_THRESHOLD) | prior.is_null())
        .then(raw)
        .otherwise((minutes * raw + MINUTES_THRESHOLD * prior) / (minutes + MINUTES_THRESHOLD))
        .alias(f"{metric}_per_90")
    )


def _with_position_key(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.col("general_position").fill_null("__missing__").alias(_POSITION_KEY))


def _feature_schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        "player_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "entity": pl.Utf8,
        "season": pl.Int64,
        "feature_season": pl.Int64,
        "general_position": pl.Utf8,
        "minutes": pl.Int64,
    }
    for metric in RATE_METRICS:
        schema[f"{metric}_per_90_raw"] = pl.Float64
        schema[f"{metric}_per_90"] = pl.Float64
    schema["prior_goals_added_per_90"] = pl.Float64
    schema["shrunk"] = pl.Boolean
    return schema


def _empty_features() -> pl.DataFrame:
    return pl.DataFrame(schema=_feature_schema())


def _season_schema() -> dict[str, pl.DataType]:
    return {
        "player_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "entity": pl.Utf8,
        "season": pl.Int64,
        "general_position": pl.Utf8,
        "minutes": pl.Int64,
        **{metric: pl.Float64 for metric in RATE_METRICS},
    }


def _empty_seasons() -> pl.DataFrame:
    return pl.DataFrame(schema=_season_schema())


def _empty_priors() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "competition_id": pl.Utf8,
            "entity": pl.Utf8,
            _POSITION_KEY: pl.Utf8,
            "season": pl.Int64,
            **{f"prior_{metric}_per_90": pl.Float64 for metric in RATE_METRICS},
        }
    )
