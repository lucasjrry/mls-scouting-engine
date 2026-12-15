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
MIN_CURVE_ROWS = 8
MIN_CURVE_AGES = 3
RATE_METRICS: tuple[str, ...] = ("goals_added", *GOALS_ADDED_ACTION_COLUMNS)
PLAYER_KEYS: tuple[str, ...] = ("player_id", "competition_id", "entity", "season")
_POSITION_KEY = "_position_key"
_CURVE_GROUP = ("competition_id", "entity", _POSITION_KEY, "season")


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
    features = _attach_trajectory(features, seasons, stats)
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
    schema["age_years"] = pl.Int64
    schema["birth_year"] = pl.Int64
    schema["age_curve_per_90"] = pl.Float64
    schema["age_curve_delta"] = pl.Float64
    schema["mls_minutes"] = pl.Int64
    schema["mls_minutes_prev"] = pl.Int64
    schema["mls_minutes_velocity"] = pl.Int64
    schema["mlsnp_minutes"] = pl.Int64
    schema["mlsnp_minutes_prev"] = pl.Int64
    schema["mlsnp_minutes_velocity"] = pl.Int64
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


def _attach_trajectory(
    features: pl.DataFrame,
    seasons: pl.DataFrame,
    stats: pl.DataFrame,
) -> pl.DataFrame:
    """Add age-curve delta and MLS versus MLS NEXT Pro minutes velocity."""
    births = _births(stats)
    aged = _with_age(seasons.join(births, on="player_id", how="left"), "season")
    features = features.join(births, on="player_id", how="left")
    features = _with_age(features, "feature_season")
    features = features.with_columns(
        pl.col("birth_date").dt.year().cast(pl.Int64).alias("birth_year")
    )
    features = _attach_age_curve(features, aged)
    return _attach_minutes(features, seasons).drop("birth_date", strict=False)


def _births(stats: pl.DataFrame) -> pl.DataFrame:
    schema = {"player_id": pl.Utf8, "birth_date": pl.Date}
    if stats.is_empty() or "birth_date" not in stats.columns or "player_id" not in stats.columns:
        return pl.DataFrame(schema=schema)
    return (
        stats.select(
            "player_id",
            pl.col("birth_date").cast(pl.Date, strict=False),
        )
        .unique(subset=["player_id"], keep="first")
    )


def _with_age(frame: pl.DataFrame, season_column: str) -> pl.DataFrame:
    """Age on July 1 of the named season column. Null when birth date is missing."""
    birth = pl.col("birth_date")
    had_birthday = (birth.dt.month() < 7) | ((birth.dt.month() == 7) & (birth.dt.day() <= 1))
    age = pl.col(season_column) - birth.dt.year() - pl.when(had_birthday).then(0).otherwise(1)
    return frame.with_columns(
        pl.when(birth.is_null()).then(None).otherwise(age).cast(pl.Int64).alias("age_years")
    )


def _attach_age_curve(features: pl.DataFrame, aged_seasons: pl.DataFrame) -> pl.DataFrame:
    qualified = aged_seasons.filter(
        (pl.col("minutes") >= MINUTES_THRESHOLD)
        & pl.col("goals_added").is_not_null()
        & pl.col("age_years").is_not_null()
    ).with_columns(_raw_per_90("goals_added").alias("_raw"))
    as_of = features.select("season").unique()
    if qualified.is_empty() or as_of.is_empty():
        return features.with_columns(
            pl.lit(None).cast(pl.Float64).alias("age_curve_per_90"),
            pl.lit(None).cast(pl.Float64).alias("age_curve_delta"),
        )

    history = _with_position_key(qualified).rename({"season": "history_season"})
    usable = history.join(as_of, how="cross").filter(pl.col("history_season") < pl.col("season"))
    coefficients = _curve_coefficients(usable)
    position_mean = usable.group_by(list(_CURVE_GROUP)).agg(pl.col("_raw").mean().alias("_position_mean"))
    competition_mean = usable.group_by(["competition_id", "entity", "season"]).agg(
        pl.col("_raw").mean().alias("_competition_mean")
    )
    attached = (
        features.join(coefficients, on=list(_CURVE_GROUP), how="left")
        .join(position_mean, on=list(_CURVE_GROUP), how="left")
        .join(competition_mean, on=["competition_id", "entity", "season"], how="left")
    )
    curve = (
        pl.when(pl.col("age_years").is_null())
        .then(None)
        .when(pl.col("_curve_a").is_not_null())
        .then(
            pl.col("_curve_a")
            + pl.col("_curve_b") * pl.col("age_years")
            + pl.col("_curve_c") * pl.col("age_years") ** 2
        )
        .when(pl.col("_position_mean").is_not_null())
        .then(pl.col("_position_mean"))
        .otherwise(pl.col("_competition_mean"))
        .alias("age_curve_per_90")
    )
    return attached.with_columns(curve).with_columns(
        pl.when(pl.col("goals_added_per_90").is_null() | pl.col("age_curve_per_90").is_null())
        .then(None)
        .otherwise(pl.col("goals_added_per_90") - pl.col("age_curve_per_90"))
        .alias("age_curve_delta")
    ).drop("_curve_a", "_curve_b", "_curve_c", "_position_mean", "_competition_mean", strict=False)


def _curve_coefficients(usable: pl.DataFrame) -> pl.DataFrame:
    schema = {
        "competition_id": pl.Utf8,
        "entity": pl.Utf8,
        _POSITION_KEY: pl.Utf8,
        "season": pl.Int64,
        "_curve_a": pl.Float64,
        "_curve_b": pl.Float64,
        "_curve_c": pl.Float64,
    }
    if usable.is_empty():
        return pl.DataFrame(schema=schema)
    packed = usable.group_by(list(_CURVE_GROUP)).agg(pl.col("age_years"), pl.col("_raw"))
    rows: list[dict[str, object]] = []
    for record in packed.iter_rows(named=True):
        fit = _fit_quadratic(
            [float(age) for age in record["age_years"]],
            [float(rate) for rate in record["_raw"]],
        )
        if fit is None:
            continue
        rows.append(
            {
                "competition_id": record["competition_id"],
                "entity": record["entity"],
                _POSITION_KEY: record[_POSITION_KEY],
                "season": record["season"],
                "_curve_a": fit[0],
                "_curve_b": fit[1],
                "_curve_c": fit[2],
            }
        )
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def _fit_quadratic(ages: list[float], rates: list[float]) -> tuple[float, float, float] | None:
    """Least-squares quadratic of rate on age. None when the sample is too thin."""
    if len(ages) < MIN_CURVE_ROWS or len(set(ages)) < MIN_CURVE_AGES:
        return None
    powers = [0.0, 0.0, 0.0, 0.0, 0.0]
    targets = [0.0, 0.0, 0.0]
    for age, rate in zip(ages, rates, strict=True):
        power = 1.0
        for degree in range(5):
            powers[degree] += power
            if degree < 3:
                targets[degree] += rate * power
            power *= age
    return _solve_quadratic(powers, targets)


def _solve_quadratic(powers: list[float], targets: list[float]) -> tuple[float, float, float] | None:
    matrix = [
        [powers[0], powers[1], powers[2], targets[0]],
        [powers[1], powers[2], powers[3], targets[1]],
        [powers[2], powers[3], powers[4], targets[2]],
    ]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(matrix[row][column]))
        if abs(matrix[pivot][column]) < 1e-10:
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        scale = matrix[column][column]
        for index in range(column, 4):
            matrix[column][index] /= scale
        for row in range(3):
            if row == column:
                continue
            factor = matrix[row][column]
            for index in range(column, 4):
                matrix[row][index] -= factor * matrix[column][index]
    return matrix[0][3], matrix[1][3], matrix[2][3]


def _attach_minutes(features: pl.DataFrame, seasons: pl.DataFrame) -> pl.DataFrame:
    """Year-over-year MLS and MLS NEXT Pro minutes.

    A competition-season with no regular-season rows is unknown, so those
    minutes and any velocity that needs them stay null. A player who is absent
    from a season that does have rows is stored as 0.
    """
    minutes = _minutes_by_competition(seasons)
    previous = minutes.rename(
        {
            "feature_season": "_prev_season",
            "mls_minutes": "_mls_prev",
            "mlsnp_minutes": "_mlsnp_prev",
        }
    )
    attached = features.with_columns((pl.col("feature_season") - 1).alias("_prev_season"))
    attached = (
        attached.join(minutes, on=["player_id", "entity", "feature_season"], how="left")
        .join(previous, on=["player_id", "entity", "_prev_season"], how="left")
        .join(
            _season_flag(seasons, "mls", "feature_season", "_mls_now"),
            on="feature_season",
            how="left",
        )
        .join(
            _season_flag(seasons, "mls", "_prev_season", "_mls_then"),
            on="_prev_season",
            how="left",
        )
        .join(
            _season_flag(seasons, "mlsnp", "feature_season", "_mlsnp_now"),
            on="feature_season",
            how="left",
        )
        .join(
            _season_flag(seasons, "mlsnp", "_prev_season", "_mlsnp_then"),
            on="_prev_season",
            how="left",
        )
    )
    return (
        attached.with_columns(
            _known_minutes("mls_minutes", "_mls_now"),
            _known_minutes("mlsnp_minutes", "_mlsnp_now"),
            _known_minutes("_mls_prev", "_mls_then", "mls_minutes_prev"),
            _known_minutes("_mlsnp_prev", "_mlsnp_then", "mlsnp_minutes_prev"),
        )
        .with_columns(
            _velocity("mls_minutes", "mls_minutes_prev", "mls_minutes_velocity"),
            _velocity("mlsnp_minutes", "mlsnp_minutes_prev", "mlsnp_minutes_velocity"),
        )
        .drop(
            "_prev_season",
            "_mls_prev",
            "_mlsnp_prev",
            "_mls_now",
            "_mls_then",
            "_mlsnp_now",
            "_mlsnp_then",
            strict=False,
        )
    )


def _season_flag(
    seasons: pl.DataFrame,
    competition_id: str,
    season_name: str,
    flag: str,
) -> pl.DataFrame:
    return (
        seasons.filter(pl.col("competition_id") == competition_id)
        .select(pl.col("season").alias(season_name))
        .unique()
        .with_columns(pl.lit(True).alias(flag))
    )


def _known_minutes(column: str, flag: str, alias: str | None = None) -> pl.Expr:
    return (
        pl.when(pl.col(flag).fill_null(False))
        .then(pl.col(column).fill_null(0))
        .otherwise(None)
        .cast(pl.Int64)
        .alias(alias or column)
    )


def _velocity(current: str, previous: str, alias: str) -> pl.Expr:
    return (
        pl.when(pl.col(current).is_null() | pl.col(previous).is_null())
        .then(None)
        .otherwise(pl.col(current) - pl.col(previous))
        .cast(pl.Int64)
        .alias(alias)
    )


def _minutes_by_competition(seasons: pl.DataFrame) -> pl.DataFrame:
    frames = [
        _one_competition(seasons, "mls", "mls_minutes"),
        _one_competition(seasons, "mlsnp", "mlsnp_minutes"),
    ]
    present = [frame for frame in frames if not frame.is_empty()]
    if not present:
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "entity": pl.Utf8,
                "feature_season": pl.Int64,
                "mls_minutes": pl.Int64,
                "mlsnp_minutes": pl.Int64,
            }
        )
    combined = present[0]
    for frame in present[1:]:
        combined = combined.join(
            frame,
            on=["player_id", "entity", "feature_season"],
            how="full",
            coalesce=True,
        )
    for column in ("mls_minutes", "mlsnp_minutes"):
        if column not in combined.columns:
            combined = combined.with_columns(pl.lit(None).cast(pl.Int64).alias(column))
    return combined


def _one_competition(seasons: pl.DataFrame, competition_id: str, column: str) -> pl.DataFrame:
    return (
        seasons.filter(pl.col("competition_id") == competition_id)
        .select(
            "player_id",
            "entity",
            pl.col("season").alias("feature_season"),
            pl.col("minutes").alias(column),
        )
    )
