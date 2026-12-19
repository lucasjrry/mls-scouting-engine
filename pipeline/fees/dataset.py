"""Leak-free paid-fee rows for the ex-ante transfer fee model.

A fee row is knowable at `transfer_date`. Features use only information from
before that instant. The label is `log1p(fee_eur)` on a disclosed paid fee.
`season` is the calendar year of `transfer_date`.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from ingest.tm.constants import (
    CONTRACT_SOURCE,
    CONTRACT_SOURCE_PROFILE,
    CONTRACT_SOURCE_SCRAPE,
)
from resolve.entity_matcher import REVIEW_ACCEPTED, SOURCE_TM

FEE_KIND = "fee"
FREE_KIND = "free"
OUTFIELD_ENTITY = "player"
MLS = "mls"
MLSNP = "mlsnp"
LABEL_COLUMN = "label_log_fee"
FEE_COLUMN = "fee_eur"
SEASON_COLUMN = "season"

CURRENT_CONTRACT_SOURCES: tuple[str, ...] = (
    CONTRACT_SOURCE,
    CONTRACT_SOURCE_SCRAPE,
    CONTRACT_SOURCE_PROFILE,
)
BACKTEST_YEARS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)

NUMERIC_FEATURES: tuple[str, ...] = (
    "age_years",
    "goals_added_per_90",
    "minutes",
    "shrunk",
    "tm_market_value_eur",
    "contract_months_remaining",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("position", "direction")
FEATURE_COLUMNS: tuple[str, ...] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
ROW_KEYS: tuple[str, ...] = (
    "tm_player_id",
    "transfer_date",
    "from_tm_club_id",
    "to_tm_club_id",
)

TRANSFER_COLUMNS: tuple[str, ...] = (
    "tm_player_id",
    "player_id",
    "transfer_date",
    "from_tm_club_id",
    "to_tm_club_id",
    "from_competition_id",
    "to_competition_id",
    "competition_id",
    "fee_eur",
    "fee_kind",
    "contract_months_remaining",
    "contract_source",
)
PLAYER_COLUMNS: tuple[str, ...] = ("player_id", "birth_date", "primary_position")
SOURCE_ID_COLUMNS: tuple[str, ...] = (
    "source",
    "source_player_id",
    "player_id",
    "review_status",
)
FEATURE_READ_COLUMNS: tuple[str, ...] = (
    "player_id",
    "competition_id",
    "entity",
    "season",
    "general_position",
    "minutes",
    "goals_added_per_90",
    "shrunk",
)
MARKET_VALUE_COLUMNS: tuple[str, ...] = (
    "tm_player_id",
    "as_of_date",
    "tm_market_value_eur",
)


def build_labeled_frame(
    transfers: pl.DataFrame,
    players: pl.DataFrame,
    source_ids: pl.DataFrame,
    features: pl.DataFrame,
    market_values: pl.DataFrame,
    *,
    as_of: date,
) -> pl.DataFrame:
    """Paid, resolved, accepted transfers with pre-fee features.

    Free and undisclosed fees stay out. A current-profile contract stores null
    months. A valuation on or after `transfer_date` does not enter the feature.
    """
    paid = _paid_transfers(transfers, as_of=as_of)
    featured = _with_fee_features(paid, players, source_ids, features, market_values)
    if featured.is_empty():
        return _empty_labeled()
    return (
        featured.with_columns(pl.col(FEE_COLUMN).cast(pl.Float64).log1p().alias(LABEL_COLUMN))
        .select(
            [
                *ROW_KEYS,
                "player_id",
                "competition_id",
                SEASON_COLUMN,
                FEE_COLUMN,
                "fee_kind",
                LABEL_COLUMN,
                *FEATURE_COLUMNS,
            ]
        )
        .sort(["season", "player_id", "transfer_date"])
    )


def build_free_arrival_frame(
    transfers: pl.DataFrame,
    players: pl.DataFrame,
    source_ids: pl.DataFrame,
    features: pl.DataFrame,
    market_values: pl.DataFrame,
    *,
    as_of: date,
) -> pl.DataFrame:
    """Accepted free arrivals into MLS or between MLS clubs, with pre-transfer features.

    These rows are scored later. They stay out of the paid-fee training label.
    """
    free = _free_arrivals(transfers, as_of=as_of)
    featured = _with_fee_features(free, players, source_ids, features, market_values)
    if featured.is_empty():
        return _empty_free_arrivals()
    return (
        featured.filter(pl.col("direction").is_in(["in", "intra"]))
        .with_columns(pl.lit(None).cast(pl.Float64).alias(FEE_COLUMN))
        .select(
            [
                *ROW_KEYS,
                "player_id",
                "competition_id",
                SEASON_COLUMN,
                FEE_COLUMN,
                "fee_kind",
                *FEATURE_COLUMNS,
            ]
        )
        .sort(["season", "player_id", "transfer_date"])
    )


def split_labeled(labeled: pl.DataFrame, season: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Train on transfer years before `season`. Validate transfer year `season`."""
    train = labeled.filter(pl.col(SEASON_COLUMN) < season)
    validation = labeled.filter(pl.col(SEASON_COLUMN) == season)
    return train, validation


def eligible_seasons(labeled: pl.DataFrame) -> list[int]:
    """Backtest years that have both a training set and a labeled validation set."""
    if labeled.is_empty() or SEASON_COLUMN not in labeled.columns:
        return []
    kept: list[int] = []
    for season in BACKTEST_YEARS:
        train, validation = split_labeled(labeled, season)
        if not train.is_empty() and not validation.is_empty():
            kept.append(season)
    return kept


def _paid_transfers(transfers: pl.DataFrame, *, as_of: date) -> pl.DataFrame:
    if transfers.is_empty():
        return transfers
    frame = transfers
    missing = [name for name in TRANSFER_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"transfers missing columns: {missing}")
    return (
        frame.filter(
            (pl.col("fee_kind") == FEE_KIND)
            & pl.col(FEE_COLUMN).is_not_null()
            & pl.col("player_id").is_not_null()
            & pl.col("transfer_date").is_not_null()
            & (pl.col("transfer_date") <= as_of)
        )
        .with_columns(pl.col("transfer_date").dt.year().alias(SEASON_COLUMN))
        .select([*TRANSFER_COLUMNS, SEASON_COLUMN])
    )


def _free_arrivals(transfers: pl.DataFrame, *, as_of: date) -> pl.DataFrame:
    if transfers.is_empty():
        return transfers
    frame = transfers
    missing = [name for name in TRANSFER_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"transfers missing columns: {missing}")
    return (
        frame.filter(
            (pl.col("fee_kind") == FREE_KIND)
            & pl.col("player_id").is_not_null()
            & pl.col("transfer_date").is_not_null()
            & (pl.col("transfer_date") <= as_of)
            & (pl.col("to_competition_id") == MLS)
        )
        .with_columns(pl.col("transfer_date").dt.year().alias(SEASON_COLUMN))
        .select([*TRANSFER_COLUMNS, SEASON_COLUMN])
    )


def _with_fee_features(
    rows: pl.DataFrame,
    players: pl.DataFrame,
    source_ids: pl.DataFrame,
    features: pl.DataFrame,
    market_values: pl.DataFrame,
) -> pl.DataFrame:
    if rows.is_empty():
        return rows
    accepted = _accepted_tm_ids(source_ids)
    linked = rows.join(accepted, on=["player_id", "tm_player_id"], how="inner")
    if linked.is_empty():
        return linked
    with_players = linked.join(_player_rows(players), on="player_id", how="left")
    with_features = with_players.join(
        _preferred_features(features),
        on=["player_id", "season"],
        how="left",
    )
    valued = _attach_prior_value(with_features, market_values)
    return valued.with_columns(
        [
            _age_years().alias("age_years"),
            pl.coalesce(["general_position", "primary_position"]).alias("position"),
            _direction().alias("direction"),
            _honest_contract_months().alias("contract_months_remaining"),
            pl.col("shrunk").cast(pl.Float64),
            pl.col("minutes").cast(pl.Float64),
            pl.col("tm_market_value_eur").cast(pl.Float64),
        ]
    )


def _accepted_tm_ids(source_ids: pl.DataFrame) -> pl.DataFrame:
    if source_ids.is_empty():
        return pl.DataFrame(schema={"player_id": pl.Utf8, "tm_player_id": pl.Utf8})
    return (
        source_ids.filter(
            (pl.col("source") == SOURCE_TM) & (pl.col("review_status") == REVIEW_ACCEPTED)
        )
        .select(
            [
                pl.col("player_id"),
                pl.col("source_player_id").alias("tm_player_id"),
            ]
        )
        .unique()
    )


def _player_rows(players: pl.DataFrame) -> pl.DataFrame:
    if players.is_empty():
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "birth_date": pl.Date,
                "primary_position": pl.Utf8,
            }
        )
    return players.select(list(PLAYER_COLUMNS)).unique(subset=["player_id"])


def _preferred_features(features: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "player_id": pl.Utf8,
            "season": pl.Int64,
            "general_position": pl.Utf8,
            "minutes": pl.Int64,
            "goals_added_per_90": pl.Float64,
            "shrunk": pl.Boolean,
        }
    )
    if features.is_empty():
        return empty
    outfield = features.filter(pl.col("entity") == OUTFIELD_ENTITY)
    if outfield.is_empty():
        return empty
    return (
        outfield.with_columns(
            pl.when(pl.col("competition_id") == MLS)
            .then(0)
            .when(pl.col("competition_id") == MLSNP)
            .then(1)
            .otherwise(2)
            .alias("_preference")
        )
        .sort(["player_id", "season", "_preference"])
        .unique(subset=["player_id", "season"], keep="first")
        .select(
            [
                "player_id",
                "season",
                "general_position",
                "minutes",
                "goals_added_per_90",
                "shrunk",
            ]
        )
    )


def _attach_prior_value(transfers: pl.DataFrame, market_values: pl.DataFrame) -> pl.DataFrame:
    values = _collapsed_values(market_values)
    ordered = transfers.sort(["tm_player_id", "transfer_date"])
    if values.is_empty():
        return ordered.with_columns(pl.lit(None).cast(pl.Int64).alias("tm_market_value_eur"))
    joined = ordered.join_asof(
        values,
        left_on="transfer_date",
        right_on="as_of_date",
        by="tm_player_id",
        strategy="backward",
        allow_exact_matches=False,
        check_sortedness=False,
    )
    return joined.drop("as_of_date") if "as_of_date" in joined.columns else joined


def _collapsed_values(market_values: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "tm_player_id": pl.Utf8,
            "as_of_date": pl.Date,
            "tm_market_value_eur": pl.Int64,
        }
    )
    if market_values.is_empty():
        return empty
    valued = market_values.filter(
        pl.col("tm_player_id").is_not_null()
        & pl.col("as_of_date").is_not_null()
        & pl.col("tm_market_value_eur").is_not_null()
    )
    if valued.is_empty():
        return empty
    return (
        valued.group_by(["tm_player_id", "as_of_date"])
        .agg(pl.col("tm_market_value_eur").max())
        .sort(["tm_player_id", "as_of_date"])
    )


def _age_years() -> pl.Expr:
    birthday_passed = (pl.col("transfer_date").dt.month() < pl.col("birth_date").dt.month()) | (
        (pl.col("transfer_date").dt.month() == pl.col("birth_date").dt.month())
        & (pl.col("transfer_date").dt.day() < pl.col("birth_date").dt.day())
    )
    years = pl.col("transfer_date").dt.year() - pl.col("birth_date").dt.year()
    return (
        pl.when(pl.col("birth_date").is_null() | pl.col("transfer_date").is_null())
        .then(None)
        .otherwise(years - birthday_passed.cast(pl.Int64))
        .cast(pl.Float64)
    )


def _direction() -> pl.Expr:
    from_mls = pl.col("from_competition_id").fill_null("") == MLS
    to_mls = pl.col("to_competition_id").fill_null("") == MLS
    return (
        pl.when(to_mls & ~from_mls)
        .then(pl.lit("in"))
        .when(from_mls & ~to_mls)
        .then(pl.lit("out"))
        .when(from_mls & to_mls)
        .then(pl.lit("intra"))
        .otherwise(None)
    )


def _honest_contract_months() -> pl.Expr:
    return (
        pl.when(pl.col("contract_source").is_in(list(CURRENT_CONTRACT_SOURCES)))
        .then(None)
        .otherwise(pl.col("contract_months_remaining"))
        .cast(pl.Float64)
    )


def _empty_labeled() -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "tm_player_id": pl.Utf8,
        "transfer_date": pl.Date,
        "from_tm_club_id": pl.Utf8,
        "to_tm_club_id": pl.Utf8,
        "player_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "season": pl.Int64,
        "fee_eur": pl.Int64,
        "fee_kind": pl.Utf8,
        "label_log_fee": pl.Float64,
        "age_years": pl.Float64,
        "goals_added_per_90": pl.Float64,
        "minutes": pl.Float64,
        "shrunk": pl.Float64,
        "tm_market_value_eur": pl.Float64,
        "contract_months_remaining": pl.Float64,
        "position": pl.Utf8,
        "direction": pl.Utf8,
    }
    return pl.DataFrame(schema=schema)


def _empty_free_arrivals() -> pl.DataFrame:
    schema = dict(_empty_labeled().schema)
    schema.pop(LABEL_COLUMN, None)
    schema[FEE_COLUMN] = pl.Float64
    return pl.DataFrame(schema=schema)
