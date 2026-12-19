"""Closed paid MLS arrivals for the ex-post transfer grader.

ASA goals-added is a regular-season total, so the 12–18 month window is the
arrival season and the next completed MLS season. A grade row keeps a disclosed
paid fee, buying-club production and salary cost inside that window, the arrival
roster designation, and a resale value near the window close.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from ingest.asa import REGULAR_SEASON_STAGE
from resolve.entity_matcher import REVIEW_ACCEPTED, SOURCE_TM
from spells.build import build_club_spells

FEE_KIND = "fee"
MLS = "mls"
SEASON_COLUMN = "season"
ACTUAL_COLUMN = "actual_gplus"
FEE_COLUMN = "fee_eur"
DESIGNATION_KNOWN_FROM = date(2024, 5, 1)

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
)
PLAYER_COLUMNS: tuple[str, ...] = ("player_id", "birth_date", "primary_position")
SOURCE_ID_COLUMNS: tuple[str, ...] = (
    "source",
    "source_player_id",
    "player_id",
    "review_status",
)
TEAM_COLUMNS: tuple[str, ...] = ("team_id", "asa_team_id", "tm_club_id")
STAT_COLUMNS: tuple[str, ...] = (
    "player_id",
    "team_id",
    "asa_team_id",
    "competition_id",
    "season",
    "stage_name",
    "entity",
    "general_position",
    "minutes",
    "goals_added",
)
SALARY_COLUMNS: tuple[str, ...] = (
    "player_id",
    "asa_team_id",
    "team_id",
    "season",
    "mlspa_release",
    "guaranteed_compensation",
    "roster_designation",
)
MARKET_VALUE_COLUMNS: tuple[str, ...] = (
    "tm_player_id",
    "as_of_date",
    "tm_market_value_eur",
)
GRADE_COLUMNS: tuple[str, ...] = (
    *ROW_KEYS,
    "player_id",
    "competition_id",
    SEASON_COLUMN,
    "direction",
    FEE_COLUMN,
    "age_years",
    "position",
    "guaranteed_compensation",
    "roster_designation",
    "designation_known",
    ACTUAL_COLUMN,
    "resale_value_eur",
    "resale_delta_eur",
    "resale_missing",
)


def build_grade_frame(
    transfers: pl.DataFrame,
    players: pl.DataFrame,
    source_ids: pl.DataFrame,
    teams: pl.DataFrame,
    stats: pl.DataFrame,
    salaries: pl.DataFrame,
    market_values: pl.DataFrame,
    *,
    as_of: date,
) -> pl.DataFrame:
    """Paid inbound and intra-MLS arrivals whose 18-month window has closed."""
    paid = _paid_arrivals(transfers, as_of=as_of)
    if paid.is_empty():
        return _empty_grades()
    accepted = _accepted_tm_ids(source_ids)
    linked = paid.join(accepted, on=["player_id", "tm_player_id"], how="inner")
    if linked.is_empty():
        return _empty_grades()
    closed = _require_next_season(linked, stats)
    if closed.is_empty():
        return _empty_grades()
    with_players = closed.join(_player_rows(players), on="player_id", how="left")
    clubbed = _attach_buying_club(with_players, teams)
    produced = _attach_actual_gplus(clubbed, stats, teams)
    costed = _attach_salary_cost(produced, salaries, teams)
    designated = _attach_designation(costed, salaries, teams)
    valued = _attach_resale(designated, transfers, market_values, as_of=as_of)
    return (
        valued.with_columns(
            [
                _age_years().alias("age_years"),
                pl.coalesce(["window_position", "primary_position"]).alias("position"),
                (pl.col("resale_value_eur") - pl.col(FEE_COLUMN).cast(pl.Float64)).alias(
                    "resale_delta_eur"
                ),
                pl.col("resale_value_eur").is_null().alias("resale_missing"),
                pl.col(FEE_COLUMN).cast(pl.Float64),
                pl.col("guaranteed_compensation").cast(pl.Float64),
                pl.col(ACTUAL_COLUMN).cast(pl.Float64),
                pl.col("designation_known").fill_null(False),
            ]
        )
        .select(list(GRADE_COLUMNS))
        .sort(["season", "player_id", "transfer_date"])
    )


def split_grades(grades: pl.DataFrame, season: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Train on closed transfer years before `season`. Validate transfer year `season`."""
    train = grades.filter(pl.col(SEASON_COLUMN) < season)
    validation = grades.filter(pl.col(SEASON_COLUMN) == season)
    return train, validation


def eligible_seasons(grades: pl.DataFrame) -> list[int]:
    """Closed years that have both a training set and a validation set."""
    if grades.is_empty() or SEASON_COLUMN not in grades.columns:
        return []
    seasons = sorted(int(value) for value in grades.get_column(SEASON_COLUMN).unique().to_list())
    kept: list[int] = []
    for season in seasons:
        train, validation = split_grades(grades, season)
        if not train.is_empty() and not validation.is_empty():
            kept.append(season)
    return kept


def _paid_arrivals(transfers: pl.DataFrame, *, as_of: date) -> pl.DataFrame:
    if transfers.is_empty():
        return transfers
    frame = transfers
    missing = [name for name in TRANSFER_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"transfers missing columns: {missing}")
    prepared = frame.with_columns(
        [
            pl.col("tm_player_id").cast(pl.Utf8),
            pl.col("from_tm_club_id").cast(pl.Utf8),
            pl.col("to_tm_club_id").cast(pl.Utf8),
            pl.col("transfer_date").cast(pl.Date),
        ]
    )
    window_end = pl.col("transfer_date").dt.offset_by("18mo")
    arrivals = prepared.filter(
        (pl.col("fee_kind") == FEE_KIND)
        & pl.col(FEE_COLUMN).is_not_null()
        & pl.col("player_id").is_not_null()
        & pl.col("transfer_date").is_not_null()
        & (pl.col("to_competition_id") == MLS)
        & (window_end <= as_of)
    )
    return (
        arrivals.with_columns(
            [
                pl.col("transfer_date").dt.year().alias(SEASON_COLUMN),
                window_end.alias("window_end"),
                pl.col("transfer_date").dt.offset_by("12mo").alias("window_open"),
                _direction().alias("direction"),
            ]
        )
        .filter(pl.col("direction").is_in(["in", "intra"]))
        .select([*TRANSFER_COLUMNS, SEASON_COLUMN, "window_end", "window_open", "direction"])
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
                pl.col("source_player_id").cast(pl.Utf8).alias("tm_player_id"),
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


def _require_next_season(arrivals: pl.DataFrame, stats: pl.DataFrame) -> pl.DataFrame:
    seasons = _mls_seasons(stats)
    if not seasons:
        return arrivals.head(0)
    return arrivals.filter((pl.col(SEASON_COLUMN) + 1).is_in(list(seasons)))


def _mls_seasons(stats: pl.DataFrame) -> set[int]:
    prepared = _mls_regular_stats(stats)
    if prepared.is_empty():
        return set()
    return {int(value) for value in prepared.get_column("season").drop_nulls().unique().to_list()}


def _attach_buying_club(arrivals: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    clubs = _team_clubs(teams)
    if clubs.is_empty():
        return arrivals.with_columns(
            [
                pl.lit(None).cast(pl.Utf8).alias("buying_team_id"),
                pl.lit(None).cast(pl.Utf8).alias("buying_asa_team_id"),
            ]
        )
    joined = arrivals.join(
        clubs.rename(
            {
                "tm_club_id": "to_tm_club_id",
                "team_id": "buying_team_id",
                "asa_team_id": "buying_asa_team_id",
            }
        ),
        on="to_tm_club_id",
        how="left",
    )
    return joined


def _attach_actual_gplus(
    arrivals: pl.DataFrame,
    stats: pl.DataFrame,
    teams: pl.DataFrame,
) -> pl.DataFrame:
    produced = _buying_club_stats(stats, teams)
    seasons = _mls_seasons(stats)
    keyed = arrivals.with_columns(
        [
            pl.col(SEASON_COLUMN).alias("arrival_season"),
            (pl.col(SEASON_COLUMN) + 1).alias("next_season"),
        ]
    )
    if produced.is_empty():
        zeros = keyed.with_columns(
            [
                pl.lit(0.0).alias(ACTUAL_COLUMN),
                pl.lit(None).cast(pl.Utf8).alias("window_position"),
            ]
        )
        return zeros.drop(["arrival_season", "next_season"])

    matched = keyed.join(produced, on="player_id", how="inner").filter(
        (
            (pl.col("stat_season") == pl.col("arrival_season"))
            | (pl.col("stat_season") == pl.col("next_season"))
        )
        & _same_buying_club()
    )
    if matched.is_empty():
        totals = keyed.select(list(ROW_KEYS)).unique().with_columns(
            [
                pl.lit(0.0).alias(ACTUAL_COLUMN),
                pl.lit(None).cast(pl.Utf8).alias("window_position"),
            ]
        )
    else:
        totals = (
            matched.sort([*ROW_KEYS, "stat_season"])
            .group_by(list(ROW_KEYS))
            .agg(
                [
                    pl.col("goals_added").fill_null(0.0).sum().alias(ACTUAL_COLUMN),
                    pl.col("general_position").drop_nulls().first().alias("window_position"),
                ]
            )
        )
    joined = keyed.join(totals, on=list(ROW_KEYS), how="left")
    present = pl.col("arrival_season").is_in(list(seasons)) | pl.col("next_season").is_in(
        list(seasons)
    )
    return joined.with_columns(
        [
            pl.when(pl.col(ACTUAL_COLUMN).is_null() & present)
            .then(0.0)
            .otherwise(pl.col(ACTUAL_COLUMN))
            .alias(ACTUAL_COLUMN),
            pl.col("window_position"),
        ]
    ).drop(["arrival_season", "next_season"])


def _attach_salary_cost(
    arrivals: pl.DataFrame,
    salaries: pl.DataFrame,
    teams: pl.DataFrame,
) -> pl.DataFrame:
    paid = _club_salaries(salaries, teams)
    if paid.is_empty():
        return arrivals.with_columns(pl.lit(None).cast(pl.Float64).alias("guaranteed_compensation"))
    joined = arrivals.join(paid, on="player_id", how="inner").filter(
        (pl.col("salary_club_id") == pl.col("to_tm_club_id"))
        & (
            (pl.col("salary_season") == pl.col(SEASON_COLUMN))
            | (pl.col("salary_season") == pl.col(SEASON_COLUMN) + 1)
        )
        & (pl.col("release_date") <= pl.col("window_end"))
    )
    if joined.is_empty():
        return arrivals.with_columns(pl.lit(None).cast(pl.Float64).alias("guaranteed_compensation"))
    latest = (
        joined.sort([*ROW_KEYS, "salary_season", "release_date"])
        .unique(subset=[*ROW_KEYS, "salary_season"], keep="last")
        .group_by(list(ROW_KEYS))
        .agg(pl.col("guaranteed_compensation").sum().alias("guaranteed_compensation"))
    )
    return arrivals.join(latest, on=list(ROW_KEYS), how="left")


def _attach_designation(
    arrivals: pl.DataFrame,
    salaries: pl.DataFrame,
    teams: pl.DataFrame,
) -> pl.DataFrame:
    paid = _club_salaries(salaries, teams)
    empty = arrivals.with_columns(
        [
            pl.lit(None).cast(pl.Utf8).alias("roster_designation"),
            pl.lit(False).alias("designation_known"),
        ]
    )
    if paid.is_empty():
        return empty
    joined = arrivals.join(paid, on="player_id", how="inner").filter(
        (pl.col("salary_club_id") == pl.col("to_tm_club_id"))
        & (pl.col("release_date") >= pl.col("transfer_date"))
    )
    if joined.is_empty():
        return empty
    first = (
        joined.sort([*ROW_KEYS, "release_date"])
        .unique(subset=list(ROW_KEYS), keep="first")
        .select(
            [
                *ROW_KEYS,
                "roster_designation",
                "release_date",
            ]
        )
    )
    return arrivals.join(first, on=list(ROW_KEYS), how="left").with_columns(
        (
            pl.col("release_date").is_not_null()
            & (pl.col("release_date") >= DESIGNATION_KNOWN_FROM)
        ).alias("designation_known")
    ).drop("release_date")


def _attach_resale(
    arrivals: pl.DataFrame,
    transfers: pl.DataFrame,
    market_values: pl.DataFrame,
    *,
    as_of: date,
) -> pl.DataFrame:
    sold = _paid_departures(arrivals, transfers, as_of=as_of)
    valued = _window_market_values(arrivals, market_values)
    joined = arrivals.join(sold, on=list(ROW_KEYS), how="left").join(
        valued, on=list(ROW_KEYS), how="left"
    )
    return joined.with_columns(
        pl.coalesce(["sale_fee_eur", "window_market_value_eur"]).alias("resale_value_eur")
    ).drop(["sale_fee_eur", "window_market_value_eur"])


def _paid_departures(
    arrivals: pl.DataFrame,
    transfers: pl.DataFrame,
    *,
    as_of: date,
) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            **{key: pl.Utf8 if key != "transfer_date" else pl.Date for key in ROW_KEYS},
            "sale_fee_eur": pl.Float64,
        }
    )
    if arrivals.is_empty() or transfers.is_empty():
        return empty
    spells = build_club_spells(transfers, as_of=as_of)
    if spells.is_empty():
        return empty
    ended = (
        arrivals.select([*ROW_KEYS, "window_end"])
        .join(
            spells.select(
                [
                    pl.col("tm_player_id").cast(pl.Utf8),
                    pl.col("tm_club_id").cast(pl.Utf8).alias("to_tm_club_id"),
                    pl.col("start_date").cast(pl.Date).alias("transfer_date"),
                    pl.col("end_date").cast(pl.Date),
                ]
            ),
            on=["tm_player_id", "to_tm_club_id", "transfer_date"],
            how="inner",
        )
        .filter(
            pl.col("end_date").is_not_null()
            & (pl.col("end_date") > pl.col("transfer_date"))
            & (pl.col("end_date") <= pl.col("window_end"))
        )
    )
    if ended.is_empty():
        return empty
    later = transfers.with_columns(
        [
            pl.col("tm_player_id").cast(pl.Utf8),
            pl.col("from_tm_club_id").cast(pl.Utf8),
            pl.col("transfer_date").cast(pl.Date),
            pl.col(FEE_COLUMN).cast(pl.Float64),
        ]
    ).filter(
        (pl.col("fee_kind") == FEE_KIND)
        & pl.col(FEE_COLUMN).is_not_null()
        & pl.col("transfer_date").is_not_null()
    )
    if later.is_empty():
        return empty
    closed = ended.join(
        later.select(
            [
                "tm_player_id",
                pl.col("from_tm_club_id").alias("to_tm_club_id"),
                pl.col("transfer_date").alias("end_date"),
                pl.col(FEE_COLUMN).alias("sale_fee_eur"),
            ]
        ),
        on=["tm_player_id", "to_tm_club_id", "end_date"],
        how="inner",
    )
    if closed.is_empty():
        return empty
    return (
        closed.sort([*ROW_KEYS, "sale_fee_eur"])
        .unique(subset=list(ROW_KEYS), keep="last")
        .select([*ROW_KEYS, "sale_fee_eur"])
    )


def _window_market_values(arrivals: pl.DataFrame, market_values: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            **{key: pl.Utf8 if key != "transfer_date" else pl.Date for key in ROW_KEYS},
            "window_market_value_eur": pl.Float64,
        }
    )
    values = _collapsed_values(market_values)
    if arrivals.is_empty() or values.is_empty():
        return empty
    joined = arrivals.select([*ROW_KEYS, "window_open", "window_end"]).join(
        values, on="tm_player_id", how="inner"
    )
    inside = joined.filter(
        (pl.col("as_of_date") >= pl.col("window_open"))
        & (pl.col("as_of_date") <= pl.col("window_end"))
    )
    if inside.is_empty():
        return empty
    return (
        inside.sort([*ROW_KEYS, "as_of_date"])
        .unique(subset=list(ROW_KEYS), keep="last")
        .select(
            [
                *ROW_KEYS,
                pl.col("tm_market_value_eur").cast(pl.Float64).alias("window_market_value_eur"),
            ]
        )
    )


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
    valued = market_values.with_columns(pl.col("tm_player_id").cast(pl.Utf8)).filter(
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


def _buying_club_stats(stats: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    prepared = _mls_regular_stats(stats)
    clubs = _team_clubs(teams)
    if prepared.is_empty():
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "stat_season": pl.Int64,
                "stat_team_id": pl.Utf8,
                "stat_asa_team_id": pl.Utf8,
                "stat_club_id": pl.Utf8,
                "general_position": pl.Utf8,
                "goals_added": pl.Float64,
            }
        )
    linked = prepared.join(
        clubs.select(["team_id", "tm_club_id"]),
        on="team_id",
        how="left",
    )
    missing_club = linked.filter(pl.col("tm_club_id").is_null() & pl.col("asa_team_id").is_not_null())
    if not missing_club.is_empty() and not clubs.is_empty():
        recovered = missing_club.drop("tm_club_id").join(
            clubs.select(["asa_team_id", "tm_club_id"]).unique(subset=["asa_team_id"]),
            on="asa_team_id",
            how="left",
        )
        linked = pl.concat(
            [linked.filter(pl.col("tm_club_id").is_not_null()), recovered],
            how="diagonal_relaxed",
        )
    return linked.select(
        [
            "player_id",
            pl.col("season").alias("stat_season"),
            pl.col("team_id").alias("stat_team_id"),
            pl.col("asa_team_id").alias("stat_asa_team_id"),
            pl.col("tm_club_id").alias("stat_club_id"),
            "general_position",
            pl.col("goals_added").cast(pl.Float64),
        ]
    )


def _club_salaries(salaries: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "player_id": pl.Utf8,
            "salary_season": pl.Int64,
            "release_date": pl.Date,
            "salary_club_id": pl.Utf8,
            "guaranteed_compensation": pl.Float64,
            "roster_designation": pl.Utf8,
        }
    )
    if salaries.is_empty():
        return empty
    missing = [name for name in SALARY_COLUMNS if name not in salaries.columns]
    if missing:
        raise ValueError(f"salaries missing columns: {missing}")
    clubs = _team_clubs(teams)
    prepared = salaries.filter(pl.col("player_id").is_not_null()).with_columns(
        _release_date().alias("release_date")
    )
    linked = prepared.join(
        clubs.select(["team_id", "tm_club_id"]),
        on="team_id",
        how="left",
    )
    linked = linked.join(
        clubs.select(
            [
                pl.col("asa_team_id"),
                pl.col("tm_club_id").alias("asa_club_id"),
            ]
        ).drop_nulls("asa_team_id").unique(subset=["asa_team_id"]),
        on="asa_team_id",
        how="left",
    ).with_columns(pl.coalesce(["tm_club_id", "asa_club_id"]).alias("tm_club_id"))
    return linked.select(
        [
            "player_id",
            pl.col("season").cast(pl.Int64).alias("salary_season"),
            "release_date",
            pl.col("tm_club_id").cast(pl.Utf8).alias("salary_club_id"),
            pl.col("guaranteed_compensation").cast(pl.Float64),
            "roster_designation",
        ]
    ).filter(pl.col("release_date").is_not_null())


def _team_clubs(teams: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={"team_id": pl.Utf8, "asa_team_id": pl.Utf8, "tm_club_id": pl.Utf8}
    )
    if teams.is_empty():
        return empty
    missing = [name for name in TEAM_COLUMNS if name not in teams.columns]
    if missing:
        raise ValueError(f"teams missing columns: {missing}")
    return (
        teams.select(list(TEAM_COLUMNS))
        .with_columns(
            [
                pl.col("team_id").cast(pl.Utf8),
                pl.col("asa_team_id").cast(pl.Utf8),
                pl.col("tm_club_id").cast(pl.Utf8),
            ]
        )
        .filter(pl.col("tm_club_id").is_not_null())
        .unique(subset=["tm_club_id"])
    )


def _mls_regular_stats(stats: pl.DataFrame) -> pl.DataFrame:
    if stats.is_empty():
        return stats
    missing = [name for name in STAT_COLUMNS if name not in stats.columns]
    if missing:
        raise ValueError(f"stats missing columns: {missing}")
    return stats.filter(
        (pl.col("competition_id") == MLS)
        & (pl.col("stage_name") == REGULAR_SEASON_STAGE)
        & pl.col("player_id").is_not_null()
        & pl.col("season").is_not_null()
    ).with_columns(
        [
            pl.col("team_id").cast(pl.Utf8),
            pl.col("asa_team_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int64),
            pl.col("goals_added").cast(pl.Float64),
        ]
    )


def _same_buying_club() -> pl.Expr:
    by_team = pl.col("buying_team_id").is_not_null() & (
        pl.col("stat_team_id") == pl.col("buying_team_id")
    )
    by_club = pl.col("stat_club_id").is_not_null() & (
        pl.col("stat_club_id") == pl.col("to_tm_club_id")
    )
    by_asa = pl.col("buying_asa_team_id").is_not_null() & (
        pl.col("stat_asa_team_id") == pl.col("buying_asa_team_id")
    )
    return by_team | by_club | by_asa


def _release_date() -> pl.Expr:
    return pl.col("mlspa_release").cast(pl.Utf8).str.to_date("%Y-%m-%d", strict=False)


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
        .when(from_mls & to_mls)
        .then(pl.lit("intra"))
        .otherwise(None)
    )


def _empty_grades() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "tm_player_id": pl.Utf8,
            "transfer_date": pl.Date,
            "from_tm_club_id": pl.Utf8,
            "to_tm_club_id": pl.Utf8,
            "player_id": pl.Utf8,
            "competition_id": pl.Utf8,
            "season": pl.Int64,
            "direction": pl.Utf8,
            "fee_eur": pl.Float64,
            "age_years": pl.Float64,
            "position": pl.Utf8,
            "guaranteed_compensation": pl.Float64,
            "roster_designation": pl.Utf8,
            "designation_known": pl.Boolean,
            "actual_gplus": pl.Float64,
            "resale_value_eur": pl.Float64,
            "resale_delta_eur": pl.Float64,
            "resale_missing": pl.Boolean,
        }
    )
