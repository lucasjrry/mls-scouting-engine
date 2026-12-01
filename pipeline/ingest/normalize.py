"""Normalize ASA API frames into warehouse-shaped Polars tables."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import polars as pl

from ingest.schemas import (
    ACTION_COLUMN,
    GoalsAddedRow,
    PlayerRow,
    SalaryRow,
    TeamRow,
    XPassRow,
    coerce_season,
)

EntityKind = Literal["player", "goalkeeper"]

GOALS_ADDED_ACTION_COLUMNS = tuple(ACTION_COLUMN.values())


def _records_from_frame(frame: pl.DataFrame) -> list[dict[str, Any]]:
    if frame.is_empty():
        return []
    return frame.to_dicts()


def normalize_goals_added(
    frame: pl.DataFrame,
    *,
    competition_id: str,
    entity: EntityKind,
    stage_name: str | None,
    pulled_at: datetime | None = None,
) -> pl.DataFrame:
    """Validate nested goals-added rows and pivot action components."""
    pulled = pulled_at or datetime.now(UTC)
    rows: list[dict[str, Any]] = []

    for raw in _records_from_frame(frame):
        model = GoalsAddedRow.model_validate(raw)
        season = coerce_season(model.season_name)
        if season is None:
            continue

        action_values = {column: None for column in GOALS_ADDED_ACTION_COLUMNS}
        total = 0.0
        for action in model.data:
            column = ACTION_COLUMN.get(action.action_type)
            if column is None:
                continue
            action_values[column] = action.goals_added_raw
            total += action.goals_added_raw

        rows.append(
            {
                "competition_id": competition_id,
                "asa_player_id": model.player_id,
                "asa_team_id": model.team_id,
                "season": season,
                "stage_name": stage_name,
                "entity": entity,
                "general_position": model.general_position,
                "minutes": int(model.minutes_played)
                if model.minutes_played is not None
                else None,
                "goals_added": total,
                **action_values,
                "pulled_at": pulled,
            }
        )

    schema = {
        "competition_id": pl.Utf8,
        "asa_player_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "season": pl.Int64,
        "stage_name": pl.Utf8,
        "entity": pl.Utf8,
        "general_position": pl.Utf8,
        "minutes": pl.Int64,
        "goals_added": pl.Float64,
        **{column: pl.Float64 for column in GOALS_ADDED_ACTION_COLUMNS},
        "pulled_at": pl.Datetime(time_zone="UTC"),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def normalize_xpass(
    frame: pl.DataFrame,
    *,
    competition_id: str,
    stage_name: str | None,
    pulled_at: datetime | None = None,
) -> pl.DataFrame:
    """Map ASA xPass fields onto the warehouse contract."""
    pulled = pulled_at or datetime.now(UTC)
    rows: list[dict[str, Any]] = []

    for raw in _records_from_frame(frame):
        model = XPassRow.model_validate(raw)
        season = coerce_season(model.season_name)
        if season is None:
            continue
        rows.append(
            {
                "competition_id": competition_id,
                "asa_player_id": model.player_id,
                "asa_team_id": model.team_id,
                "season": season,
                "stage_name": stage_name,
                "general_position": model.general_position,
                "minutes": int(model.minutes_played)
                if model.minutes_played is not None
                else None,
                "xpass": model.xpass_completion_percentage,
                "pass_completion_percentage": model.pass_completion_percentage,
                "passes_completed_over_expected": model.passes_completed_over_expected,
                "passes_completed_over_expected_p100": (
                    model.passes_completed_over_expected_p100
                ),
                "avg_distance_yds": model.avg_distance_yds,
                "avg_vertical_distance_yds": model.avg_vertical_distance_yds,
                "share_team_touches": model.share_team_touches,
                "attempted_passes": int(model.attempted_passes)
                if model.attempted_passes is not None
                else None,
                "count_games": int(model.count_games)
                if model.count_games is not None
                else None,
                "pulled_at": pulled,
            }
        )

    schema = {
        "competition_id": pl.Utf8,
        "asa_player_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "season": pl.Int64,
        "stage_name": pl.Utf8,
        "general_position": pl.Utf8,
        "minutes": pl.Int64,
        "xpass": pl.Float64,
        "pass_completion_percentage": pl.Float64,
        "passes_completed_over_expected": pl.Float64,
        "passes_completed_over_expected_p100": pl.Float64,
        "avg_distance_yds": pl.Float64,
        "avg_vertical_distance_yds": pl.Float64,
        "share_team_touches": pl.Float64,
        "attempted_passes": pl.Int64,
        "count_games": pl.Int64,
        "pulled_at": pl.Datetime(time_zone="UTC"),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def normalize_salaries(
    frame: pl.DataFrame,
    *,
    competition_id: str,
    pulled_at: datetime | None = None,
) -> pl.DataFrame:
    """Keep every MLSPA release row and leave roster_designation null."""
    pulled = pulled_at or datetime.now(UTC)
    rows: list[dict[str, Any]] = []

    for raw in _records_from_frame(frame):
        model = SalaryRow.model_validate(raw)
        season = coerce_season(model.season_name)
        if season is None:
            continue
        rows.append(
            {
                "competition_id": competition_id,
                "asa_player_id": model.player_id,
                "asa_team_id": model.team_id,
                "season": season,
                "position": model.position,
                "base_salary": model.base_salary,
                "guaranteed_compensation": model.guaranteed_compensation,
                "mlspa_release": model.mlspa_release,
                "roster_designation": None,
                "pulled_at": pulled,
            }
        )

    schema = {
        "competition_id": pl.Utf8,
        "asa_player_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "season": pl.Int64,
        "position": pl.Utf8,
        "base_salary": pl.Float64,
        "guaranteed_compensation": pl.Float64,
        "mlspa_release": pl.Utf8,
        "roster_designation": pl.Utf8,
        "pulled_at": pl.Datetime(time_zone="UTC"),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def normalize_players(
    frame: pl.DataFrame,
    *,
    competition_id: str,
    pulled_at: datetime | None = None,
) -> pl.DataFrame:
    """Reference player attributes; season_name remains a list of seasons."""
    pulled = pulled_at or datetime.now(UTC)
    rows: list[dict[str, Any]] = []

    for raw in _records_from_frame(frame):
        model = PlayerRow.model_validate(raw)
        seasons: list[int] = []
        if isinstance(model.season_name, list):
            seasons = [s for s in (coerce_season(item) for item in model.season_name) if s]
        elif model.season_name is not None:
            season = coerce_season(model.season_name)
            if season is not None:
                seasons = [season]
        rows.append(
            {
                "competition_id": competition_id,
                "asa_player_id": model.player_id,
                "player_name": model.player_name,
                "birth_date": model.birth_date,
                "nationality": model.nationality,
                "primary_broad_position": model.primary_broad_position,
                "primary_general_position": model.primary_general_position,
                "height_ft": model.height_ft,
                "height_in": model.height_in,
                "weight_lb": model.weight_lb,
                "seasons": seasons,
                "pulled_at": pulled,
            }
        )

    schema = {
        "competition_id": pl.Utf8,
        "asa_player_id": pl.Utf8,
        "player_name": pl.Utf8,
        "birth_date": pl.Utf8,
        "nationality": pl.Utf8,
        "primary_broad_position": pl.Utf8,
        "primary_general_position": pl.Utf8,
        "height_ft": pl.Float64,
        "height_in": pl.Float64,
        "weight_lb": pl.Float64,
        "seasons": pl.List(pl.Int64),
        "pulled_at": pl.Datetime(time_zone="UTC"),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def normalize_teams(
    frame: pl.DataFrame,
    *,
    competition_id: str,
    pulled_at: datetime | None = None,
) -> pl.DataFrame:
    """Reference team attributes."""
    pulled = pulled_at or datetime.now(UTC)
    rows: list[dict[str, Any]] = []

    for raw in _records_from_frame(frame):
        model = TeamRow.model_validate(raw)
        rows.append(
            {
                "competition_id": competition_id,
                "asa_team_id": model.team_id,
                "team_name": model.team_name,
                "team_short_name": model.team_short_name,
                "team_abbreviation": model.team_abbreviation,
                "pulled_at": pulled,
            }
        )

    schema = {
        "competition_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "team_name": pl.Utf8,
        "team_short_name": pl.Utf8,
        "team_abbreviation": pl.Utf8,
        "pulled_at": pl.Datetime(time_zone="UTC"),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)
