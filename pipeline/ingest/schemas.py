"""Pydantic models for ASA v1 payloads at the ingestion boundary."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

OUTFIELD_ACTIONS = (
    "Dribbling",
    "Fouling",
    "Interrupting",
    "Passing",
    "Receiving",
    "Shooting",
)

GOALKEEPER_ACTIONS = (
    "Claiming",
    "Fielding",
    "Handling",
    "Passing",
    "Shotstopping",
    "Sweeping",
)

ACTION_COLUMN = {
    "Dribbling": "goals_added_dribbling",
    "Fouling": "goals_added_fouling",
    "Interrupting": "goals_added_interrupting",
    "Passing": "goals_added_passing",
    "Receiving": "goals_added_receiving",
    "Shooting": "goals_added_shooting",
    "Claiming": "goals_added_claiming",
    "Fielding": "goals_added_fielding",
    "Handling": "goals_added_handling",
    "Shotstopping": "goals_added_shotstopping",
    "Sweeping": "goals_added_sweeping",
}


def coerce_season(value: Any) -> int | None:
    """Normalize ASA season_name values that arrive as int, str, or list."""
    if value is None:
        return None
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    return int(text[:4])


def _unwrap_season_scalar(value: Any) -> Any:
    if isinstance(value, list) and value:
        return value[0]
    return value


SeasonScalar = Annotated[int | str, BeforeValidator(_unwrap_season_scalar)]


class GoalsAddedAction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    action_type: str
    goals_added_raw: float
    goals_added_above_avg: float | None = None
    count_actions: int | None = None


class GoalsAddedRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_id: str
    team_id: str | None = None
    season_name: SeasonScalar
    general_position: str | None = None
    minutes_played: int | float | None = None
    data: list[GoalsAddedAction] = Field(default_factory=list)


class XPassRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_id: str
    team_id: str | None = None
    season_name: SeasonScalar
    general_position: str | None = None
    minutes_played: int | float | None = None
    attempted_passes: int | float | None = None
    xpass_completion_percentage: float | None = None
    pass_completion_percentage: float | None = None
    passes_completed_over_expected: float | None = None
    passes_completed_over_expected_p100: float | None = None
    avg_distance_yds: float | None = None
    avg_vertical_distance_yds: float | None = None
    share_team_touches: float | None = None
    count_games: int | float | None = None


class SalaryRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_id: str
    team_id: str | None = None
    season_name: SeasonScalar
    position: str | None = None
    base_salary: int | float | None = None
    guaranteed_compensation: int | float | None = None
    mlspa_release: str | None = None


class PlayerRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_id: str
    player_name: str | None = None
    birth_date: str | None = None
    nationality: str | None = None
    primary_broad_position: str | None = None
    primary_general_position: str | None = None
    height_ft: int | float | None = None
    height_in: int | float | None = None
    weight_lb: int | float | None = None
    season_name: list[int | str] | int | str | None = None

    @field_validator("season_name", mode="before")
    @classmethod
    def _coerce_season_name(cls, value: Any) -> Any:
        # itscalledsoccer Object-dtype season_name: empty seasons become {} after
        # DataFrame.to_dicts(), not null.
        if isinstance(value, dict) and not value:
            return None
        if isinstance(value, list) and not value:
            return None
        return value


class TeamRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    team_id: str
    team_name: str | None = None
    team_short_name: str | None = None
    team_abbreviation: str | None = None
