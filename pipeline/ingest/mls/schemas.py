"""Pydantic models for MLS club roster profile rows."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class RosterProfileRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    competition_id: str = "mls"
    as_of_date: date
    season: int
    club_header: str
    asa_team_id: str
    player_name: str
    raw_designation: str | None = None
    roster_designation: str | None = None
    roster_slot: str
    pulled_at: datetime | None = None


class RosterSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    season: int
    announced_as_of: date
    box_share_id: str = Field(min_length=1)


DESIGNATION_MAP = {
    "designated player": "dp",
    "young designated player": "dp",
    "u22 initiative": "u22_initiative",
    "tam player": "tam",
    "homegrown player": "homegrown",
}
