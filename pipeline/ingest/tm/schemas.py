"""Pydantic models for Transfermarkt snapshot rows at the ingestion boundary."""

from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict


def coerce_id(value: Any) -> str | None:
    """Store Transfermarkt ids as text. Snapshot club ids are mixed int/str."""
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if value.is_integer():
            return str(int(value))
    if isinstance(value, Decimal) and value == int(value):
        return str(int(value))
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def coerce_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def coerce_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return int(Decimal(text))


def coerce_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan", "nat"}:
        return None
    return date.fromisoformat(text[:10])


TmId = Annotated[str, BeforeValidator(coerce_id)]
OptionalTmId = Annotated[str | None, BeforeValidator(coerce_id)]
OptionalStr = Annotated[str | None, BeforeValidator(coerce_optional_str)]
OptionalInt = Annotated[int | None, BeforeValidator(coerce_optional_int)]
OptionalDate = Annotated[date | None, BeforeValidator(coerce_date)]
RequiredDate = Annotated[date, BeforeValidator(coerce_date)]


class TmPlayer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_id: TmId
    name: str
    date_of_birth: OptionalDate = None
    country_of_citizenship: OptionalStr = None
    position: OptionalStr = None
    sub_position: OptionalStr = None
    current_club_id: OptionalTmId = None
    current_club_name: OptionalStr = None
    current_club_domestic_competition_id: OptionalStr = None
    contract_expiration_date: OptionalDate = None
    market_value_in_eur: OptionalInt = None
    url: OptionalStr = None


class TmClub(BaseModel):
    model_config = ConfigDict(extra="ignore")

    club_id: TmId
    name: str
    domestic_competition_id: str


class TmTransfer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_id: TmId
    player_name: str
    transfer_date: RequiredDate
    transfer_season: OptionalStr = None
    from_club_id: TmId
    to_club_id: TmId
    from_club_name: str
    to_club_name: str
    from_domestic_competition_id: OptionalStr = None
    to_domestic_competition_id: OptionalStr = None
    transfer_fee: OptionalInt = None
    market_value_in_eur: OptionalInt = None
    contract_expiration_date: OptionalDate = None


class TmValuation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_id: TmId
    date: RequiredDate
    market_value_in_eur: OptionalInt = None
    current_club_id: OptionalTmId = None
    current_club_name: OptionalStr = None
    player_club_domestic_competition_id: OptionalStr = None
