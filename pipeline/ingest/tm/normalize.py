"""Map validated Transfermarkt rows onto warehouse column names.

Both the DuckDB adapter and the later scraper call these functions.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any, Literal

import polars as pl

from ingest.tm.constants import CONTRACT_SOURCE, TM_TO_COMPETITION
from ingest.tm.schemas import TmClub, TmPlayer, TmTransfer, TmValuation

logger = logging.getLogger(__name__)

FeeKind = Literal["fee", "free", "undisclosed"]

PLAYER_SCHEMA: dict[str, pl.DataType] = {
    "tm_player_id": pl.Utf8,
    "player_name": pl.Utf8,
    "date_of_birth": pl.Date,
    "country_of_citizenship": pl.Utf8,
    "position": pl.Utf8,
    "sub_position": pl.Utf8,
    "tm_club_id": pl.Utf8,
    "club_name": pl.Utf8,
    "competition_id": pl.Utf8,
    "tm_market_value_eur": pl.Int64,
    "contract_expiration_date": pl.Date,
    "contract_months_remaining": pl.Int64,
    "contract_source": pl.Utf8,
    "url": pl.Utf8,
    "pulled_at": pl.Datetime(time_zone="UTC"),
}

CLUB_SCHEMA: dict[str, pl.DataType] = {
    "tm_club_id": pl.Utf8,
    "club_name": pl.Utf8,
    "competition_id": pl.Utf8,
    "tm_competition_id": pl.Utf8,
    "pulled_at": pl.Datetime(time_zone="UTC"),
}

TRANSFER_SCHEMA: dict[str, pl.DataType] = {
    "tm_player_id": pl.Utf8,
    "player_name": pl.Utf8,
    "transfer_date": pl.Date,
    "transfer_season": pl.Utf8,
    "from_tm_club_id": pl.Utf8,
    "to_tm_club_id": pl.Utf8,
    "from_club_name": pl.Utf8,
    "to_club_name": pl.Utf8,
    "from_competition_id": pl.Utf8,
    "to_competition_id": pl.Utf8,
    "competition_id": pl.Utf8,
    "fee_eur": pl.Int64,
    "fee_kind": pl.Utf8,
    "tm_market_value_eur": pl.Int64,
    "as_of_date": pl.Date,
    "contract_expiration_date": pl.Date,
    "contract_months_remaining": pl.Int64,
    "contract_source": pl.Utf8,
    "pulled_at": pl.Datetime(time_zone="UTC"),
}

VALUATION_SCHEMA: dict[str, pl.DataType] = {
    "tm_player_id": pl.Utf8,
    "as_of_date": pl.Date,
    "tm_market_value_eur": pl.Int64,
    "tm_club_id": pl.Utf8,
    "club_name": pl.Utf8,
    "competition_id": pl.Utf8,
    "pulled_at": pl.Datetime(time_zone="UTC"),
}


def map_competition(tm_competition_id: str | None) -> str | None:
    """Map a Transfermarkt competition code onto mls or mlsnp."""
    if tm_competition_id is None:
        return None
    return TM_TO_COMPETITION.get(tm_competition_id)


def normalize_fee(transfer_fee: int | None) -> tuple[int | None, FeeKind]:
    """Map snapshot transfer_fee onto fee_eur.

    The published column uses null for an undisclosed fee and 0 for a free
    transfer. fee_eur is null in both cases. There is no loan flag.
    """
    if transfer_fee is None or transfer_fee < 0:
        return None, "undisclosed"
    if transfer_fee == 0:
        return None, "free"
    return transfer_fee, "fee"


def contract_months_remaining(as_of: date | None, expiration: date | None) -> int | None:
    """Whole months from as_of until expiration.

    Null when either date is missing or the contract already ended.
    """
    if as_of is None or expiration is None or expiration < as_of:
        return None
    months = (expiration.year - as_of.year) * 12 + (expiration.month - as_of.month)
    if expiration.day < as_of.day:
        months -= 1
    if months < 0:
        return None
    return months


def mls_side_competition(
    from_competition_id: str | None,
    to_competition_id: str | None,
) -> str | None:
    """Prefer the destination when the move arrives in MLS or MLS NEXT Pro."""
    if to_competition_id is not None:
        return to_competition_id
    return from_competition_id


def _records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    if frame.is_empty():
        return []
    return frame.to_dicts()


def _frame(rows: list[dict[str, Any]], schema: dict[str, pl.DataType]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def normalize_players(
    frame: pl.DataFrame,
    *,
    pulled_at: datetime,
    as_of: date,
    contract_source: str = CONTRACT_SOURCE,
) -> pl.DataFrame:
    """Validate player rows and attach months remaining at the snapshot cutoff."""
    rows: list[dict[str, Any]] = []
    for raw in _records(frame):
        model = TmPlayer.model_validate(raw)
        rows.append(
            {
                "tm_player_id": model.player_id,
                "player_name": model.name,
                "date_of_birth": model.date_of_birth,
                "country_of_citizenship": model.country_of_citizenship,
                "position": model.position,
                "sub_position": model.sub_position,
                "tm_club_id": model.current_club_id,
                "club_name": model.current_club_name,
                "competition_id": map_competition(model.current_club_domestic_competition_id),
                "tm_market_value_eur": model.market_value_in_eur,
                "contract_expiration_date": model.contract_expiration_date,
                "contract_months_remaining": contract_months_remaining(
                    as_of,
                    model.contract_expiration_date,
                ),
                "contract_source": contract_source,
                "url": model.url,
                "pulled_at": pulled_at,
            }
        )
    return _frame(rows, PLAYER_SCHEMA)


def normalize_clubs(
    frame: pl.DataFrame,
    *,
    pulled_at: datetime,
) -> pl.DataFrame:
    """Keep clubs whose domestic competition is MLS or MLS NEXT Pro."""
    rows: list[dict[str, Any]] = []
    for raw in _records(frame):
        model = TmClub.model_validate(raw)
        competition_id = map_competition(model.domestic_competition_id)
        if competition_id is None:
            logger.warning(
                "Skipping club %s with competition %s",
                model.club_id,
                model.domestic_competition_id,
            )
            continue
        rows.append(
            {
                "tm_club_id": model.club_id,
                "club_name": model.name,
                "competition_id": competition_id,
                "tm_competition_id": model.domestic_competition_id,
                "pulled_at": pulled_at,
            }
        )
    return _frame(rows, CLUB_SCHEMA)


def normalize_transfers(
    frame: pl.DataFrame,
    *,
    pulled_at: datetime,
    contract_source: str = CONTRACT_SOURCE,
) -> pl.DataFrame:
    """Validate transfers and derive fee_eur plus contract months at transfer_date."""
    rows: list[dict[str, Any]] = []
    for raw in _records(frame):
        model = TmTransfer.model_validate(raw)
        from_competition_id = map_competition(model.from_domestic_competition_id)
        to_competition_id = map_competition(model.to_domestic_competition_id)
        competition_id = mls_side_competition(from_competition_id, to_competition_id)
        if competition_id is None:
            logger.warning(
                "Skipping transfer for player %s on %s with no MLS side",
                model.player_id,
                model.transfer_date,
            )
            continue
        fee_eur, fee_kind = normalize_fee(model.transfer_fee)
        rows.append(
            {
                "tm_player_id": model.player_id,
                "player_name": model.player_name,
                "transfer_date": model.transfer_date,
                "transfer_season": model.transfer_season,
                "from_tm_club_id": model.from_club_id,
                "to_tm_club_id": model.to_club_id,
                "from_club_name": model.from_club_name,
                "to_club_name": model.to_club_name,
                "from_competition_id": from_competition_id,
                "to_competition_id": to_competition_id,
                "competition_id": competition_id,
                "fee_eur": fee_eur,
                "fee_kind": fee_kind,
                "tm_market_value_eur": model.market_value_in_eur,
                "as_of_date": model.transfer_date,
                "contract_expiration_date": model.contract_expiration_date,
                "contract_months_remaining": contract_months_remaining(
                    model.transfer_date,
                    model.contract_expiration_date,
                ),
                "contract_source": contract_source,
                "pulled_at": pulled_at,
            }
        )
    return _frame(rows, TRANSFER_SCHEMA)


def normalize_valuations(
    frame: pl.DataFrame,
    *,
    pulled_at: datetime,
) -> pl.DataFrame:
    """Validate valuation history. competition_id is set only for MLS sides."""
    rows: list[dict[str, Any]] = []
    for raw in _records(frame):
        model = TmValuation.model_validate(raw)
        rows.append(
            {
                "tm_player_id": model.player_id,
                "as_of_date": model.date,
                "tm_market_value_eur": model.market_value_in_eur,
                "tm_club_id": model.current_club_id,
                "club_name": model.current_club_name,
                "competition_id": map_competition(model.player_club_domestic_competition_id),
                "pulled_at": pulled_at,
            }
        )
    return _frame(rows, VALUATION_SCHEMA)
