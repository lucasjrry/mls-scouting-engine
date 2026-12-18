"""Club spells derived from the transfer log.

A spell is an arrival at a real club. The end date is the next move, and the
latest spell has no end date. Intervals are half-open, so a stay ends on the
day the next one starts.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import polars as pl

# Transfermarkt ids that are not clubs. A move to one closes the stay.
# 75 Unknown, 123 Retired, 515 Without Club, 2077 Ban, 2113 Career break.
NO_CLUB_IDS: frozenset[str] = frozenset({"75", "123", "515", "2077", "2113"})

COMPETITION_TO_TM: dict[str, str] = {
    "mls": "MLS1",
    "mlsnp": "MNP3",
}

SPELL_SCHEMA: dict[str, pl.DataType] = {
    "tm_player_id": pl.Utf8,
    "tm_club_id": pl.Utf8,
    "start_date": pl.Date,
    "player_id": pl.Utf8,
    "club_name": pl.Utf8,
    "tm_competition_id": pl.Utf8,
    "competition_id": pl.Utf8,
    "end_date": pl.Date,
}

_MOVE_COLUMNS = (
    "tm_player_id",
    "transfer_date",
    "from_tm_club_id",
    "to_tm_club_id",
    "to_club_name",
    "to_competition_id",
    "player_id",
)


def build_club_spells(
    transfers: pl.DataFrame,
    *,
    as_of: date | None = None,
) -> pl.DataFrame:
    """One continuous stay per arrival. The open spell is the current club.

    A loan is its own spell. A same-club row is a contract extension and is
    ignored. A move and its exact reverse on the same date are ignored. A move
    to a non-club closes the open spell and does not open one. The origin club
    of a player's first move is not a spell. A transfer dated after ``as_of``
    stays in the transfer log and does not close the open spell. ``as_of``
    defaults to the UTC day of the load.
    """
    if transfers.is_empty():
        return pl.DataFrame(schema=SPELL_SCHEMA)
    cutoff = as_of or datetime.now(UTC).date()

    frame = transfers
    for name in _MOVE_COLUMNS:
        if name not in frame.columns:
            frame = frame.with_columns(pl.lit(None).alias(name))
    frame = frame.with_columns(
        pl.col("transfer_date").cast(pl.Date, strict=False),
        pl.col("tm_player_id").cast(pl.Utf8, strict=False),
        pl.col("from_tm_club_id").cast(pl.Utf8, strict=False),
        pl.col("to_tm_club_id").cast(pl.Utf8, strict=False),
        pl.col("to_club_name").cast(pl.Utf8, strict=False),
        pl.col("to_competition_id").cast(pl.Utf8, strict=False),
        pl.col("player_id").cast(pl.Utf8, strict=False),
    )

    by_player: dict[str, list[dict[str, Any]]] = {}
    for row in frame.select(list(_MOVE_COLUMNS)).to_dicts():
        if row["tm_player_id"] is None or row["transfer_date"] is None:
            continue
        if row["transfer_date"] > cutoff:
            continue
        if row["from_tm_club_id"] is None or row["to_tm_club_id"] is None:
            continue
        if row["from_tm_club_id"] == row["to_tm_club_id"]:
            continue
        by_player.setdefault(row["tm_player_id"], []).append(row)

    spells: list[dict[str, Any]] = []
    for tm_player_id in sorted(by_player):
        spells.extend(_spells_for_player(by_player[tm_player_id]))
    if not spells:
        return pl.DataFrame(schema=SPELL_SCHEMA)
    return (
        pl.DataFrame(spells, schema=SPELL_SCHEMA)
        .with_columns(pl.col("end_date").is_null().alias("_open"))
        .sort(["tm_player_id", "start_date", "_open", "tm_club_id"])
        .drop("_open")
    )


def _spells_for_player(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spells: list[dict[str, Any]] = []
    open_index: int | None = None
    for row in _order_moves(rows):
        when: date = row["transfer_date"]
        destination = row["to_tm_club_id"]
        if destination in NO_CLUB_IDS:
            if open_index is not None:
                spells[open_index]["end_date"] = when
                open_index = None
            continue
        if open_index is not None:
            spells[open_index]["end_date"] = when
            open_index = None
        open_index = _open_spell(spells, row, when)
    return spells


def _open_spell(spells: list[dict[str, Any]], row: dict[str, Any], when: date) -> int:
    """Open a stay, or reopen the same club when this day already started one."""
    club_id = row["to_tm_club_id"]
    for index, spell in enumerate(spells):
        if spell["tm_club_id"] == club_id and spell["start_date"] == when:
            spell["end_date"] = None
            spell["player_id"] = row["player_id"]
            spell["club_name"] = row["to_club_name"]
            spell["competition_id"] = row["to_competition_id"]
            spell["tm_competition_id"] = COMPETITION_TO_TM.get(row["to_competition_id"])
            return index
    spells.append(
        {
            "tm_player_id": row["tm_player_id"],
            "tm_club_id": club_id,
            "start_date": when,
            "player_id": row["player_id"],
            "club_name": row["to_club_name"],
            "tm_competition_id": COMPETITION_TO_TM.get(row["to_competition_id"]),
            "competition_id": row["to_competition_id"],
            "end_date": None,
        }
    )
    return len(spells) - 1


def _order_moves(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_date: dict[date, list[dict[str, Any]]] = {}
    for row in rows:
        by_date.setdefault(row["transfer_date"], []).append(row)
    ordered: list[dict[str, Any]] = []
    for when in sorted(by_date):
        ordered.extend(_order_day(by_date[when]))
    return ordered


def _without_same_day_reverses(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop a move and its exact reverse on this date.

    The season page records one undated move from both clubs, sometimes with
    the direction flipped. Walking both rows is a round trip and the open club
    lands on whichever id sorts first.
    """
    dropped: set[int] = set()
    for index, row in enumerate(rows):
        if index in dropped:
            continue
        for other_index in range(index + 1, len(rows)):
            if other_index in dropped:
                continue
            other = rows[other_index]
            reverse = (
                row["from_tm_club_id"] == other["to_tm_club_id"]
                and row["to_tm_club_id"] == other["from_tm_club_id"]
            )
            if reverse:
                dropped.add(index)
                dropped.add(other_index)
                break
    return [row for index, row in enumerate(rows) if index not in dropped]


def _order_day(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chain same-day hops. A mirrored pair is left out."""
    remaining = sorted(
        _without_same_day_reverses(rows),
        key=lambda row: (row["from_tm_club_id"], row["to_tm_club_id"]),
    )
    ordered: list[dict[str, Any]] = []
    while remaining:
        if ordered:
            previous = ordered[-1]["to_tm_club_id"]
            followers = [row for row in remaining if row["from_tm_club_id"] == previous]
            pick = followers[0] if followers else remaining[0]
        else:
            destinations = {row["to_tm_club_id"] for row in remaining}
            sources = [row for row in remaining if row["from_tm_club_id"] not in destinations]
            pick = sources[0] if sources else remaining[0]
        ordered.append(pick)
        remaining.remove(pick)
    return ordered
