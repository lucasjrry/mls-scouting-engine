"""Pull snapshot players the MLS transfer filter dropped.

The DuckDB universe keeps players with an MLS appearance, an MLS current club,
or an MLS transfer. Appearances in this snapshot have no MLS competition, and
several current MLS players have no transfer rows and a non-MLS current club.
An exact normalized name plus an exact birth date, unique in the snapshot, is
enough to bring that player and their valuation history back before matching.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from ingest.tm.duckdb import DuckDBTransfermarktSource
from ingest.tm.normalize import PLAYER_SCHEMA, VALUATION_SCHEMA
from resolve.entity_matcher import _as_date, normalize_name

logger = logging.getLogger(__name__)


def ids_to_recover(
    asa_keys: Iterable[tuple[str, date]],
    snapshot_index: Mapping[tuple[str, date], Sequence[str]],
    existing_ids: set[str],
) -> list[str]:
    """Snapshot ids with one exact name and birth-date hit that we do not already have.

    Two snapshot players sharing the key are skipped, even when one of them is
    already in the extract. A key already loaded is skipped too.
    """
    chosen: set[str] = set()
    for key in asa_keys:
        hits = list(dict.fromkeys(snapshot_index.get(key, ())))
        if len(hits) != 1:
            continue
        player_id = hits[0]
        if player_id in existing_ids:
            continue
        chosen.add(player_id)
    return sorted(chosen)


def recover_snapshot_players(
    asa_players: pl.DataFrame,
    existing_ids: set[str],
    snapshot: Path,
    *,
    pulled_at: datetime | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return normalized players and valuations for exact ASA name and birth-date hits."""
    empty_players = pl.DataFrame(schema=PLAYER_SCHEMA)
    empty_values = pl.DataFrame(schema=VALUATION_SCHEMA)
    if not snapshot.is_file():
        logger.warning("Transfermarkt snapshot not found at %s; skipping identity recovery", snapshot)
        return empty_players, empty_values
    if asa_players.is_empty() or "player_name" not in asa_players.columns:
        return empty_players, empty_values

    source = DuckDBTransfermarktSource(snapshot, pulled_at=pulled_at or datetime.now(UTC))
    index = _snapshot_index(source.load_name_index())
    keys = _asa_keys(asa_players)
    player_ids = ids_to_recover(keys, index, existing_ids)
    if not player_ids:
        logger.info("No snapshot players to recover outside the MLS filter")
        return empty_players, empty_values

    players = source.load_players_by_ids(player_ids)
    valuations = source.load_valuations_by_ids(player_ids)
    logger.info(
        "Recovered %s snapshot players and %s valuations outside the MLS filter",
        players.height,
        valuations.height,
    )
    return players, valuations


def _asa_keys(asa_players: pl.DataFrame) -> list[tuple[str, date]]:
    keys: list[tuple[str, date]] = []
    birth_column = "birth_date" if "birth_date" in asa_players.columns else "date_of_birth"
    if birth_column not in asa_players.columns:
        return keys
    for row in asa_players.select("player_name", birth_column).iter_rows(named=True):
        name = normalize_name(row.get("player_name"))
        born = _as_date(row.get(birth_column))
        if not name or born is None:
            continue
        keys.append((name, born))
    return keys


def _snapshot_index(frame: pl.DataFrame) -> dict[tuple[str, date], list[str]]:
    index: dict[tuple[str, date], list[str]] = defaultdict(list)
    if frame.is_empty():
        return index
    for row in frame.iter_rows(named=True):
        name = normalize_name(row.get("name"))
        born = _as_date(row.get("date_of_birth"))
        player_id = row.get("player_id")
        if not name or born is None or player_id is None:
            continue
        index[(name, born)].append(str(player_id))
    return index
