"""Read the July 2026 Transfermarkt DuckDB snapshot."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import polars as pl

from ingest.tm.constants import (
    MLS_APPEARANCE_COMPETITION,
    REQUIRED_TABLES,
    SNAPSHOT_AS_OF,
    TM_COMPETITION_IDS,
)
from ingest.tm.normalize import (
    normalize_clubs,
    normalize_players,
    normalize_transfers,
    normalize_valuations,
)

logger = logging.getLogger(__name__)


def _sql_list(codes: tuple[str, ...]) -> str:
    return ", ".join(f"'{code}'" for code in codes)


def _universe_ctes() -> str:
    """MLS/MLSNP clubs plus every player who has played in or moved through them."""
    competitions = _sql_list(TM_COMPETITION_IDS)
    return f"""
    mls_clubs AS (
        SELECT club_id
        FROM clubs
        WHERE domestic_competition_id IN ({competitions})
    ),
    universe AS (
        SELECT DISTINCT CAST(player_id AS VARCHAR) AS player_id
        FROM appearances
        WHERE competition_id = '{MLS_APPEARANCE_COMPETITION}'
        UNION
        SELECT CAST(player_id AS VARCHAR) AS player_id
        FROM players
        WHERE current_club_domestic_competition_id IN ({competitions})
        UNION
        SELECT CAST(player_id AS VARCHAR) AS player_id
        FROM transfers
        WHERE CAST(from_club_id AS VARCHAR) IN (
                SELECT CAST(club_id AS VARCHAR) FROM mls_clubs
            )
            OR CAST(to_club_id AS VARCHAR) IN (
                SELECT CAST(club_id AS VARCHAR) FROM mls_clubs
            )
    )
    """


def _players_sql() -> str:
    return f"""
    WITH {_universe_ctes()}
    SELECT
        p.player_id,
        p."name" AS "name",
        p.date_of_birth,
        p.country_of_citizenship,
        p.position,
        p.sub_position,
        p.current_club_id,
        p.current_club_name,
        p.current_club_domestic_competition_id,
        p.contract_expiration_date,
        p.market_value_in_eur,
        p.url
    FROM players AS p
    WHERE CAST(p.player_id AS VARCHAR) IN (SELECT player_id FROM universe)
    """


def _clubs_sql() -> str:
    competitions = _sql_list(TM_COMPETITION_IDS)
    return f"""
    SELECT
        club_id,
        "name" AS "name",
        domestic_competition_id
    FROM clubs
    WHERE domestic_competition_id IN ({competitions})
    """


def _transfers_sql() -> str:
    return f"""
    WITH {_universe_ctes()}
    SELECT
        t.player_id,
        t.player_name,
        t.transfer_date,
        t.transfer_season,
        t.from_club_id,
        t.to_club_id,
        t.from_club_name,
        t.to_club_name,
        fc.domestic_competition_id AS from_domestic_competition_id,
        tc.domestic_competition_id AS to_domestic_competition_id,
        t.transfer_fee,
        t.market_value_in_eur,
        p.contract_expiration_date
    FROM transfers AS t
    LEFT JOIN clubs AS fc
        ON CAST(t.from_club_id AS VARCHAR) = CAST(fc.club_id AS VARCHAR)
    LEFT JOIN clubs AS tc
        ON CAST(t.to_club_id AS VARCHAR) = CAST(tc.club_id AS VARCHAR)
    LEFT JOIN players AS p
        ON CAST(t.player_id AS VARCHAR) = CAST(p.player_id AS VARCHAR)
    WHERE CAST(t.from_club_id AS VARCHAR) IN (
            SELECT CAST(club_id AS VARCHAR) FROM mls_clubs
        )
        OR CAST(t.to_club_id AS VARCHAR) IN (
            SELECT CAST(club_id AS VARCHAR) FROM mls_clubs
        )
    """


def _valuations_sql() -> str:
    return f"""
    WITH {_universe_ctes()}
    SELECT
        v.player_id,
        v."date" AS "date",
        v.market_value_in_eur,
        v.current_club_id,
        v.current_club_name,
        v.player_club_domestic_competition_id
    FROM player_valuations AS v
    WHERE CAST(v.player_id AS VARCHAR) IN (SELECT player_id FROM universe)
    """


def _numeric_id_list(player_ids: list[str]) -> str:
    """Quote numeric Transfermarkt ids for an IN list."""
    quoted: list[str] = []
    for player_id in player_ids:
        if not str(player_id).isdigit():
            raise ValueError(f"Transfermarkt player id must be numeric, got {player_id!r}")
        quoted.append(f"'{player_id}'")
    return ", ".join(quoted)


def _players_by_ids_sql(id_list: str) -> str:
    return f"""
    SELECT
        p.player_id,
        p."name" AS "name",
        p.date_of_birth,
        p.country_of_citizenship,
        p.position,
        p.sub_position,
        p.current_club_id,
        p.current_club_name,
        p.current_club_domestic_competition_id,
        p.contract_expiration_date,
        p.market_value_in_eur,
        p.url
    FROM players AS p
    WHERE CAST(p.player_id AS VARCHAR) IN ({id_list})
    """


def _valuations_by_ids_sql(id_list: str) -> str:
    return f"""
    SELECT
        v.player_id,
        v."date" AS "date",
        v.market_value_in_eur,
        v.current_club_id,
        v.current_club_name,
        v.player_club_domestic_competition_id
    FROM player_valuations AS v
    WHERE CAST(v.player_id AS VARCHAR) IN ({id_list})
    """


def _name_index_sql() -> str:
    return """
    SELECT
        CAST(player_id AS VARCHAR) AS player_id,
        "name" AS "name",
        date_of_birth
    FROM players
    WHERE date_of_birth IS NOT NULL
        AND name IS NOT NULL
    """


class DuckDBTransfermarktSource:
    """TransfermarktSource backed by a local transfermarkt-datasets.duckdb file.

    Read-only. Filters clubs to MLS1 and MNP3. Players are anyone who has
    appeared in MLS, currently plays in MLS or MLS NEXT Pro, or has a
    transfer into or out of those clubs. Transfers are only the moves that
    touch those clubs. Valuations are the full history for that player set.
    """

    def __init__(self, snapshot: Path, *, pulled_at: datetime | None = None) -> None:
        self.snapshot = Path(snapshot)
        self.pulled_at = pulled_at or datetime.now(UTC)

    def load_players(self) -> pl.DataFrame:
        frame = normalize_players(
            self._fetch(_players_sql()),
            pulled_at=self.pulled_at,
            as_of=SNAPSHOT_AS_OF,
        )
        logger.info("Normalized %s players from %s", frame.height, self.snapshot)
        return frame

    def load_clubs(self) -> pl.DataFrame:
        frame = normalize_clubs(self._fetch(_clubs_sql()), pulled_at=self.pulled_at)
        logger.info("Normalized %s clubs from %s", frame.height, self.snapshot)
        return frame

    def load_transfers(self) -> pl.DataFrame:
        frame = normalize_transfers(self._fetch(_transfers_sql()), pulled_at=self.pulled_at)
        logger.info("Normalized %s transfers from %s", frame.height, self.snapshot)
        return frame

    def load_valuations(self) -> pl.DataFrame:
        frame = normalize_valuations(self._fetch(_valuations_sql()), pulled_at=self.pulled_at)
        logger.info("Normalized %s valuations from %s", frame.height, self.snapshot)
        return frame

    def load_players_by_ids(self, player_ids: list[str]) -> pl.DataFrame:
        """Normalize specific snapshot players, including ones outside the MLS filter."""
        if not player_ids:
            return normalize_players(
                pl.DataFrame(),
                pulled_at=self.pulled_at,
                as_of=SNAPSHOT_AS_OF,
            )
        frame = normalize_players(
            self._fetch(_players_by_ids_sql(_numeric_id_list(player_ids))),
            pulled_at=self.pulled_at,
            as_of=SNAPSHOT_AS_OF,
        )
        logger.info("Normalized %s players by id from %s", frame.height, self.snapshot)
        return frame

    def load_valuations_by_ids(self, player_ids: list[str]) -> pl.DataFrame:
        """Valuation history for specific snapshot players."""
        if not player_ids:
            return normalize_valuations(pl.DataFrame(), pulled_at=self.pulled_at)
        frame = normalize_valuations(
            self._fetch(_valuations_by_ids_sql(_numeric_id_list(player_ids))),
            pulled_at=self.pulled_at,
        )
        logger.info("Normalized %s valuations by id from %s", frame.height, self.snapshot)
        return frame

    def load_name_index(self) -> pl.DataFrame:
        """Every snapshot player id with a name and birth date."""
        return self._fetch(_name_index_sql())

    def _fetch(self, sql: str) -> pl.DataFrame:
        if not self.snapshot.is_file():
            raise FileNotFoundError(
                f"Transfermarkt snapshot not found: {self.snapshot}. "
                "Download transfermarkt-datasets.duckdb into data/external/ (see README)."
            )
        conn = duckdb.connect(str(self.snapshot), read_only=True)
        try:
            found = {
                str(name)
                for (name,) in conn.execute(
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = 'main'
                    """
                ).fetchall()
            }
            missing = REQUIRED_TABLES - found
            if missing:
                raise ValueError(
                    f"Snapshot {self.snapshot} is missing tables {sorted(missing)}. "
                    f"Found {sorted(found)}."
                )
            # DuckDB 2's Relation.pl() imports pyarrow. fetchall keeps dates and
            # decimals as Python values, which the Pydantic boundary already accepts.
            relation = conn.sql(sql)
            columns = [desc[0] for desc in relation.description]
            rows = relation.fetchall()
            if not rows:
                return pl.DataFrame({column: [] for column in columns})
            return pl.DataFrame(rows, schema=columns, orient="row")
        finally:
            conn.close()
