"""Fee, contract-month, and Parquet layout tests that do not need a snapshot."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl

from ingest.tm.constants import CONTRACT_SOURCE, SNAPSHOT_AS_OF
from ingest.tm.normalize import (
    contract_months_remaining,
    mls_side_competition,
    normalize_clubs,
    normalize_fee,
    normalize_players,
    normalize_transfers,
    normalize_valuations,
)
from ingest.tm.pull import (
    default_raw_root,
    default_snapshot_path,
    duckdb_raw_root,
    pull_transfermarkt,
    scrape_raw_root,
)

PULLED_AT = datetime(2026, 12, 1, 17, 0, tzinfo=UTC)


def test_normalize_fee_distinguishes_free_and_undisclosed():
    assert normalize_fee(None) == (None, "undisclosed")
    assert normalize_fee(0) == (None, "free")
    assert normalize_fee(-5) == (None, "undisclosed")
    assert normalize_fee(2_000_000) == (2_000_000, "fee")


def test_contract_months_remaining_is_whole_months():
    assert contract_months_remaining(None, date(2027, 6, 30)) is None
    assert contract_months_remaining(date(2026, 1, 15), None) is None
    assert contract_months_remaining(date(2026, 2, 1), date(2025, 1, 1)) is None
    assert contract_months_remaining(date(2026, 1, 15), date(2026, 1, 15)) == 0
    assert contract_months_remaining(date(2026, 1, 15), date(2026, 1, 20)) == 0
    assert contract_months_remaining(date(2026, 1, 15), date(2026, 2, 10)) == 0
    assert contract_months_remaining(date(2026, 1, 15), date(2027, 6, 30)) == 17
    assert contract_months_remaining(date(2024, 7, 1), date(2027, 6, 30)) == 35
    assert contract_months_remaining(SNAPSHOT_AS_OF, date(2027, 6, 30)) == 11


def test_mls_side_prefers_destination():
    assert mls_side_competition("mls", "mlsnp") == "mlsnp"
    assert mls_side_competition("mls", None) == "mls"
    assert mls_side_competition(None, None) is None


def test_normalize_transfers_fee_months_and_competition():
    raw = pl.DataFrame(
        [
            {
                "player_id": 10,
                "player_name": "Player Ten",
                "transfer_date": date(2024, 7, 1),
                "transfer_season": "24/25",
                "from_club_id": 3,
                "to_club_id": 1,
                "from_club_name": "Arsenal",
                "to_club_name": "Atlanta United",
                "from_domestic_competition_id": "GB1",
                "to_domestic_competition_id": "MLS1",
                "transfer_fee": 2_000_000,
                "market_value_in_eur": 4_000_000,
                "contract_expiration_date": date(2027, 6, 30),
            },
            {
                "player_id": 10,
                "player_name": "Player Ten",
                "transfer_date": date(2026, 1, 15),
                "transfer_season": "25/26",
                "from_club_id": 1,
                "to_club_id": 3,
                "from_club_name": "Atlanta United",
                "to_club_name": "Arsenal",
                "from_domestic_competition_id": "MLS1",
                "to_domestic_competition_id": "GB1",
                "transfer_fee": 0,
                "market_value_in_eur": 6_000_000,
                "contract_expiration_date": date(2027, 6, 30),
            },
            {
                "player_id": "11",
                "player_name": "Player Eleven",
                "transfer_date": date(2026, 2, 1),
                "transfer_season": None,
                "from_club_id": "1",
                "to_club_id": "3",
                "from_club_name": "Atlanta United",
                "to_club_name": "Arsenal",
                "from_domestic_competition_id": "MLS1",
                "to_domestic_competition_id": "GB1",
                "transfer_fee": None,
                "market_value_in_eur": None,
                "contract_expiration_date": date(2025, 1, 1),
            },
        ]
    )
    frame = normalize_transfers(raw, pulled_at=PULLED_AT)
    paid = frame.filter(
        (pl.col("tm_player_id") == "10") & (pl.col("transfer_date") == date(2024, 7, 1))
    ).row(0, named=True)
    assert paid["fee_eur"] == 2_000_000
    assert paid["fee_kind"] == "fee"
    assert paid["competition_id"] == "mls"
    assert paid["to_competition_id"] == "mls"
    assert paid["from_competition_id"] is None
    assert paid["contract_months_remaining"] == 35
    assert paid["tm_market_value_eur"] == 4_000_000
    assert paid["as_of_date"] == date(2024, 7, 1)
    assert paid["contract_source"] == CONTRACT_SOURCE
    assert paid["from_tm_club_id"] == "3"

    free = frame.filter(pl.col("transfer_date") == date(2026, 1, 15)).row(0, named=True)
    assert free["fee_eur"] is None
    assert free["fee_kind"] == "free"
    assert free["competition_id"] == "mls"
    assert free["from_competition_id"] == "mls"
    assert free["to_competition_id"] is None
    assert free["contract_months_remaining"] == 17

    undisclosed = frame.filter(pl.col("tm_player_id") == "11").row(0, named=True)
    assert undisclosed["fee_kind"] == "undisclosed"
    assert undisclosed["fee_eur"] is None
    assert undisclosed["contract_months_remaining"] is None


def test_normalize_players_uses_snapshot_cutoff():
    raw = pl.DataFrame(
        [
            {
                "player_id": 10,
                "name": "Player Ten",
                "date_of_birth": date(2000, 1, 15),
                "current_club_domestic_competition_id": "MLS1",
                "contract_expiration_date": date(2027, 6, 30),
                "market_value_in_eur": 5_000_000,
            }
        ]
    )
    row = normalize_players(raw, pulled_at=PULLED_AT, as_of=SNAPSHOT_AS_OF).row(0, named=True)
    assert row["tm_player_id"] == "10"
    assert row["competition_id"] == "mls"
    assert row["contract_months_remaining"] == 11
    assert row["contract_source"] == CONTRACT_SOURCE
    assert row["tm_market_value_eur"] == 5_000_000


def test_normalize_clubs_drops_non_mls_competitions():
    raw = pl.DataFrame(
        [
            {"club_id": "1", "name": "Atlanta United", "domestic_competition_id": "MLS1"},
            {"club_id": "2", "name": "Atlanta United 2", "domestic_competition_id": "MNP3"},
            {"club_id": "3", "name": "Arsenal", "domestic_competition_id": "GB1"},
        ]
    )
    frame = normalize_clubs(raw, pulled_at=PULLED_AT)
    assert frame.height == 2
    assert set(frame["competition_id"]) == {"mls", "mlsnp"}
    assert set(frame["tm_competition_id"]) == {"MLS1", "MNP3"}


def test_default_paths_follow_the_asa_raw_root():
    assert default_raw_root().parts[-3:] == ("data", "raw", "tm")
    assert default_snapshot_path().parts[-2:] == ("external", "transfermarkt-datasets.duckdb")


def test_duckdb_and_scrape_roots_stay_apart():
    snapshot = duckdb_raw_root()
    day = scrape_raw_root(date(2026, 12, 2))
    later = scrape_raw_root(date(2026, 12, 3))
    assert snapshot == default_raw_root() / "source=duckdb"
    assert day == default_raw_root() / "source=scrape" / "as_of=2026-12-02"
    assert later != day
    assert default_raw_root() not in (snapshot, day)


class _StaticSource:
    def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
        self._frames = frames

    def load_players(self) -> pl.DataFrame:
        return self._frames["players"]

    def load_clubs(self) -> pl.DataFrame:
        return self._frames["clubs"]

    def load_transfers(self) -> pl.DataFrame:
        return self._frames["transfers"]

    def load_valuations(self) -> pl.DataFrame:
        return self._frames["valuations"]


def test_pull_writes_hive_paths_from_any_source(tmp_path):
    source = _StaticSource(
        {
            "players": normalize_players(
                pl.DataFrame(),
                pulled_at=PULLED_AT,
                as_of=SNAPSHOT_AS_OF,
            ),
            "clubs": normalize_clubs(pl.DataFrame(), pulled_at=PULLED_AT),
            "transfers": normalize_transfers(pl.DataFrame(), pulled_at=PULLED_AT),
            "valuations": normalize_valuations(pl.DataFrame(), pulled_at=PULLED_AT),
        }
    )
    pull_transfermarkt(source, raw_root=tmp_path)
    for name in ("players", "clubs", "transfers", "valuations"):
        path = tmp_path / f"dataset={name}" / "data.parquet"
        assert path.is_file()
        assert pl.read_parquet(path).is_empty()
