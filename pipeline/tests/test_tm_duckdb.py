"""DuckDB adapter tests against a tiny on-disk snapshot. No network."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import polars as pl
import pytest

from ingest.cli import main
from ingest.tm.audit import audit_frames, format_audit
from ingest.tm.constants import CONTRACT_SOURCE
from ingest.tm.duckdb import DuckDBTransfermarktSource
from ingest.tm.pull import pull_transfermarkt

PULLED_AT = datetime(2026, 12, 1, 17, 0, tzinfo=UTC)


def build_snapshot(path: Path) -> None:
    """Mirror the published id types: varchar club ids, integer transfer club ids."""
    conn = duckdb.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE clubs (
                club_id VARCHAR,
                name VARCHAR,
                domestic_competition_id VARCHAR
            );
            CREATE TABLE players (
                player_id INTEGER,
                name VARCHAR,
                date_of_birth DATE,
                country_of_citizenship VARCHAR,
                position VARCHAR,
                sub_position VARCHAR,
                current_club_id VARCHAR,
                current_club_name VARCHAR,
                current_club_domestic_competition_id VARCHAR,
                contract_expiration_date DATE,
                market_value_in_eur BIGINT,
                url VARCHAR
            );
            CREATE TABLE appearances (
                player_id INTEGER,
                competition_id VARCHAR
            );
            CREATE TABLE transfers (
                player_id INTEGER,
                player_name VARCHAR,
                transfer_date DATE,
                transfer_season VARCHAR,
                from_club_id INTEGER,
                to_club_id INTEGER,
                from_club_name VARCHAR,
                to_club_name VARCHAR,
                transfer_fee DECIMAL(18, 2),
                market_value_in_eur DECIMAL(18, 2)
            );
            CREATE TABLE player_valuations (
                player_id INTEGER,
                date DATE,
                market_value_in_eur BIGINT,
                current_club_id INTEGER,
                current_club_name VARCHAR,
                player_club_domestic_competition_id VARCHAR
            );
            """
        )
        conn.execute(
            """
            INSERT INTO clubs VALUES
                ('1', 'Atlanta United', 'MLS1'),
                ('2', 'Atlanta United 2', 'MNP3'),
                ('3', 'Arsenal', 'GB1');
            INSERT INTO players VALUES
                (10, 'Player Ten', DATE '2000-01-15', 'United States', 'Attack',
                    'Centre-Forward', '1', 'Atlanta United', 'MLS1',
                    DATE '2027-06-30', 5000000, 'https://example.test/10'),
                (11, 'Player Eleven', DATE '1998-05-02', 'Argentina', 'Midfield',
                    'Central Midfield', '3', 'Arsenal', 'GB1',
                    DATE '2025-01-01', 8000000, NULL),
                (12, 'Player Twelve', DATE '1995-03-03', 'England', 'Defender',
                    'Centre-Back', '3', 'Arsenal', 'GB1',
                    DATE '2027-01-01', 1000000, NULL),
                (13, 'Player Thirteen', NULL, 'United States', 'Goalkeeper',
                    'Goalkeeper', '2', 'Atlanta United 2', 'MNP3',
                    NULL, NULL, NULL);
            INSERT INTO appearances VALUES
                (11, 'MLS1'),
                (12, 'GB1');
            INSERT INTO transfers VALUES
                (10, 'Player Ten', DATE '2024-07-01', '24/25', 3, 1,
                    'Arsenal', 'Atlanta United', 2000000, 4000000),
                (10, 'Player Ten', DATE '2026-01-15', '25/26', 1, 3,
                    'Atlanta United', 'Arsenal', 0, 6000000),
                (11, 'Player Eleven', DATE '2026-02-01', '25/26', 1, 3,
                    'Atlanta United', 'Arsenal', NULL, 1500000),
                (12, 'Player Twelve', DATE '2022-01-01', '21/22', 3, 99,
                    'Arsenal', 'Somewhere', 100, 100);
            INSERT INTO player_valuations VALUES
                (10, DATE '2024-06-01', 3500000, 3, 'Arsenal', 'GB1'),
                (10, DATE '2025-06-01', 5000000, 1, 'Atlanta United', 'MLS1'),
                (11, DATE '2023-01-01', 1000000, 1, 'Atlanta United', 'MLS1'),
                (12, DATE '2024-01-01', 100, 3, 'Arsenal', 'GB1'),
                (13, DATE '2025-01-01', 50000, 2, 'Atlanta United 2', 'MNP3');
            """
        )
    finally:
        conn.close()


def _row(frame: pl.DataFrame, **equals: object) -> dict:
    filtered = frame
    for column, value in equals.items():
        filtered = filtered.filter(pl.col(column) == value)
    assert filtered.height == 1
    return filtered.row(0, named=True)


def test_duckdb_source_filters_mls_universe_and_normalizes(tmp_path: Path):
    snapshot = tmp_path / "transfermarkt.duckdb"
    build_snapshot(snapshot)
    source = DuckDBTransfermarktSource(snapshot, pulled_at=PULLED_AT)
    raw_root = tmp_path / "tm"
    frames = pull_transfermarkt(source, raw_root=raw_root)

    players = frames["players"]
    assert set(players["tm_player_id"]) == {"10", "11", "13"}
    ten = _row(players, tm_player_id="10")
    assert ten["competition_id"] == "mls"
    assert ten["contract_months_remaining"] == 11
    assert ten["contract_source"] == CONTRACT_SOURCE
    assert ten["date_of_birth"] == date(2000, 1, 15)
    assert ten["pulled_at"] == PULLED_AT
    abroad = _row(players, tm_player_id="11")
    assert abroad["competition_id"] is None
    assert abroad["contract_months_remaining"] is None
    reserve = _row(players, tm_player_id="13")
    assert reserve["competition_id"] == "mlsnp"
    assert reserve["date_of_birth"] is None
    assert reserve["contract_expiration_date"] is None

    clubs = frames["clubs"]
    assert clubs.height == 2
    assert _row(clubs, tm_club_id="1")["tm_competition_id"] == "MLS1"
    assert _row(clubs, tm_club_id="2")["competition_id"] == "mlsnp"

    transfers = frames["transfers"]
    assert transfers.height == 3
    assert "12" not in set(transfers["tm_player_id"])
    paid = _row(transfers, tm_player_id="10", transfer_date=date(2024, 7, 1))
    assert paid["fee_eur"] == 2_000_000
    assert paid["fee_kind"] == "fee"
    assert paid["competition_id"] == "mls"
    assert paid["from_competition_id"] is None
    assert paid["to_competition_id"] == "mls"
    assert paid["from_tm_club_id"] == "3"
    assert paid["to_tm_club_id"] == "1"
    assert paid["contract_months_remaining"] == 35
    assert paid["tm_market_value_eur"] == 4_000_000
    assert paid["as_of_date"] == date(2024, 7, 1)
    free = _row(transfers, tm_player_id="10", transfer_date=date(2026, 1, 15))
    assert free["fee_kind"] == "free"
    assert free["fee_eur"] is None
    assert free["competition_id"] == "mls"
    assert free["from_competition_id"] == "mls"
    assert free["contract_months_remaining"] == 17
    undisclosed = _row(transfers, tm_player_id="11")
    assert undisclosed["fee_kind"] == "undisclosed"
    assert undisclosed["contract_months_remaining"] is None

    valuations = frames["valuations"]
    assert valuations.height == 4
    assert "12" not in set(valuations["tm_player_id"])
    abroad_value = _row(valuations, tm_player_id="10", as_of_date=date(2024, 6, 1))
    assert abroad_value["competition_id"] is None
    mls_value = _row(valuations, tm_player_id="10", as_of_date=date(2025, 6, 1))
    assert mls_value["competition_id"] == "mls"
    assert _row(valuations, tm_player_id="13")["competition_id"] == "mlsnp"

    for name in ("players", "clubs", "transfers", "valuations"):
        written = pl.read_parquet(raw_root / f"dataset={name}" / "data.parquet")
        assert written.height == frames[name].height

    report = audit_frames(frames)
    text = format_audit(report)
    assert report.players == 3
    assert report.clubs_by_competition == {"mls": 1, "mlsnp": 1}
    assert report.fee_kind_counts == {"fee": 1, "free": 1, "undisclosed": 1}
    assert report.undisclosed_share == pytest.approx(1 / 3)
    assert report.transfers_with_contract_months == 2
    assert report.valuation_min == date(2023, 1, 1)
    assert report.valuation_max == date(2025, 6, 1)
    assert report.max_transfer_date == date(2026, 2, 1)
    assert report.players_missing_birth_date == 1
    assert report.players_missing_contract_expiration == 1
    assert "players=3" in text
    assert "WARNING" not in text

    mls_only = dict(frames)
    mls_only["clubs"] = clubs.filter(pl.col("competition_id") == "mls")
    warning = format_audit(audit_frames(mls_only))
    assert "clubs_mlsnp=0" in warning
    assert "WARNING" in warning
    assert "MNP3" in warning


def test_missing_snapshot_raises(tmp_path: Path):
    source = DuckDBTransfermarktSource(tmp_path / "missing.duckdb", pulled_at=PULLED_AT)
    with pytest.raises(FileNotFoundError, match="not found"):
        source.load_players()


def test_missing_tables_raise(tmp_path: Path):
    path = tmp_path / "partial.duckdb"
    conn = duckdb.connect(str(path))
    conn.execute("CREATE TABLE players (player_id INTEGER)")
    conn.close()
    source = DuckDBTransfermarktSource(path, pulled_at=PULLED_AT)
    with pytest.raises(ValueError, match="missing tables"):
        source.load_clubs()


def test_cli_audit_prints_coverage(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    snapshot = tmp_path / "transfermarkt.duckdb"
    build_snapshot(snapshot)
    raw_root = tmp_path / "raw"
    code = main(
        [
            "tm",
            "pull",
            "--snapshot",
            str(snapshot),
            "--raw-root",
            str(raw_root),
            "--audit",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "Transfermarkt pull complete" in output
    assert "players=3" in output
    assert "fee_undisclosed=1" in output
    assert "max_transfer_date=2026-02-01" in output
    assert "WARNING" not in output
    assert (raw_root / "dataset=players" / "data.parquet").is_file()


def test_by_id_reads_players_outside_the_mls_filter(tmp_path: Path):
    snapshot = tmp_path / "transfermarkt.duckdb"
    build_snapshot(snapshot)
    source = DuckDBTransfermarktSource(snapshot, pulled_at=PULLED_AT)

    players = source.load_players_by_ids(["12"])
    assert players["tm_player_id"].to_list() == ["12"]
    assert players["player_name"].to_list() == ["Player Twelve"]
    assert players["competition_id"].to_list() == [None]

    valuations = source.load_valuations_by_ids(["12"])
    assert valuations.height == 1
    assert valuations["tm_market_value_eur"].to_list() == [100]
    assert source.load_players_by_ids([]).is_empty()


def test_cli_missing_snapshot_returns_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = main(
        [
            "tm",
            "pull",
            "--snapshot",
            str(tmp_path / "missing.duckdb"),
            "--raw-root",
            str(tmp_path / "raw"),
        ]
    )
    assert code == 1
    assert "Snapshot not found" in capsys.readouterr().err
