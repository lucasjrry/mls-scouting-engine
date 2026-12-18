from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl

from load.postgres_loader import (
    CLUB_SPELLS_KEY,
    COMPETITIONS_KEY,
    MARKET_VALUES_KEY,
    PLAYER_PROFILE_KEY,
    PLAYERS_KEY,
    SALARIES_KEY,
    SEASON_STATS_KEY,
    SOURCE_IDS_KEY,
    TEAMS_KEY,
    TRANSFERS_KEY,
    XPASS_RATE_COLUMNS,
    _delete_replaced_transfer_proxies,
    _replace_club_spells,
    build_season_stats,
    dim_competitions,
    dim_players,
    dim_teams,
    fact_club_spells,
    fact_market_values,
    fact_player_profile,
    fact_player_salaries,
    fact_player_season_stats,
    fact_transfers,
    migration_path,
    player_source_ids,
    sql_statements,
)


def test_build_season_stats_outer_joins_and_nulls_missing_xpass_columns():
    pulled = datetime(2026, 1, 1, tzinfo=UTC)
    goals = pl.DataFrame(
        {
            "competition_id": ["mls", "mls"],
            "asa_player_id": ["a", "b"],
            "asa_team_id": ["t", "t"],
            "season": [2025, 2025],
            "stage_name": ["Regular Season", "Regular Season"],
            "entity": ["player", "goalkeeper"],
            "general_position": ["CM", None],
            "minutes": [100, 90],
            "goals_added": [1.5, 0.2],
            "pulled_at": [pulled, pulled],
        }
    )
    xpass = pl.DataFrame(
        {
            "competition_id": ["mls", "mls"],
            "asa_player_id": ["a", "c"],
            "asa_team_id": ["t", "t"],
            "season": [2025, 2025],
            "stage_name": ["Regular Season", "Regular Season"],
            "general_position": ["CM", "ST"],
            "minutes": [100, 40],
            "xpass": [0.8, 0.7],
            "attempted_passes": [10, 4],
            "count_games": [2, 1],
            "pulled_at": [pulled, pulled],
        }
    )

    stats = build_season_stats(goals, xpass)

    assert stats.height == 3
    matched = _row(stats, "a")
    assert matched["goals_added"] == 1.5
    assert matched["xpass"] == 0.8
    assert matched["attempted_passes"] == 10
    assert matched["entity"] == "player"
    for column in XPASS_RATE_COLUMNS:
        if column == "xpass":
            continue
        assert matched[column] is None

    goalkeeper = _row(stats, "b")
    assert goalkeeper["entity"] == "goalkeeper"
    assert goalkeeper["xpass"] is None
    assert goalkeeper["goals_added"] == 0.2

    xpass_only = _row(stats, "c")
    assert xpass_only["entity"] == "player"
    assert xpass_only["goals_added"] is None
    assert xpass_only["xpass"] == 0.7
    assert xpass_only["minutes"] == 40


def test_upsert_conflict_targets_match_migration_primary_keys():
    tables = {
        dim_competitions: COMPETITIONS_KEY,
        dim_teams: TEAMS_KEY,
        dim_players: PLAYERS_KEY,
        player_source_ids: SOURCE_IDS_KEY,
        fact_player_season_stats: SEASON_STATS_KEY,
        fact_player_salaries: SALARIES_KEY,
        fact_transfers: TRANSFERS_KEY,
        fact_market_values: MARKET_VALUES_KEY,
        fact_player_profile: PLAYER_PROFILE_KEY,
        fact_club_spells: CLUB_SPELLS_KEY,
    }
    sql = migration_path().read_text(encoding="utf-8")
    statements = sql_statements(sql)
    assert len(statements) >= len(tables)

    for table, key in tables.items():
        primary_key = tuple(column.name for column in table.primary_key.columns)
        assert primary_key == key
        rendered = ", ".join(key)
        assert f"PRIMARY KEY ({rendered})" in sql or f"{rendered} text PRIMARY KEY" in sql


def test_replaced_proxy_delete_targets_only_that_key():
    proxies = pl.DataFrame(
        {
            "tm_player_id": ["10"],
            "transfer_date": [date(2026, 7, 1)],
            "from_tm_club_id": ["813"],
            "to_tm_club_id": ["82686"],
        }
    ).with_columns(pl.col("transfer_date").cast(pl.Date))
    conn = _RecordingConn()

    deleted = _delete_replaced_transfer_proxies(conn, proxies)

    assert deleted == 1
    sql = "\n".join(call[0] for call in conn.calls)
    assert "DELETE FROM facts.fact_transfers" in sql
    assert "load_replaced_transfers" in sql
    inserted = [call[1] for call in conn.calls if call[1]]
    assert inserted == [
        [
            {
                "tm_player_id": "10",
                "transfer_date": date(2026, 7, 1),
                "from_tm_club_id": "813",
                "to_tm_club_id": "82686",
            }
        ]
    ]


def test_replace_club_spells_deletes_the_derived_table():
    conn = _RecordingConn()
    written = _replace_club_spells(conn, pl.DataFrame())
    assert written == 0
    sql = "\n".join(call[0] for call in conn.calls)
    assert "DELETE FROM facts.fact_club_spells" in sql
    migration = migration_path().read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS facts.fact_club_spells" in migration
    assert "fact_club_spells_one_open" in migration
    assert "CREATE TABLE IF NOT EXISTS facts.fact_player_profile" in migration


def test_empty_proxy_frame_deletes_nothing():
    conn = _RecordingConn()
    deleted = _delete_replaced_transfer_proxies(
        conn,
        pl.DataFrame(
            schema={
                "tm_player_id": pl.Utf8,
                "transfer_date": pl.Date,
                "from_tm_club_id": pl.Utf8,
                "to_tm_club_id": pl.Utf8,
            }
        ),
    )
    assert deleted == 0
    assert conn.calls == []


class _RecordingConn:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def execute(self, statement: object, params: object = None) -> _Result:
        sql = str(statement)
        self.calls.append((sql, params))
        if "DELETE FROM facts.fact_transfers" in sql:
            return _Result(1)
        return _Result(0)


class _Result:
    def __init__(self, rowcount: int) -> None:
        self.rowcount = rowcount


def _row(frame: pl.DataFrame, asa_player_id: str) -> dict[str, object]:
    matched = frame.filter(pl.col("asa_player_id") == asa_player_id)
    assert matched.height == 1
    return matched.row(0, named=True)
