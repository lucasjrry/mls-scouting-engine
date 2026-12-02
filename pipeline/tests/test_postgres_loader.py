from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from load.postgres_loader import (
    COMPETITIONS_KEY,
    MARKET_VALUES_KEY,
    PLAYERS_KEY,
    SALARIES_KEY,
    SEASON_STATS_KEY,
    SOURCE_IDS_KEY,
    TEAMS_KEY,
    TRANSFERS_KEY,
    XPASS_RATE_COLUMNS,
    build_season_stats,
    dim_competitions,
    dim_players,
    dim_teams,
    fact_market_values,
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
    }
    sql = migration_path().read_text(encoding="utf-8")
    statements = sql_statements(sql)
    assert len(statements) >= len(tables)

    for table, key in tables.items():
        primary_key = tuple(column.name for column in table.primary_key.columns)
        assert primary_key == key
        rendered = ", ".join(key)
        assert f"PRIMARY KEY ({rendered})" in sql or f"{rendered} text PRIMARY KEY" in sql


def _row(frame: pl.DataFrame, asa_player_id: str) -> dict[str, object]:
    matched = frame.filter(pl.col("asa_player_id") == asa_player_id)
    assert matched.height == 1
    return matched.row(0, named=True)
