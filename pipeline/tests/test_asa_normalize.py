from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from ingest.normalize import (
    normalize_goals_added,
    normalize_players,
    normalize_salaries,
    normalize_xpass,
)

FIXTURES = Path(__file__).parent / "fixtures"
PULLED_AT = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def _load(name: str) -> pl.DataFrame:
    return pl.DataFrame(json.loads((FIXTURES / name).read_text(encoding="utf-8")))


def test_normalize_goals_added_pivots_outfield_actions():
    frame = normalize_goals_added(
        _load("goals_added_outfield.json"),
        competition_id="mls",
        entity="player",
        stage_name="Regular Season",
        pulled_at=PULLED_AT,
    )

    assert frame.height == 1
    row = frame.row(0, named=True)
    assert row["asa_player_id"] == "0Oq63YndQ6"
    assert row["season"] == 2025
    assert row["minutes"] == 3268
    assert row["goals_added_fouling"] == 0.731
    assert row["goals_added_claiming"] is None
    expected_total = -1.2042 + 0.731 + 1.9076 + 0.2175 + 4.4252 + 0.9518
    assert abs(row["goals_added"] - expected_total) < 1e-9


def test_normalize_goals_added_keeps_goalkeeper_actions():
    frame = normalize_goals_added(
        _load("goals_added_goalkeeper.json"),
        competition_id="mls",
        entity="goalkeeper",
        stage_name="Regular Season",
        pulled_at=PULLED_AT,
    )

    assert frame.height == 1
    row = frame.row(0, named=True)
    assert row["entity"] == "goalkeeper"
    assert row["goals_added_shotstopping"] == 6.2603
    assert row["goals_added_dribbling"] is None
    expected_total = 0.0745 + -0.2304 + 0.1664 + 2.036 + 6.2603 + -0.7213
    assert abs(row["goals_added"] - expected_total) < 1e-9


def test_normalize_goals_added_empty_input_has_schema():
    frame = normalize_goals_added(
        pl.DataFrame(),
        competition_id="mlsnp",
        entity="player",
        stage_name="Regular Season",
        pulled_at=PULLED_AT,
    )
    assert frame.height == 0
    assert "goals_added_fouling" in frame.columns
    assert "asa_player_id" in frame.columns


def test_normalize_xpass_maps_completion_percentage():
    frame = normalize_xpass(
        _load("xpass.json"),
        competition_id="mls",
        stage_name="Regular Season",
        pulled_at=PULLED_AT,
    )
    assert frame.height == 1
    row = frame.row(0, named=True)
    assert row["xpass"] == 0.83
    assert row["pass_completion_percentage"] == 0.8323
    assert row["passes_completed_over_expected"] == 3.3022
    assert row["passes_completed_over_expected_p100"] == 0.2279
    assert row["attempted_passes"] == 1449
    assert row["count_games"] == 39


def test_normalize_players_coerces_empty_dict_season_name():
    # Match itscalledsoccer Object-dtype season_name (mixed list/str/{}).
    frame = pl.DataFrame(
        {
            "player_id": ["0Oq6006M6D", "abc"],
            "player_name": ["Ugo Ihemelu", "Active Player"],
            "season_name": pl.Series([{}, ["2025", "2026"]], dtype=pl.Object),
        }
    )
    out = normalize_players(frame, competition_id="mls", pulled_at=PULLED_AT)
    assert out.height == 2
    by_id = {row["asa_player_id"]: row["seasons"] for row in out.to_dicts()}
    assert by_id["0Oq6006M6D"] == []
    assert by_id["abc"] == [2025, 2026]


def test_normalize_salaries_keeps_multiple_releases_and_null_designation():
    frame = normalize_salaries(
        _load("salaries.json"),
        competition_id="mls",
        pulled_at=PULLED_AT,
    )
    assert frame.height == 2
    assert frame["mlspa_release"].to_list() == ["2025-05-23", "2025-10-01"]
    assert frame["roster_designation"].null_count() == 2
    assert frame["season"].to_list() == [2025, 2025]
