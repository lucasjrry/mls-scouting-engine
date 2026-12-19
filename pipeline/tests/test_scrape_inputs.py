"""Scrape squads stay visible when a later day has no squad files."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from resolve.inputs import (
    combine_valuations,
    read_latest_scrape_players,
    read_latest_scrape_valuations,
)


def test_latest_scrape_players_skip_a_later_day_without_a_squad(tmp_path: Path):
    squad = tmp_path / "as_of=2026-12-02" / "dataset=players"
    squad.mkdir(parents=True)
    pl.DataFrame(
        {
            "tm_player_id": ["357842"],
            "player_name": ["Kai Wagner"],
        }
    ).write_parquet(squad / "data.parquet")
    (tmp_path / "as_of=2026-12-18" / "profile=889425").mkdir(parents=True)

    players = read_latest_scrape_players(tmp_path)
    assert players["tm_player_id"].to_list() == ["357842"]
    assert players["player_name"].to_list() == ["Kai Wagner"]


def test_latest_scrape_valuations_skip_a_later_transfers_day(tmp_path: Path):
    panel = tmp_path / "as_of=2026-12-02" / "dataset=valuations"
    panel.mkdir(parents=True)
    pl.DataFrame(
        {
            "tm_player_id": ["357842"],
            "as_of_date": [date(2026, 12, 2)],
            "tm_club_id": ["25467"],
            "tm_market_value_eur": [4_000_000],
        }
    ).write_parquet(panel / "data.parquet")
    (tmp_path / "as_of=2026-12-16" / "dataset=transfers").mkdir(parents=True)

    values = read_latest_scrape_valuations(tmp_path)
    assert values["tm_market_value_eur"].to_list() == [4_000_000]
    combined = combine_valuations(
        pl.DataFrame(
            {
                "tm_player_id": ["357842"],
                "as_of_date": [date(2026, 6, 11)],
                "tm_club_id": ["25467"],
                "tm_market_value_eur": [3_500_000],
            }
        ),
        values,
    )
    assert combined.height == 2
    assert combined["as_of_date"].to_list() == [date(2026, 6, 11), date(2026, 12, 2)]
