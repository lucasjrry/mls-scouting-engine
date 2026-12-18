"""Club spells derived from a transfer log. No database."""

from __future__ import annotations

import itertools
from datetime import date

import polars as pl
import pytest

from spells.build import NO_CLUB_IDS, SPELL_SCHEMA, build_club_spells


def test_loan_round_trip_is_three_spells():
    spells = build_club_spells(
        _transfers(
            [
                _move(
                    "1",
                    date(2024, 1, 15),
                    "900",
                    "100",
                    to_name="Parent",
                    to_competition_id="mls",
                ),
                _move("1", date(2024, 7, 1), "100", "200", to_name="Loan"),
                _move(
                    "1",
                    date(2025, 1, 10),
                    "200",
                    "100",
                    to_name="Parent",
                    to_competition_id="mls",
                ),
            ]
        )
    )

    assert spells.height == 3
    rows = spells.to_dicts()
    assert [row["tm_club_id"] for row in rows] == ["100", "200", "100"]
    assert "900" not in {row["tm_club_id"] for row in rows}
    assert rows[0]["start_date"] == date(2024, 1, 15)
    assert rows[0]["end_date"] == date(2024, 7, 1)
    assert rows[1]["start_date"] == date(2024, 7, 1)
    assert rows[1]["end_date"] == date(2025, 1, 10)
    assert rows[1]["competition_id"] is None
    assert rows[1]["tm_competition_id"] is None
    assert rows[2]["start_date"] == date(2025, 1, 10)
    assert rows[2]["end_date"] is None
    assert rows[2]["club_name"] == "Parent"
    assert rows[2]["competition_id"] == "mls"
    assert rows[2]["tm_competition_id"] == "MLS1"
    _assert_no_overlap(spells)


def test_same_club_extension_does_not_open_a_spell():
    spells = build_club_spells(
        _transfers(
            [
                _move("1", date(2024, 1, 1), "900", "100", to_name="Parent"),
                _move("1", date(2024, 6, 1), "100", "100", to_name="Parent"),
                _move("1", date(2025, 1, 1), "100", "300", to_name="Next"),
            ]
        )
    )

    assert spells.height == 2
    rows = spells.to_dicts()
    assert rows[0]["tm_club_id"] == "100"
    assert rows[0]["start_date"] == date(2024, 1, 1)
    assert rows[0]["end_date"] == date(2025, 1, 1)
    assert rows[1]["tm_club_id"] == "300"
    assert rows[1]["start_date"] == date(2025, 1, 1)
    assert rows[1]["end_date"] is None
    _assert_no_overlap(spells)


@pytest.mark.parametrize("club_id", sorted(NO_CLUB_IDS))
def test_move_to_non_club_closes_without_opening(club_id: str):
    spells = build_club_spells(
        _transfers(
            [
                _move("1", date(2024, 1, 1), "900", "100", to_name="Club", to_competition_id="mls"),
                _move("1", date(2025, 6, 1), "100", club_id, to_name="Not a club"),
            ]
        )
    )

    assert spells.height == 1
    row = spells.row(0, named=True)
    assert row["tm_club_id"] == "100"
    assert row["end_date"] == date(2025, 6, 1)
    assert row["tm_competition_id"] == "MLS1"
    _assert_no_overlap(spells)


def test_arrival_from_without_club_opens_the_destination():
    spells = build_club_spells(
        _transfers(
            [
                _move(
                    "1",
                    date(2024, 3, 1),
                    "515",
                    "100",
                    to_name="Club",
                    to_competition_id="mls",
                )
            ]
        )
    )

    assert spells.height == 1
    row = spells.row(0, named=True)
    assert row["tm_club_id"] == "100"
    assert row["club_name"] == "Club"
    assert row["start_date"] == date(2024, 3, 1)
    assert row["end_date"] is None
    assert row["tm_competition_id"] == "MLS1"


def test_same_day_reverse_leaves_the_open_club():
    spells = build_club_spells(
        _transfers(
            [
                _move(
                    "1",
                    date(2025, 11, 30),
                    "9",
                    "9636",
                    to_name="Seattle",
                    to_competition_id="mls",
                ),
                _move("1", date(2026, 7, 1), "9636", "626", to_name="New England"),
                _move(
                    "1",
                    date(2026, 7, 1),
                    "626",
                    "9636",
                    to_name="Seattle",
                    to_competition_id="mls",
                ),
            ]
        )
    )

    assert spells.height == 1
    row = spells.row(0, named=True)
    assert row["tm_club_id"] == "9636"
    assert row["club_name"] == "Seattle"
    assert row["start_date"] == date(2025, 11, 30)
    assert row["end_date"] is None


def test_same_day_reverse_with_no_prior_stay_opens_nothing():
    spells = build_club_spells(
        _transfers(
            [
                _move("1", date(2026, 7, 1), "1037", "623", to_name="New York"),
                _move("1", date(2026, 7, 1), "623", "1037", to_name="Chile"),
            ]
        )
    )
    assert spells.is_empty()


def test_same_day_chain_follows_the_previous_destination():
    day = date(2026, 7, 1)
    spells = build_club_spells(
        _transfers(
            [
                _move("1", day, "20", "30", to_name="C"),
                _move("1", day, "10", "20", to_name="B"),
            ]
        )
    )

    rows = spells.to_dicts()
    assert [(row["tm_club_id"], row["end_date"]) for row in rows] == [("20", day), ("30", None)]
    _assert_no_overlap(spells)


def test_broken_chain_still_does_not_overlap():
    spells = build_club_spells(
        _transfers(
            [
                _move("1", date(2024, 1, 1), "9", "1", to_name="Atlanta"),
                _move("1", date(2025, 1, 1), "2", "3", to_name="Chicago"),
            ]
        )
    )

    rows = spells.to_dicts()
    assert rows[0]["tm_club_id"] == "1"
    assert rows[0]["end_date"] == date(2025, 1, 1)
    assert rows[1]["tm_club_id"] == "3"
    assert rows[1]["start_date"] == date(2025, 1, 1)
    assert rows[1]["end_date"] is None
    _assert_no_overlap(spells)


def test_unresolved_player_id_stays_null():
    spells = build_club_spells(
        _transfers(
            [
                _move(
                    "1382515",
                    date(2026, 12, 15),
                    "9",
                    "1",
                    player_id=None,
                    to_name="Los Angeles Galaxy",
                )
            ]
        )
    )

    assert spells.height == 1
    assert spells.row(0, named=True)["player_id"] is None
    assert spells.row(0, named=True)["tm_player_id"] == "1382515"


def test_competition_ids_reverse_map_only_mls_and_mlsnp():
    day = date(2024, 1, 1)
    spells = build_club_spells(
        _transfers(
            [
                _move("a", day, "9", "1", to_competition_id="mls"),
                _move("b", day, "9", "2", to_competition_id="mlsnp"),
                _move("c", day, "9", "3", to_competition_id=None),
            ]
        )
    )

    by_player = {row["tm_player_id"]: row for row in spells.to_dicts()}
    assert by_player["a"]["competition_id"] == "mls"
    assert by_player["a"]["tm_competition_id"] == "MLS1"
    assert by_player["b"]["competition_id"] == "mlsnp"
    assert by_player["b"]["tm_competition_id"] == "MNP3"
    assert by_player["c"]["competition_id"] is None
    assert by_player["c"]["tm_competition_id"] is None


def test_empty_log_returns_the_spell_schema():
    spells = build_club_spells(pl.DataFrame())
    assert spells.is_empty()
    assert spells.columns == list(SPELL_SCHEMA)


def _assert_no_overlap(spells: pl.DataFrame) -> None:
    for tm_player_id in spells["tm_player_id"].unique().to_list():
        rows = (
            spells.filter(pl.col("tm_player_id") == tm_player_id)
            .with_columns(pl.col("end_date").is_null().alias("_open"))
            .sort(["start_date", "_open", "tm_club_id"])
            .to_dicts()
        )
        assert sum(row["end_date"] is None for row in rows) <= 1
        if any(row["end_date"] is None for row in rows):
            assert rows[-1]["end_date"] is None
        for previous, nxt in itertools.pairwise(rows):
            assert previous["end_date"] is not None
            assert previous["start_date"] <= previous["end_date"] <= nxt["start_date"]


def _transfers(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns(pl.col("transfer_date").cast(pl.Date))


def _move(
    tm_player_id: str,
    when: date,
    from_id: str,
    to_id: str,
    *,
    player_id: str | None = "p",
    to_name: str | None = None,
    to_competition_id: str | None = None,
) -> dict[str, object]:
    return {
        "tm_player_id": tm_player_id,
        "player_id": player_id,
        "transfer_date": when,
        "from_tm_club_id": from_id,
        "to_tm_club_id": to_id,
        "to_club_name": to_name or to_id,
        "to_competition_id": to_competition_id,
    }
