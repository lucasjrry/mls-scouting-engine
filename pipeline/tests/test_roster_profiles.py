"""Offline roster-profile parse, match, and as-of salary fill."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from ingest.mls.parse import map_designation, parse_roster_profile_text
from ingest.mls.registry import load_registry
from load.roster_designation import RosterOverride, fill_roster_designations

FIXTURE = Path(__file__).parent / "fixtures" / "roster_profile_sample.txt"


def _clubs() -> dict[str, str]:
    _, clubs = load_registry()
    return clubs


def test_label_map_young_dp_and_generation_adidas():
    assert map_designation("Young Designated Player") == "dp"
    assert map_designation("Designated Player") == "dp"
    assert map_designation("U22 Initiative") == "u22_initiative"
    assert map_designation("TAM Player") == "tam"
    assert map_designation("Homegrown Player") == "homegrown"
    assert map_designation("Generation adidas") is None
    assert map_designation("Player Professional Development Role") is None
    assert map_designation("Professional Player Development Role") is None
    assert map_designation(None) is None


def test_parse_sample_profile_text():
    rows = parse_roster_profile_text(FIXTURE.read_text(encoding="utf-8"), clubs=_clubs())
    by_name = {row.player_name: row for row in rows}

    assert by_name["Thiago Almada"].roster_designation == "dp"
    assert by_name["Miguel Almirón"].roster_designation == "dp"
    assert by_name["Edwin Mosquera"].roster_designation == "u22_initiative"
    assert by_name["Luis Abram"].roster_designation == "tam"
    assert by_name["Luke Brennan"].roster_designation == "homegrown"
    assert by_name["CJ Fodrey"].raw_designation == "Generation adidas"
    assert by_name["CJ Fodrey"].roster_designation is None
    assert by_name["Brad Guzan"].roster_designation is None
    assert by_name["Jordan Morris"].roster_designation == "dp"
    assert by_name["Adrian Gill"].player_name == "Adrian Gill"
    assert by_name["Andrew Farrell"].raw_designation == "Player Professional Development Role"
    assert by_name["Benjamin Cremaschi"].roster_designation == "u22_initiative"
    assert by_name["Serge Ngoma Jr."].roster_designation == "homegrown"
    assert by_name["Serge Ngoma Jr."].asa_team_id == "APk5LGOMOW"
    assert by_name["Ethan Bandré"].raw_designation is None
    assert by_name["Moïse Bombito"].raw_designation == "Generation adidas"
    assert by_name["Giuseppe Bovalina"].player_name == "Giuseppe Bovalina"
    assert {row.as_of_date for row in rows} == {date(2025, 5, 1)}


def _salary_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "competition_id": ["mls"] * 5,
            "asa_player_id": ["alm", "alm", "bren", "abram", "early"],
            "asa_team_id": ["KAqBN0Vqbg"] * 5,
            "season": [2025, 2025, 2025, 2025, 2025],
            "mlspa_release": [
                "2025-05-23",
                "2025-10-01",
                "2025-05-23",
                "2025-05-23",
                "2025-02-01",
            ],
            "roster_designation": [None, None, None, None, None],
        }
    )


def _player_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "asa_player_id": ["alm", "bren", "abram", "early"],
            "player_name": ["Miguel Almiron", "Luke Brennan", "Luis Abram", "Early Release"],
        }
    )


def _profile_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "as_of_date": [
                date(2025, 3, 3),
                date(2025, 5, 1),
                date(2025, 5, 1),
                date(2025, 9, 18),
                date(2025, 9, 18),
            ],
            "season": [2025, 2025, 2025, 2025, 2025],
            "asa_team_id": ["KAqBN0Vqbg"] * 5,
            "club_header": ["ATLANTA UNITED"] * 5,
            "player_name": [
                "Miguel Almirón",
                "Miguel Almirón",
                "Luke Brennan",
                "Miguel Almirón",
                "Luis Abram",
            ],
            "raw_designation": [
                "TAM Player",
                "Designated Player",
                "Homegrown Player",
                "Designated Player",
                "TAM Player",
            ],
            "roster_designation": ["tam", "dp", "homegrown", "dp", "tam"],
        }
    )


def test_as_of_join_uses_latest_snapshot_on_or_before_release():
    filled, audit = fill_roster_designations(
        _salary_frame(),
        _player_frame(),
        _profile_frame(),
    )
    by_key = {
        (row["asa_player_id"], row["mlspa_release"]): row["roster_designation"]
        for row in filled.iter_rows(named=True)
    }
    assert by_key[("alm", "2025-05-23")] == "dp"
    assert by_key[("alm", "2025-10-01")] == "dp"
    assert by_key[("bren", "2025-05-23")] == "homegrown"
    assert by_key[("abram", "2025-05-23")] is None
    assert by_key[("early", "2025-02-01")] is None
    assert audit.is_empty()

    again, _ = fill_roster_designations(filled, _player_frame(), _profile_frame())
    assert again["roster_designation"].to_list() == filled["roster_designation"].to_list()


def test_later_unmatched_snapshot_does_not_keep_prior_designation():
    salaries = pl.DataFrame(
        {
            "asa_player_id": ["alm"],
            "asa_team_id": ["KAqBN0Vqbg"],
            "season": [2025],
            "mlspa_release": ["2025-10-01"],
            "roster_designation": [None],
        }
    )
    profiles = pl.DataFrame(
        {
            "as_of_date": [date(2025, 5, 1), date(2025, 9, 18)],
            "season": [2025, 2025],
            "asa_team_id": ["KAqBN0Vqbg", "KAqBN0Vqbg"],
            "club_header": ["ATLANTA UNITED", "ATLANTA UNITED"],
            "player_name": ["Miguel Almirón", "Unknown Prospect"],
            "raw_designation": ["Designated Player", "Homegrown Player"],
            "roster_designation": ["dp", "homegrown"],
        }
    )
    filled, audit = fill_roster_designations(salaries, _player_frame(), profiles)
    assert filled["roster_designation"].to_list() == [None]
    assert audit["player_name"].to_list() == ["Unknown Prospect"]


def test_club_constrained_accent_match_and_missing_profiles():
    salaries = pl.DataFrame(
        {
            "asa_player_id": ["alm"],
            "asa_team_id": ["KAqBN0Vqbg"],
            "season": [2025],
            "mlspa_release": ["2025-05-23"],
            "roster_designation": [None],
        }
    )
    filled, _audit = fill_roster_designations(salaries, _player_frame(), _profile_frame())
    assert filled["roster_designation"].to_list() == ["dp"]

    untouched, empty_audit = fill_roster_designations(
        salaries,
        _player_frame(),
        pl.DataFrame(),
    )
    assert untouched["roster_designation"].to_list() == [None]
    assert empty_audit.is_empty()


def test_unmatched_profile_name_lands_in_audit():
    profiles = _profile_frame().vstack(
        pl.DataFrame(
            {
                "as_of_date": [date(2025, 5, 1)],
                "season": [2025],
                "asa_team_id": ["KAqBN0Vqbg"],
                "club_header": ["ATLANTA UNITED"],
                "player_name": ["Unknown Prospect"],
                "raw_designation": ["Homegrown Player"],
                "roster_designation": ["homegrown"],
            }
        )
    )
    _, audit = fill_roster_designations(_salary_frame(), _player_frame(), profiles)
    assert audit.height == 1
    assert audit["player_name"].to_list() == ["Unknown Prospect"]
    assert audit["reason"].to_list() == ["unmatched"]


def test_roster_override_pins_nickname_inside_club():
    salaries = pl.DataFrame(
        {
            "asa_player_id": ["ted"],
            "asa_team_id": ["EKXMeX3Q64"],
            "season": [2024],
            "mlspa_release": ["2024-09-13"],
            "roster_designation": [None],
        }
    )
    players = pl.DataFrame(
        {"asa_player_id": ["ted"], "player_name": ["Ted Ku-Dipietro"]}
    )
    profiles = pl.DataFrame(
        {
            "as_of_date": [date(2024, 5, 1)],
            "season": [2024],
            "asa_team_id": ["EKXMeX3Q64"],
            "club_header": ["D.C. UNITED"],
            "player_name": ["Theodore Ku-Dipietro"],
            "raw_designation": ["Homegrown Player"],
            "roster_designation": ["homegrown"],
        }
    )
    filled, audit = fill_roster_designations(
        salaries,
        players,
        profiles,
        overrides=[
            RosterOverride(
                asa_team_id="EKXMeX3Q64",
                player_name="Theodore Ku-Dipietro",
                asa_player_id="ted",
            )
        ],
    )
    assert filled["roster_designation"].to_list() == ["homegrown"]
    assert audit.is_empty()
