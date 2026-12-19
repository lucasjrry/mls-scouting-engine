from __future__ import annotations

from datetime import date

import polars as pl

from resolve.entity_matcher import (
    LINK_ASA_ONLY,
    LINK_EXACT,
    LINK_FUZZY,
    LINK_OVERRIDE,
    LINK_TM_ONLY,
    METHOD_EXACT,
    METHOD_FUZZY,
    METHOD_OVERRIDE,
    REASON_AMBIGUOUS,
    REASON_BELOW,
    REASON_DOB,
    REASON_TM_ONLY,
    REVIEW_ACCEPTED,
    REVIEW_QUARANTINED,
    PlayerOverride,
    canonical_asa_player_id,
    default_crosswalk_path,
    default_overrides_path,
    load_club_crosswalk,
    load_overrides,
    name_score,
    normalize_name,
    resolve_players,
)


def test_normalize_name_strips_accents_and_suffixes():
    assert normalize_name("José Van Rankin") == "jose van rankin"
    assert normalize_name("Anthony Markanich Jr.") == "anthony markanich"
    assert normalize_name("Nathan-Dylan Saliba") == "nathan dylan saliba"


def test_subset_score_accepts_middle_names_and_rejects_single_tokens():
    assert name_score("nathan saliba", "nathan dylan saliba") == 100
    assert name_score("pedro", "joao pedro") < 90


def test_one_letter_given_name_is_not_lost_when_token_order_flips():
    assert name_score("augustin anello", "agustin anello") >= 90
    assert name_score("andrew baiera", "drew baiera") >= 90


def test_override_beats_a_closer_fuzzy_name():
    asa = _players(
        [
            _asa(
                "asa-cucho",
                "Cucho Hernández",
                date(1999, 1, 1),
            )
        ]
    )
    tm = _tm_players(
        [
            _tm("tm-real", "Juan Camilo Hernández", date(1999, 4, 22)),
            _tm("tm-fuzzy", "Cucho Hernández", date(1999, 1, 1)),
        ]
    )
    result = resolve_players(
        asa,
        tm,
        overrides=[PlayerOverride("asa-cucho", "tm-real", note="display name")],
    )

    player = _one(result.players, "player_id", canonical_asa_player_id("asa-cucho"))
    assert player["link_status"] == LINK_OVERRIDE
    link = _source(result.source_ids, "transfermarkt", "tm-real")
    assert link["player_id"] == canonical_asa_player_id("asa-cucho")
    assert link["match_method"] == METHOD_OVERRIDE
    assert link["review_status"] == REVIEW_ACCEPTED
    assert _one(result.players, "player_id", "plr_tm_tm-fuzzy")["link_status"] == LINK_TM_ONLY


def test_accent_and_suffix_collapse_to_exact_name_and_dob():
    asa = _players(
        [
            _asa("asa-jose", "José Van Rankin", date(1993, 5, 1)),
            _asa("asa-mark", "Anthony Markanich", date(1999, 12, 26)),
        ]
    )
    tm = _tm_players(
        [
            _tm("tm-jose", "Jose Van Rankin", date(1993, 5, 1)),
            _tm("tm-mark", "Anthony Markanich Jr.", date(1999, 12, 26)),
        ]
    )
    result = resolve_players(asa, tm)

    for asa_id, tm_id in (("asa-jose", "tm-jose"), ("asa-mark", "tm-mark")):
        assert _one(result.players, "player_id", canonical_asa_player_id(asa_id))["link_status"] == (
            LINK_EXACT
        )
        link = _source(result.source_ids, "transfermarkt", tm_id)
        assert link["match_method"] == METHOD_EXACT
        assert link["match_score"] == 100
        assert link["player_id"] == canonical_asa_player_id(asa_id)


def test_birth_date_off_by_one_day_is_exact_and_three_days_is_not():
    asa = _players([_asa("asa-1", "Jacob Murrell", date(2004, 3, 28))])
    plus_one = resolve_players(
        asa,
        _tm_players([_tm("tm-1", "Jacob Murrell", date(2004, 3, 29))]),
    )
    assert _one(plus_one.players, "player_id", canonical_asa_player_id("asa-1"))["link_status"] == (
        LINK_EXACT
    )

    plus_three = resolve_players(
        asa,
        _tm_players([_tm("tm-1", "Jacob Murrell", date(2004, 3, 31))]),
    )
    assert _one(plus_three.players, "player_id", canonical_asa_player_id("asa-1"))[
        "link_status"
    ] == LINK_ASA_ONLY
    audit = _one(plus_three.audit, "asa_player_id", "asa-1")
    assert audit["reason"] == REASON_DOB
    assert audit["best_score"] == 100
    assert audit["dob_delta_days"] == -3


def test_three_day_dob_gap_matches_when_club_season_overlaps():
    result = resolve_players(
        _players([_asa("asa-1", "Cody Baker", date(2004, 1, 7))]),
        _tm_players([_tm("tm-1", "Cody Baker", date(2004, 1, 4), tm_club_id="10")]),
        asa_stints=pl.DataFrame(
            {"asa_player_id": ["asa-1"], "season": [2025], "asa_team_id": ["team-1"]}
        ),
        transfers=pl.DataFrame(
            {
                "tm_player_id": ["tm-1"],
                "transfer_date": [date(2025, 3, 1)],
                "to_tm_club_id": ["10"],
            }
        ),
        club_crosswalk={"team-1": "10"},
        snapshot_date=date(2026, 7, 6),
    )
    player = _one(result.players, "player_id", canonical_asa_player_id("asa-1"))
    assert player["link_status"] == LINK_FUZZY
    link = _source(result.source_ids, "transfermarkt", "tm-1")
    assert link["match_method"] == METHOD_FUZZY
    assert link["match_score"] >= 98
    assert link["review_status"] == REVIEW_ACCEPTED


def test_same_name_and_different_dob_without_shared_club_is_quarantined():
    result = resolve_players(
        _players([_asa("asa-1998", "David Martínez", date(1998, 1, 21))]),
        _tm_players([_tm("tm-2006", "David Martínez", date(2006, 2, 7))]),
    )
    assert _one(result.players, "player_id", canonical_asa_player_id("asa-1998"))[
        "link_status"
    ] == LINK_ASA_ONLY
    assert _one(result.players, "player_id", "plr_tm_tm-2006")["link_status"] == LINK_TM_ONLY
    audit = _one(result.audit, "asa_player_id", "asa-1998")
    assert audit["reason"] == REASON_DOB
    assert _source(result.source_ids, "asa", "asa-1998")["review_status"] == REVIEW_QUARANTINED
    assert _source(result.source_ids, "transfermarkt", "tm-2006")["review_status"] == (
        REVIEW_QUARANTINED
    )


def test_similar_first_name_different_dob_and_club_is_rejected():
    result = resolve_players(
        _players([_asa("asa-kai", "Kai Wagner", date(1997, 2, 15))]),
        _tm_players([_tm("tm-kai", "Kai Trewin", date(2001, 5, 18))]),
    )
    assert _one(result.players, "player_id", canonical_asa_player_id("asa-kai"))["link_status"] == (
        LINK_ASA_ONLY
    )
    audit = _one(result.audit, "asa_player_id", "asa-kai")
    assert audit["reason"] == REASON_BELOW
    assert audit["best_tm_player_id"] == "tm-kai"
    assert audit["tenure_overlap"] is False


def test_duplicate_asa_identities_are_ambiguous():
    result = resolve_players(
        _players(
            [
                _asa("asa-a", "Jake Davis", date(2002, 1, 3)),
                _asa("asa-b", "Jake Davis", date(2002, 1, 3)),
            ]
        ),
        _tm_players([_tm("tm-jake", "Jake Davis", date(2002, 1, 3))]),
    )
    for asa_id in ("asa-a", "asa-b"):
        assert _one(result.players, "player_id", canonical_asa_player_id(asa_id))[
            "link_status"
        ] == LINK_ASA_ONLY
        assert _one(result.audit, "asa_player_id", asa_id)["reason"] == REASON_AMBIGUOUS
    assert _one(result.players, "player_id", "plr_tm_tm-jake")["link_status"] == LINK_TM_ONLY
    assert _source(result.source_ids, "transfermarkt", "tm-jake")["review_status"] == (
        REVIEW_QUARANTINED
    )


def test_light_nickname_with_same_birthday_is_fuzzy():
    result = resolve_players(
        _players([_asa("asa-dani", "Dani Pereira", date(2000, 7, 14))]),
        _tm_players([_tm("tm-dani", "Daniel Pereira", date(2000, 7, 14))]),
    )
    assert _one(result.players, "player_id", canonical_asa_player_id("asa-dani"))["link_status"] == (
        LINK_FUZZY
    )
    link = _source(result.source_ids, "transfermarkt", "tm-dani")
    assert link["match_method"] == METHOD_FUZZY
    assert link["match_score"] >= 90


def test_spelling_variant_with_same_birthday_is_fuzzy():
    result = resolve_players(
        _players([_asa("asa-anello", "Augustin Anello", date(2002, 4, 22))]),
        _tm_players([_tm("tm-anello", "Agustín Anello", date(2002, 4, 22))]),
    )
    assert _one(result.players, "player_id", canonical_asa_player_id("asa-anello"))[
        "link_status"
    ] == LINK_FUZZY
    link = _source(result.source_ids, "transfermarkt", "tm-anello")
    assert link["match_method"] == METHOD_FUZZY
    assert link["match_score"] >= 90


def test_audit_is_sorted_by_minutes_with_tm_only_last():
    result = resolve_players(
        _players(
            [
                _asa("asa-low", "Alice Example", date(1990, 1, 1)),
                _asa("asa-high", "Bob Example", date(1991, 2, 2)),
                _asa("asa-mid", "Cara Example", date(1992, 3, 3)),
            ]
        ),
        _tm_players([_tm("tm-other", "Zinedine Zidane", date(1972, 6, 23))]),
        minutes=pl.DataFrame(
            {
                "asa_player_id": ["asa-low", "asa-high", "asa-mid"],
                "minutes": [5, 50, 10],
            }
        ),
    )
    reasons = result.audit["reason"].to_list()
    minutes = result.audit["minutes"].to_list()
    names = result.audit["player_name"].to_list()
    assert minutes == [50, 10, 5, 0]
    assert names == ["Bob Example", "Cara Example", "Alice Example", "Zinedine Zidane"]
    assert reasons[-1] == REASON_TM_ONLY


def test_checked_in_overrides_pin_nicknames_and_crosswalk_covers_chivas():
    overrides = {
        row.asa_player_id: row.tm_player_id
        for row in load_overrides(default_overrides_path())
    }
    assert overrides["Oa5wAAe4Q1"] == "747548"
    assert overrides["KAqB9KxB5b"] == "374282"
    assert overrides["gpMOe7GOqz"] == "927635"
    assert overrides["zeQZXXm15K"] == "658053"
    assert overrides["NWMWoG7LMl"] == "1012174"
    assert overrides["EGMPRJpyqa"] == "1245800"
    assert "9z5kWzjl5A" not in overrides
    assert "2lqR7aKLQr" not in overrides
    assert len(overrides) == 35
    crosswalk = load_club_crosswalk(default_crosswalk_path())
    assert len(crosswalk) == 31
    assert crosswalk["4wM42l4qjB"] is None
    assert crosswalk["a2lqRX2Mr0"] == "623"


def _asa(asa_player_id: str, player_name: str, birth_date: date) -> dict[str, object]:
    return {
        "asa_player_id": asa_player_id,
        "player_name": player_name,
        "birth_date": birth_date,
        "nationality": "USA",
        "primary_broad_position": "MF",
        "primary_general_position": "CM",
        "height_ft": 6.0,
        "height_in": 0.0,
        "weight_lb": 170.0,
    }


def _tm(
    tm_player_id: str,
    player_name: str,
    birth_date: date,
    *,
    tm_club_id: str | None = None,
) -> dict[str, object]:
    return {
        "tm_player_id": tm_player_id,
        "player_name": player_name,
        "date_of_birth": birth_date,
        "country_of_citizenship": "USA",
        "tm_club_id": tm_club_id,
    }


def _players(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def _tm_players(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def _one(frame: pl.DataFrame, column: str, value: str) -> dict[str, object]:
    matched = frame.filter(pl.col(column) == value)
    assert matched.height == 1
    return matched.row(0, named=True)


def _source(frame: pl.DataFrame, source: str, source_player_id: str) -> dict[str, object]:
    matched = frame.filter(
        (pl.col("source") == source) & (pl.col("source_player_id") == source_player_id)
    )
    assert matched.height == 1
    return matched.row(0, named=True)
