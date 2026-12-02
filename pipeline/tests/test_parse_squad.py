"""Offline tests for plus/1 squad HTML parsing."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ingest.tm.parse_squad import html_is_empty_squad, parse_squad_html
from ingest.tm.schemas import TmPlayer, TmValuation

FIXTURES = Path(__file__).parent / "fixtures" / "tm_html"
AS_OF = date(2026, 12, 1)


def test_parse_inter_miami_squad_fixture():
    html = (FIXTURES / "inter_miami_squad.html").read_text(encoding="utf-8")
    players, valuations = parse_squad_html(
        html,
        club_id="69261",
        club_name="Inter Miami CF",
        as_of=AS_OF,
    )
    assert len(players) == 3
    assert len(valuations) == 3

    by_id = {row["player_id"]: row for row in players}
    messi = by_id["28003"]
    assert messi["name"] == "Lionel Messi"
    assert messi["date_of_birth"] == date(1987, 6, 24)
    assert messi["position"] == "Attack"
    assert messi["sub_position"] == "Right Winger"
    assert messi["market_value_in_eur"] == 25_000_000
    assert messi["contract_expiration_date"] == date(2026, 12, 31)
    assert messi["current_club_domestic_competition_id"] == "MLS1"
    TmPlayer.model_validate(messi)

    prospect = by_id["777001"]
    assert prospect["contract_expiration_date"] is None
    assert prospect["market_value_in_eur"] == 500_000

    valuation = next(row for row in valuations if row["player_id"] == "28003")
    assert valuation["date"] == AS_OF
    assert valuation["market_value_in_eur"] == 25_000_000
    TmValuation.model_validate(valuation)


def test_parse_atlanta_squad_english_dates():
    html = (FIXTURES / "atlanta_squad.html").read_text(encoding="utf-8")
    players, valuations = parse_squad_html(
        html,
        club_id="51663",
        club_name="Atlanta United FC",
        as_of=AS_OF,
    )
    assert len(players) == 1
    assert players[0]["date_of_birth"] == date(2000, 1, 15)
    assert players[0]["contract_expiration_date"] == date(2028, 6, 30)
    assert valuations[0]["date"] == AS_OF


def test_empty_squad_html_detected_and_raises():
    html = (FIXTURES / "empty_squad.html").read_text(encoding="utf-8")
    assert html_is_empty_squad(html)
    assert not html_is_empty_squad(
        (FIXTURES / "atlanta_squad.html").read_text(encoding="utf-8")
    )
    with pytest.raises(RuntimeError, match="Empty Transfermarkt squad grid"):
        parse_squad_html(
            html,
            club_id="51663",
            club_name="Atlanta United FC",
            as_of=AS_OF,
            saison_id=2026,
        )
