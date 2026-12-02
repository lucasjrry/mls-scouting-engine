"""Offline tests for MLS competition transfer HTML parsing."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from ingest.tm.normalize import normalize_fee
from ingest.tm.parse_transfers import parse_mls_transfers_html
from ingest.tm.schemas import TmTransfer

FIXTURES = Path(__file__).parent / "fixtures" / "tm_html"
MLS_IDS = {"69261", "51663"}


def test_parse_mls_transfers_fixture():
    html = (FIXTURES / "mls_transfers.html").read_text(encoding="utf-8")
    rows = parse_mls_transfers_html(html, saison_id=2026, mls_club_ids=MLS_IDS)
    assert len(rows) == 3

    by_player = {row["player_id"]: row for row in rows}
    paid = by_player["9001"]
    assert paid["player_name"] == "John Doe"
    assert paid["from_club_id"] == "51663"
    assert paid["to_club_id"] == "69261"
    assert paid["transfer_date"] == date(2026, 7, 1)  # undated overview proxy
    assert paid["transfer_fee"] == 2_000_000
    assert paid["market_value_in_eur"] == 1_500_000
    assert paid["to_domestic_competition_id"] == "MLS1"
    assert paid["transfer_season"] == "26/27"
    TmTransfer.model_validate(paid)
    assert normalize_fee(paid["transfer_fee"]) == (2_000_000, "fee")

    free = by_player["9002"]
    assert free["transfer_fee"] == 0
    assert normalize_fee(free["transfer_fee"]) == (None, "free")

    undisclosed = by_player["9003"]
    assert undisclosed["from_club_id"] == "69261"
    assert undisclosed["to_club_id"] == "11"
    assert undisclosed["transfer_fee"] is None
    assert normalize_fee(undisclosed["transfer_fee"]) == (None, "undisclosed")


def test_parse_live_cached_transfers_html_smoke():
    """Use the real cached page when present (local live scrape artifact)."""
    live = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "raw"
        / "tm"
        / "html_cache"
        / "2026-12-02"
        / "021a18b131a48ba4.html"
    )
    if not live.is_file():
        return
    # Full MLS club set not required for smoke; include Chicago Fire.
    rows = parse_mls_transfers_html(
        live.read_text(encoding="utf-8"),
        saison_id=2026,
        mls_club_ids={"432", "51663", "69261"},
    )
    assert len(rows) > 50
    assert any(row["player_id"] == "38253" for row in rows)  # Lewandowski -> Chicago
