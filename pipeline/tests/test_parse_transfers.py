"""Offline tests for MLS competition transfer HTML parsing."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from ingest.tm.normalize import normalize_fee, normalize_transfers
from ingest.tm.parse_transfers import (
    parse_mls_latest_transfers_html,
    parse_mls_transfers_html,
)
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


def test_loan_end_note_is_not_the_transfer_date():
    html = """
    <div class="box">
      <h2><a title="Inter Miami CF" href="/inter-miami-cf/transfers/verein/69261">Inter Miami CF</a></h2>
      <div class="responsive-table"><table>
        <thead><tr><th>In</th><th>Age</th><th>Left</th><th>Fee</th></tr></thead>
        <tbody><tr>
          <td><a title="Ann" href="/ann/profil/spieler/9008">Ann</a></td>
          <td class="zentriert">20</td>
          <td><a title="Atlanta United FC" href="/atlanta/transfers/verein/51663">Atlanta</a></td>
          <td><a href="/jumplist/transfers/spieler/9008/transfer_id/1">End of loan<br>
            <i class="normaler-text">31/05/2027</i></a></td>
        </tr></tbody>
      </table></div>
    </div>
    """
    rows = parse_mls_transfers_html(html, saison_id=2026, mls_club_ids=MLS_IDS)
    assert len(rows) == 1
    assert rows[0]["transfer_date"] == date(2026, 7, 1)
    assert rows[0]["transfer_fee"] is None


def test_italic_loan_fee_is_kept():
    html = """
    <div class="box">
      <h2><a title="Inter Miami CF" href="/inter-miami-cf/transfers/verein/69261">Inter Miami CF</a></h2>
      <div class="responsive-table"><table>
        <thead><tr><th>In</th><th>Age</th><th>Left</th><th>Fee</th></tr></thead>
        <tbody><tr>
          <td><a title="Bea" href="/bea/profil/spieler/9009">Bea</a></td>
          <td class="zentriert">22</td>
          <td><a title="Atlanta United FC" href="/atlanta/transfers/verein/51663">Atlanta</a></td>
          <td><a href="/jumplist/transfers/spieler/9009/transfer_id/2">Loan fee:<br>
            <i class="normaler-text">€85.0K</i></a></td>
        </tr></tbody>
      </table></div>
    </div>
    """
    rows = parse_mls_transfers_html(html, saison_id=2026, mls_club_ids=MLS_IDS)
    assert rows[0]["transfer_date"] == date(2026, 7, 1)
    assert rows[0]["transfer_fee"] == 85_000


def test_parse_mls_latest_transfers_fixture():
    html = (FIXTURES / "mls_latest_transfers.html").read_text(encoding="utf-8")
    rows = parse_mls_latest_transfers_html(html, mls_club_ids=MLS_IDS)
    assert len(rows) == 3

    by_player = {row["player_id"]: row for row in rows}
    inbound = by_player["9001"]
    assert inbound["transfer_date"] == date(2026, 12, 15)
    assert inbound["from_club_id"] == "51663"
    assert inbound["to_club_id"] == "69261"
    assert inbound["to_domestic_competition_id"] == "MLS1"
    assert inbound["transfer_fee"] == 2_000_000
    assert inbound["transfer_season"] == "26/27"
    TmTransfer.model_validate(inbound)

    outbound = by_player["9004"]
    assert outbound["transfer_date"] == date(2026, 12, 16)
    assert outbound["from_club_id"] == "69261"
    assert outbound["to_club_id"] == "873"
    assert outbound["to_domestic_competition_id"] is None
    normalized = normalize_transfers(
        pl.DataFrame([outbound]),
        pulled_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    assert normalized["to_competition_id"].to_list() == [None]
    assert normalized["competition_id"].to_list() == ["mls"]

    loan = by_player["9005"]
    assert loan["transfer_fee"] is None
    assert "9006" not in by_player
    assert "9007" not in by_player


def test_latest_hidden_key_dates_follow_row_order():
    html = """
    <div class="grid-view">
      <table class="items"><tbody>
        <tr>
          <td><a title="Ann" href="/ann/profil/spieler/1">Ann</a></td>
          <td><a title="Atlanta United FC" href="/atlanta/verein/51663">Atlanta</a></td>
          <td><a title="Inter Miami CF" href="/miami/verein/69261">Miami</a></td>
          <td>loan</td>
        </tr>
        <tr>
          <td><a title="Bea" href="/bea/profil/spieler/2">Bea</a></td>
          <td><a title="Inter Miami CF" href="/miami/verein/69261">Miami</a></td>
          <td><a title="Crystal Palace" href="/palace/verein/873">Palace</a></td>
          <td>-</td>
        </tr>
      </tbody></table>
      <div class="keys" style="display:none">
        <span>2026-12-15</span><span>2026-12-14</span>
      </div>
    </div>
    """
    rows = parse_mls_latest_transfers_html(html, mls_club_ids=MLS_IDS)
    by_player = {row["player_id"]: row for row in rows}
    assert by_player["1"]["transfer_date"] == date(2026, 12, 15)
    assert by_player["1"]["transfer_fee"] is None
    assert by_player["2"]["transfer_date"] == date(2026, 12, 14)
    assert by_player["2"]["to_club_id"] == "873"


def test_market_value_table_is_not_a_transfer():
    html = """
    <div class="grid-view">
      <table class="items">
        <thead><tr><th>Player</th><th>Club</th><th>Market value</th></tr></thead>
        <tbody><tr>
          <td><a title="Ann" href="/ann/profil/spieler/1">Ann</a></td>
          <td>
            <a title="Atlanta United FC" href="/atlanta/verein/51663">Atlanta</a>
            <a title="Inter Miami CF" href="/miami/verein/69261">Miami</a>
          </td>
          <td>€500k</td>
        </tr></tbody>
      </table>
      <div class="keys"><span>2026-12-15</span></div>
    </div>
    """
    assert parse_mls_latest_transfers_html(html, mls_club_ids=MLS_IDS) == []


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
