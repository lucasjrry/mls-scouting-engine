"""Offline tests for Transfermarkt profile and transfer-history HTML."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from ingest.tm.normalize import contract_months_remaining, normalize_players, normalize_transfers
from ingest.tm.parse_profile import (
    parse_player_profile_html,
    parse_player_transfer_history_html,
    player_ids_from_html,
    profile_valuation_row,
)
from ingest.tm.schemas import TmPlayer, TmTransfer
from resolve.inputs import drop_july1_transfer_proxies
from spells.build import build_club_spells

FIXTURES = Path(__file__).parent / "fixtures" / "tm_html"
MLS_IDS = {"626", "9636"}
AS_OF = date(2026, 12, 18)
PULLED_AT = datetime(2026, 12, 18, 15, 0, tzinfo=UTC)


def test_profile_history_keeps_the_loan_and_the_upcoming_return():
    html = (FIXTURES / "player_889425_transfers.html").read_text(encoding="utf-8")
    rows = parse_player_transfer_history_html(html, player_id="889425", mls_club_ids=MLS_IDS)
    by_date = {row["transfer_date"]: row for row in rows}

    loan = by_date[date(2026, 7, 15)]
    assert loan["from_club_id"] == "9636"
    assert loan["to_club_id"] == "626"
    assert loan["to_domestic_competition_id"] == "MLS1"
    assert loan["transfer_fee"] is None
    TmTransfer.model_validate(loan)

    upcoming = by_date[date(2026, 12, 31)]
    assert upcoming["from_club_id"] == "626"
    assert upcoming["to_club_id"] == "9636"
    assert upcoming["transfer_fee"] is None

    assert date(2025, 9, 8) not in by_date
    academy = by_date[date(2023, 5, 16)]
    assert academy["from_club_id"] == "46720"
    assert academy["to_club_id"] == "9636"


def test_profile_page_reads_club_value_and_contract():
    html = (FIXTURES / "player_889425_profile.html").read_text(encoding="utf-8")
    row = parse_player_profile_html(html, player_id="889425")
    assert row is not None
    TmPlayer.model_validate(row)
    assert row["name"] == "Cody Baker"
    assert row["current_club_id"] == "626"
    assert row["current_club_name"] == "New England Revolution"
    assert row["current_club_domestic_competition_id"] == "MLS1"
    assert row["market_value_in_eur"] == 200_000
    assert row["contract_expiration_date"] == date(2026, 12, 31)
    assert row["date_of_birth"] == date(2004, 1, 4)

    players = normalize_players(
        pl.DataFrame([row]),
        pulled_at=PULLED_AT,
        as_of=AS_OF,
        contract_source="profile_current",
    )
    assert players["contract_months_remaining"].to_list() == [0]
    assert contract_months_remaining(AS_OF, date(2027, 6, 30)) == 6

    valuation = profile_valuation_row(row, as_of=AS_OF)
    assert valuation is not None
    assert valuation["current_club_id"] == "626"
    assert valuation["date"] == AS_OF
    assert valuation["market_value_in_eur"] == 200_000


def test_loan_club_contract_label_is_not_the_current_expiry():
    html = """
    <html><body>
      <h1>Cody Baker</h1>
      <div class="info-table">
        <span class="info-table__content info-table__content--regular">Contract there expires:</span>
        <span class="info-table__content info-table__content--bold">30/06/2027</span>
      </div>
    </body></html>
    """
    row = parse_player_profile_html(html, player_id="889425")
    assert row is not None
    assert row["contract_expiration_date"] is None


def test_latest_player_ids_skip_the_header_and_keep_a_dropped_table_row():
    html = """
    <html><body>
      <header class="data-header">
        <a href="/josh-sargent/profil/spieler/393325">Josh Sargent</a>
      </header>
      <div class="responsive-table">
        <table class="items">
          <thead>
            <tr><th>Left</th><th>Joined</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><a href="/chris-mueller/profil/spieler/562387">Chris Mueller</a></td>
              <td><a href="/chicago-fire-fc/startseite/verein/432">Chicago</a></td>
            </tr>
            <tr>
              <td><a href="/cody-baker/profil/spieler/889425">Cody Baker</a></td>
            </tr>
          </tbody>
        </table>
      </div>
    </body></html>
    """
    assert player_ids_from_html(html) == ["562387", "889425"]


def test_profile_date_replaces_the_july1_stand_in():
    html = (FIXTURES / "player_889425_transfers.html").read_text(encoding="utf-8")
    parsed = parse_player_transfer_history_html(html, player_id="889425", mls_club_ids=MLS_IDS)
    profile = normalize_transfers(
        pl.DataFrame(parsed),
        pulled_at=PULLED_AT,
        contract_source="profile_current",
    )
    stand_in = pl.DataFrame(
        [
            {
                "tm_player_id": "889425",
                "transfer_date": date(2026, 7, 1),
                "from_tm_club_id": "9636",
                "to_tm_club_id": "626",
                "contract_source": "scrape_current",
                "fee_eur": None,
                "fee_kind": "undisclosed",
                "competition_id": "mls",
            },
            {
                "tm_player_id": "889425",
                "transfer_date": date(2026, 7, 1),
                "from_tm_club_id": "626",
                "to_tm_club_id": "9636",
                "contract_source": "scrape_current",
                "fee_eur": None,
                "fee_kind": "undisclosed",
                "competition_id": "mls",
            },
        ]
    ).with_columns(pl.col("transfer_date").cast(pl.Date))
    kept, dropped = drop_july1_transfer_proxies(
        pl.concat([stand_in, profile], how="diagonal_relaxed")
    )
    dropped_keys = {
        (row["from_tm_club_id"], row["to_tm_club_id"], row["transfer_date"])
        for row in dropped.iter_rows(named=True)
    }
    assert ("9636", "626", date(2026, 7, 1)) in dropped_keys
    assert ("626", "9636", date(2026, 7, 1)) in dropped_keys
    kept_dates = {
        (row["from_tm_club_id"], row["to_tm_club_id"], row["transfer_date"])
        for row in kept.iter_rows(named=True)
    }
    assert ("9636", "626", date(2026, 7, 15)) in kept_dates
    assert ("626", "9636", date(2026, 12, 31)) in kept_dates


def test_upcoming_return_does_not_close_the_open_spell():
    html = (FIXTURES / "player_889425_transfers.html").read_text(encoding="utf-8")
    parsed = parse_player_transfer_history_html(html, player_id="889425", mls_club_ids=MLS_IDS)
    transfers = normalize_transfers(
        pl.DataFrame(parsed),
        pulled_at=PULLED_AT,
        contract_source="profile_current",
    )
    spells = build_club_spells(transfers, as_of=AS_OF)
    open_spell = spells.filter(pl.col("end_date").is_null())
    assert open_spell.height == 1
    row = open_spell.row(0, named=True)
    assert row["tm_club_id"] == "626"
    assert row["start_date"] == date(2026, 7, 15)
    assert date(2026, 12, 31) in transfers["transfer_date"].to_list()
