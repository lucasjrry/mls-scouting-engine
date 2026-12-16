"""TransfermarktSource backed by competition/squad HTML scrapes."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from ingest.tm.client import CachedHtmlClient
from ingest.tm.clubs_registry import clubs_as_tm_rows, load_mls_clubs, mls_club_ids
from ingest.tm.constants import (
    CLUBS_YAML_PATH,
    CONTRACT_SOURCE_SCRAPE,
    ScrapeMode,
    club_squad_url,
    mls_latest_transfers_url,
    mls_squad_saison_id,
    mls_transfers_url,
)
from ingest.tm.normalize import (
    normalize_clubs,
    normalize_players,
    normalize_transfers,
    normalize_valuations,
)
from ingest.tm.parse_squad import parse_squad_html
from ingest.tm.parse_transfers import (
    parse_mls_latest_transfers_html,
    parse_mls_transfers_html,
)

logger = logging.getLogger(__name__)


def default_season(mode: ScrapeMode | None = None) -> int:
    """Default Transfermarkt ``saison_id`` for a scrape mode.

    Transfers use the UTC calendar year (European-style window, e.g. 2026 → 26/27).
    Valuations use UTC year - 1 because MLS kader UI labels are ``saison_id + 1``
    (UI "2026" → ``saison_id=2025``).
    """
    year = datetime.now(UTC).year
    if mode == "valuations":
        return mls_squad_saison_id(year)
    return year


class ScrapedTransfermarktSource:
    """HTTP/Playwright TransfermarktSource for post-July 2026 MLS windows.

    Modes:
    - transfers: competition transfer tables + static club registry
    - latest: the detailed MLS latest-transfers page (the long list, not the compact preview)
    - valuations: ~30 club plus/1 squad pages for players and point-in-time values
    """

    def __init__(
        self,
        client: CachedHtmlClient,
        *,
        mode: ScrapeMode,
        season: int | None = None,
        clubs_path: Path | None = None,
        pulled_at: datetime | None = None,
    ) -> None:
        self.client = client
        self.mode = mode
        self.season = season if season is not None else default_season(mode)
        self.clubs_path = clubs_path or CLUBS_YAML_PATH
        self.pulled_at = pulled_at or datetime.now(UTC)
        self._players: pl.DataFrame | None = None
        self._clubs: pl.DataFrame | None = None
        self._transfers: pl.DataFrame | None = None
        self._valuations: pl.DataFrame | None = None
        self._loaded = False

    def load_players(self) -> pl.DataFrame:
        self._ensure_loaded()
        assert self._players is not None
        return self._players

    def load_clubs(self) -> pl.DataFrame:
        self._ensure_loaded()
        assert self._clubs is not None
        return self._clubs

    def load_transfers(self) -> pl.DataFrame:
        self._ensure_loaded()
        assert self._transfers is not None
        return self._transfers

    def load_valuations(self) -> pl.DataFrame:
        self._ensure_loaded()
        assert self._valuations is not None
        return self._valuations

    def datasets_for_mode(self) -> tuple[str, ...]:
        if self.mode == "transfers":
            return ("transfers", "clubs")
        if self.mode == "latest":
            return ("transfers",)
        return ("players", "valuations", "clubs")

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.mode == "transfers":
            self._load_transfers_mode()
        elif self.mode == "latest":
            self._load_latest_mode()
        else:
            self._load_valuations_mode()
        self._loaded = True

    def _load_transfers_mode(self) -> None:
        url = mls_transfers_url(self.season)
        html = self.client.get(url)
        club_ids = mls_club_ids(self.clubs_path)
        transfer_rows = parse_mls_transfers_html(
            html,
            saison_id=self.season,
            mls_club_ids=club_ids,
        )
        if not transfer_rows and ("profil/spieler" in html.lower() or 'class="items"' in html.lower()):
            raise RuntimeError(
                "Transfermarkt transfers HTML looked real but parsed 0 rows. "
                "The page layout may have changed; refusing to overwrite Parquet."
            )
        self._transfers = normalize_transfers(
            pl.DataFrame(transfer_rows) if transfer_rows else pl.DataFrame(),
            pulled_at=self.pulled_at,
            contract_source=CONTRACT_SOURCE_SCRAPE,
        )
        self._clubs = normalize_clubs(
            pl.DataFrame(clubs_as_tm_rows(self.clubs_path)),
            pulled_at=self.pulled_at,
        )
        self._players = normalize_players(
            pl.DataFrame(),
            pulled_at=self.pulled_at,
            as_of=self.pulled_at.date(),
            contract_source=CONTRACT_SOURCE_SCRAPE,
        )
        self._valuations = normalize_valuations(
            pl.DataFrame(),
            pulled_at=self.pulled_at,
        )
        logger.info(
            "Transfers mode: %s transfers, %s clubs (season=%s)",
            self._transfers.height,
            self._clubs.height,
            self.season,
        )

    def _load_latest_mode(self) -> None:
        url = mls_latest_transfers_url()
        html = self.client.get(url)
        transfer_rows = parse_mls_latest_transfers_html(
            html,
            mls_club_ids=mls_club_ids(self.clubs_path),
        )
        if not transfer_rows and "profil/spieler" in html.lower():
            raise RuntimeError(
                "Transfermarkt latest-transfers HTML looked real but parsed 0 rows. "
                "The page layout may have changed; refusing to overwrite Parquet."
            )
        self._transfers = normalize_transfers(
            pl.DataFrame(transfer_rows) if transfer_rows else pl.DataFrame(),
            pulled_at=self.pulled_at,
            contract_source=CONTRACT_SOURCE_SCRAPE,
        )
        self._clubs = normalize_clubs(pl.DataFrame(), pulled_at=self.pulled_at)
        self._players = normalize_players(
            pl.DataFrame(),
            pulled_at=self.pulled_at,
            as_of=self.pulled_at.date(),
            contract_source=CONTRACT_SOURCE_SCRAPE,
        )
        self._valuations = normalize_valuations(pl.DataFrame(), pulled_at=self.pulled_at)
        logger.info("Latest mode: %s transfers", self._transfers.height)

    def _load_valuations_mode(self) -> None:
        clubs = load_mls_clubs(self.clubs_path)
        player_rows: list[dict[str, Any]] = []
        valuation_rows: list[dict[str, Any]] = []
        as_of = self.pulled_at.date()

        for club in clubs:
            url = club_squad_url(club.slug, club.tm_club_id, self.season)
            html = self.client.get(url)
            players, valuations = parse_squad_html(
                html,
                club_id=club.tm_club_id,
                club_name=club.name,
                as_of=as_of,
                saison_id=self.season,
            )
            player_rows.extend(players)
            valuation_rows.extend(valuations)

        if not player_rows:
            raise RuntimeError(
                f"Valuations scrape parsed 0 players across {len(clubs)} MLS clubs "
                f"(saison_id={self.season}). MLS kader UI labels are saison_id+1 "
                f"(for UI {self.season + 1} use --season {self.season}; "
                f"for UI {self.season} try --season {self.season - 1}). "
                "Refusing to overwrite players/valuations Parquet."
            )

        self._players = normalize_players(
            pl.DataFrame(player_rows),
            pulled_at=self.pulled_at,
            as_of=as_of,
            contract_source=CONTRACT_SOURCE_SCRAPE,
        )
        self._valuations = normalize_valuations(
            pl.DataFrame(valuation_rows),
            pulled_at=self.pulled_at,
        )
        self._clubs = normalize_clubs(
            pl.DataFrame(clubs_as_tm_rows(self.clubs_path)),
            pulled_at=self.pulled_at,
        )
        self._transfers = normalize_transfers(
            pl.DataFrame(),
            pulled_at=self.pulled_at,
            contract_source=CONTRACT_SOURCE_SCRAPE,
        )
        logger.info(
            "Valuations mode: %s players, %s valuations, %s clubs (saison_id=%s, MLS UI~%s)",
            self._players.height,
            self._valuations.height,
            self._clubs.height,
            self.season,
            self.season + 1,
        )
