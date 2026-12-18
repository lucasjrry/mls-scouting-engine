"""Shared Transfermarkt ids and the July 2026 snapshot cutoff."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

# dcaribou/transfermarkt-datasets is paused at this date.
SNAPSHOT_AS_OF = date(2026, 7, 6)

# Transfermarkt competition codes. Warehouse ids match the ASA pull.
TM_TO_COMPETITION: dict[str, str] = {
    "MLS1": "mls",
    "MNP3": "mlsnp",
}
TM_COMPETITION_IDS: tuple[str, ...] = tuple(TM_TO_COMPETITION)
MLS_APPEARANCE_COMPETITION = "MLS1"
MLS_TM_COMPETITION_ID = "MLS1"

# players.contract_expiration_date is the profile at the snapshot, not history.
CONTRACT_SOURCE = "snapshot_current"
CONTRACT_SOURCE_SCRAPE = "scrape_current"
CONTRACT_SOURCE_PROFILE = "profile_current"

REQUIRED_TABLES: frozenset[str] = frozenset(
    {"players", "clubs", "transfers", "player_valuations", "appearances"}
)

ScrapeMode = Literal["transfers", "valuations", "latest", "profile"]

TM_BASE_URL = "https://www.transfermarkt.com"

# Competition transfer detail page (plus=1 exposes fee + market value columns).
MLS_TRANSFERS_PATH = "/major-league-soccer/transfers/wettbewerb/MLS1/plus/"

# Date-sorted MLS moves. Detailed view is the long list; compact is a short preview.
# One page; the season In/Out tables stay a separate mode.
MLS_LATEST_TRANSFERS_PATH = (
    "/major-league-soccer/letztetransfers/wettbewerb/MLS1/plus/1"
)

CLUBS_YAML_PATH = Path(__file__).resolve().parent / "clubs_mls.yaml"


def mls_latest_transfers_url() -> str:
    """Detailed MLS latest-transfers page. Compact is a shorter preview of the same list."""
    return f"{TM_BASE_URL}{MLS_LATEST_TRANSFERS_PATH}"


def mls_transfers_url(saison_id: int) -> str:
    """MLS competition transfers for a Transfermarkt season year."""
    return (
        f"{TM_BASE_URL}{MLS_TRANSFERS_PATH}"
        f"?saison_id={saison_id}&s_w=&leihe=1&intern=0&intern=1"
    )


def club_squad_url(slug: str, club_id: str, saison_id: int) -> str:
    """Detailed squad page (plus/1) with market value, DOB, and contract expiry."""
    return (
        f"{TM_BASE_URL}/{slug}/kader/verein/{club_id}"
        f"/saison_id/{saison_id}/plus/1"
    )


def is_kader_url(url: str) -> bool:
    """True for club squad (kader) pages used by valuations mode."""
    return "/kader/verein/" in url


def player_profile_url(player_id: str) -> str:
    """Player profile. Transfermarkt 404s a slugless path, so the slug is ``-``."""
    return f"{TM_BASE_URL}/-/profil/spieler/{player_id}"


def player_transfers_url(player_id: str) -> str:
    """Dated transfer history, including the upcoming block."""
    return f"{TM_BASE_URL}/-/transfers/spieler/{player_id}"


def is_player_profile_url(url: str) -> bool:
    return "/profil/spieler/" in url and "/transfers/" not in url


def is_player_transfers_url(url: str) -> bool:
    return "/transfers/spieler/" in url


def mls_squad_saison_id(mls_calendar_year: int) -> int:
    """Map MLS calendar/UI season year to Transfermarkt saison_id.

    MLS kader dropdowns label ``saison_id + 1`` as the calendar year
    (e.g. UI "2026" uses ``saison_id=2025``; ``saison_id=2026`` is UI "2027").
    """
    return mls_calendar_year - 1


def transfer_season_label(saison_id: int) -> str:
    """Map TM saison_id 2026 -> '26/27' style label used on transfer tables."""
    start = saison_id % 100
    end = (saison_id + 1) % 100
    return f"{start:02d}/{end:02d}"
