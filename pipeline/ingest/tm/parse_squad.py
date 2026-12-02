"""BeautifulSoup parsers for Transfermarkt detailed club squad pages (plus/1)."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any

from bs4 import BeautifulSoup, Tag

from ingest.tm.constants import MLS_TM_COMPETITION_ID, TM_BASE_URL
from ingest.tm.parse_fees import parse_euro_amount
from ingest.tm.parse_transfers import DATE_RE, PLAYER_HREF_RE

logger = logging.getLogger(__name__)

EMPTY_SQUAD_RE = re.compile(
    r'class=["\']empty["\'][^>]*>\s*No information\s*<',
    re.IGNORECASE,
)


def html_is_empty_squad(html: str) -> bool:
    """True when a kader page rendered the Yii empty grid instead of a squad table.

    MLS UI season labels are ``saison_id + 1``, so ``saison_id=2026`` is often
    the unpublished "2027" roster and returns ``No information``.
    """
    if not html or not html.strip():
        return False
    lowered = html.lower()
    # Populated squads win even if an unrelated empty marker exists elsewhere.
    if "profil/spieler" in lowered and (
        "table.items" in lowered or 'class="items"' in lowered
    ):
        return False
    return EMPTY_SQUAD_RE.search(html) is not None

POSITION_MAP: dict[str, tuple[str, str | None]] = {
    "goalkeeper": ("Goalkeeper", "Goalkeeper"),
    "gk": ("Goalkeeper", "Goalkeeper"),
    "centre-back": ("Defender", "Centre-Back"),
    "center-back": ("Defender", "Centre-Back"),
    "left-back": ("Defender", "Left-Back"),
    "right-back": ("Defender", "Right-Back"),
    "defender": ("Defender", None),
    "defensive midfield": ("Midfield", "Defensive Midfield"),
    "central midfield": ("Midfield", "Central Midfield"),
    "attacking midfield": ("Midfield", "Attacking Midfield"),
    "left midfield": ("Midfield", "Left Midfield"),
    "right midfield": ("Midfield", "Right Midfield"),
    "midfield": ("Midfield", None),
    "left winger": ("Attack", "Left Winger"),
    "right winger": ("Attack", "Right Winger"),
    "centre-forward": ("Attack", "Centre-Forward"),
    "center-forward": ("Attack", "Centre-Forward"),
    "second striker": ("Attack", "Second Striker"),
    "attack": ("Attack", None),
}


def parse_squad_html(
    html: str,
    *,
    club_id: str,
    club_name: str,
    as_of: date,
    saison_id: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a plus/1 kader page into TmPlayer and TmValuation dicts."""
    if html_is_empty_squad(html):
        season_hint = ""
        if saison_id is not None:
            season_hint = (
                f" saison_id={saison_id} is MLS UI ~{saison_id + 1}; "
                f"try --season {saison_id - 1} for UI {saison_id}."
            )
        raise RuntimeError(
            f"Empty Transfermarkt squad grid for club {club_id} "
            f"(Yii 'No information').{season_hint}"
        )

    soup = BeautifulSoup(html, "lxml")
    table = soup.select_one("table.items")
    if table is None:
        logger.warning("No squad table found for club %s", club_id)
        return [], []

    header = [
        " ".join(th.stripped_strings).lower() for th in table.select("thead th")
    ]
    players: list[dict[str, Any]] = []
    valuations: list[dict[str, Any]] = []
    seen: set[str] = set()

    for tr in table.select("tbody > tr"):
        row = _parse_player_row(
            tr,
            header=header,
            club_id=club_id,
            club_name=club_name,
        )
        if row is None:
            continue
        player_id = row["player_id"]
        if player_id in seen:
            continue
        seen.add(player_id)
        players.append(row)
        valuations.append(
            {
                "player_id": player_id,
                "date": as_of,
                "market_value_in_eur": row["market_value_in_eur"],
                "current_club_id": club_id,
                "current_club_name": club_name,
                "player_club_domestic_competition_id": MLS_TM_COMPETITION_ID,
            }
        )

    logger.info(
        "Parsed %s players from squad HTML for club %s",
        len(players),
        club_id,
    )
    return players, valuations


def _parse_player_row(
    tr: Tag,
    *,
    header: list[str],
    club_id: str,
    club_name: str,
) -> dict[str, Any] | None:
    # Nested inline tables are common; prefer the profile link.
    player_anchor = tr.select_one("a[href*='/profil/spieler/']")
    if player_anchor is None:
        return None
    href = str(player_anchor.get("href", ""))
    match = PLAYER_HREF_RE.search(href)
    if match is None:
        return None
    player_id = match.group(1)
    name = player_anchor.get_text(" ", strip=True)
    if not name:
        return None

    cells = tr.find_all("td", recursive=False)
    if len(cells) < 3:
        cells = tr.find_all("td")

    dob = _extract_dob(tr, cells, header)
    position_text = _cell_by_header(cells, header, ("pos", "position")) or _position_fallback(
        tr
    )
    position, sub_position = _split_position(position_text)

    market_text = _cell_by_header(
        cells,
        header,
        ("market value", "marktwert", "mv"),
    )
    if market_text is None:
        market_text = _market_value_fallback(tr)

    contract_text = _cell_by_header(
        cells,
        header,
        ("contract", "vertrag", "expires", "expiry"),
    )
    contract_expiration = _parse_contract_date(contract_text) if contract_text else None

    url = href if href.startswith("http") else f"{TM_BASE_URL}{href}"

    return {
        "player_id": player_id,
        "name": name,
        "date_of_birth": dob,
        "country_of_citizenship": None,
        "position": position,
        "sub_position": sub_position,
        "current_club_id": club_id,
        "current_club_name": club_name,
        "current_club_domestic_competition_id": MLS_TM_COMPETITION_ID,
        "contract_expiration_date": contract_expiration,
        "market_value_in_eur": parse_euro_amount(market_text),
        "url": url,
    }


def _extract_dob(tr: Tag, cells: list[Tag], header: list[str]) -> date | None:
    text = _cell_by_header(cells, header, ("date of birth", "age", "geburtstag", "dob"))
    if text is None:
        # Inline age cell often looks like "Jan 15, 2000 (26)" or "15.01.2000 (26)".
        for td in tr.select("td"):
            candidate = td.get_text(" ", strip=True)
            if DATE_RE.search(candidate) or re.search(
                r"[A-Za-z]{3}\s+\d{1,2},\s+\d{4}",
                candidate,
            ):
                text = candidate
                break
    if text is None:
        return None
    return _parse_flexible_date(text)


def _parse_flexible_date(text: str) -> date | None:
    match = DATE_RE.search(text)
    if match:
        day, month, year = match.groups()
        year_i = int(year)
        if year_i < 100:
            year_i += 2000
        try:
            return date(year_i, int(month), int(day))
        except ValueError:
            try:
                return date(year_i, int(day), int(month))
            except ValueError:
                pass
    # English "Jan 15, 2000"
    match = re.search(r"([A-Za-z]{3})\s+(\d{1,2}),\s+(\d{4})", text)
    if match:
        try:
            return date(
                int(match.group(3)),
                _month_num(match.group(1)),
                int(match.group(2)),
            )
        except ValueError:
            return None
    return None


def _parse_contract_date(text: str) -> date | None:
    cleaned = text.strip()
    if not cleaned or cleaned in {"-", "–", "—", "?", ""}:
        return None
    # Contracts often show "Jun 30, 2027" or "30.06.2027".
    parsed = _parse_flexible_date(cleaned)
    if parsed is not None:
        return parsed
    # Month-year only → last day of month is unknown; use day 1.
    match = re.search(r"([A-Za-z]{3})\s+(\d{4})", cleaned)
    if match:
        try:
            return date(int(match.group(2)), _month_num(match.group(1)), 1)
        except ValueError:
            return None
    match = re.search(r"(\d{1,2})[./](\d{4})", cleaned)
    if match:
        try:
            return date(int(match.group(2)), int(match.group(1)), 1)
        except ValueError:
            return None
    return None


def _month_num(token: str) -> int:
    months = {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }
    key = token.lower()[:3]
    if key not in months:
        raise ValueError(f"Unknown month token: {token}")
    return months[key]


def _split_position(raw: str | None) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    text = " ".join(raw.split()).strip()
    if not text:
        return None, None
    key = text.lower()
    if key in POSITION_MAP:
        return POSITION_MAP[key]
    for needle, mapped in POSITION_MAP.items():
        if needle in key:
            return mapped
    # Keep Transfermarkt's label as position when unmapped.
    return text, None


def _cell_by_header(
    cells: list[Tag],
    header: list[str],
    needles: tuple[str, ...],
) -> str | None:
    for idx, label in enumerate(header):
        if any(needle in label for needle in needles) and idx < len(cells):
            return cells[idx].get_text(" ", strip=True)
    return None


def _position_fallback(tr: Tag) -> str | None:
    cell = tr.select_one("td.posrela table tr:nth-of-type(2) td, table.inline-table tr:nth-of-type(2) td")
    if cell is not None:
        text = cell.get_text(" ", strip=True)
        if text:
            return text
    return None


def _market_value_fallback(tr: Tag) -> str | None:
    cell = tr.select_one("td.rechts.hauptlink, td.hauptlink.rechts")
    if cell is not None:
        return cell.get_text(" ", strip=True)
    for td in reversed(tr.find_all("td")):
        text = td.get_text(" ", strip=True)
        if "€" in text or "EUR" in text.upper():
            return text
    return None
