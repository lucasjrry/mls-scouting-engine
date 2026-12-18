"""BeautifulSoup parsers for a Transfermarkt player profile and transfer history."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any

from bs4 import BeautifulSoup, Tag

from ingest.tm.constants import MLS_TM_COMPETITION_ID, TM_BASE_URL
from ingest.tm.parse_fees import parse_euro_amount
from ingest.tm.parse_squad import _parse_contract_date, _split_position
from ingest.tm.parse_transfers import (
    CLUB_HREF_RE,
    PLAYER_HREF_RE,
    _is_latest_transfer_table,
    _latest_fee_amount,
    _ordered_clubs,
    _parse_date_text,
    _season_label,
)

logger = logging.getLogger(__name__)

COMPETITION_HREF_RE = re.compile(r"/wettbewerb/([A-Z0-9]+)")
_SHIRT_RE = re.compile(r"^#\d+\s*")


def html_has_transfer_history_rows(html: str) -> bool:
    """True when the transfer-history component has rendered club links."""
    soup = BeautifulSoup(html, "lxml")
    host = soup.select_one("tm-player-transfer-history")
    scope = str(host) if host is not None else html
    return "/verein/" in scope and "transfer_id/" in scope


def parse_player_transfer_history_html(
    html: str,
    *,
    player_id: str,
    mls_club_ids: set[str],
) -> list[dict[str, Any]]:
    """Parse one player's transfer history, including the upcoming block.

    A row with no date is dropped. An upcoming move keeps its real future date.
    Club ids come from the page links. A destination in the MLS registry is
    marked ``MLS1``.
    """
    soup = BeautifulSoup(html, "lxml")
    player_name = _player_name(soup) or player_id
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for block in _history_rows(soup):
        parsed = _parse_history_row(
            block,
            player_id=player_id,
            player_name=player_name,
            mls_club_ids=mls_club_ids,
        )
        if parsed is None:
            continue
        key = (
            parsed["transfer_date"].isoformat(),
            parsed["from_club_id"],
            parsed["to_club_id"],
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append(parsed)
    logger.info("Parsed %s transfer rows from profile history for %s", len(rows), player_id)
    return rows


def parse_player_profile_html(html: str, *, player_id: str) -> dict[str, Any] | None:
    """Parse current club, market value, and contract expiry from a profile page."""
    soup = BeautifulSoup(html, "lxml")
    name = _player_name(soup)
    if not name:
        logger.warning("Profile HTML for %s has no player name", player_id)
        return None

    club_id, club_name = _current_club(soup)
    competition = _competition_id(soup)
    contract = _contract_expiration(soup)
    market_value = _market_value(soup)
    dob = _labeled_date(soup, ("date of birth", "geburtstag"))
    citizenship = _header_or_info(soup, ("citizenship", "nationality"))
    position_text = _header_or_info(soup, ("position",))
    position, sub_position = _split_position(position_text)
    href = f"/-/profil/spieler/{player_id}"
    return {
        "player_id": player_id,
        "name": name,
        "date_of_birth": dob,
        "country_of_citizenship": citizenship,
        "position": position,
        "sub_position": sub_position,
        "current_club_id": club_id,
        "current_club_name": club_name,
        "current_club_domestic_competition_id": competition,
        "contract_expiration_date": contract,
        "market_value_in_eur": market_value,
        "url": f"{TM_BASE_URL}{href}",
    }


def profile_valuation_row(player: dict[str, Any], *, as_of: date) -> dict[str, Any] | None:
    """One point-in-time valuation for the profile club on the scrape date."""
    club_id = player.get("current_club_id")
    if not club_id:
        return None
    return {
        "player_id": player["player_id"],
        "date": as_of,
        "market_value_in_eur": player.get("market_value_in_eur"),
        "current_club_id": club_id,
        "current_club_name": player.get("current_club_name"),
        "player_club_domestic_competition_id": player.get(
            "current_club_domestic_competition_id"
        ),
    }


def player_ids_from_html(html: str) -> list[str]:
    """Player ids on the latest-transfers table, first appearance order.

    Header links, including the competition's most valuable player, stay out.
    A table row the transfer parser later drops is still included.
    """
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    ordered: list[str] = []
    for table in _latest_transfer_tables(soup):
        for anchor in table.select("a[href*='/profil/spieler/']"):
            match = PLAYER_HREF_RE.search(str(anchor.get("href", "")))
            if match is None:
                continue
            player_id = match.group(1)
            if player_id in seen:
                continue
            seen.add(player_id)
            ordered.append(player_id)
    return ordered


def _latest_transfer_tables(soup: BeautifulSoup) -> list[Tag]:
    tables: list[Tag] = []
    grids = soup.select("div.grid-view")
    if grids:
        for grid in grids:
            table = grid.select_one("table.items")
            if table is not None and _is_latest_transfer_table(table):
                tables.append(table)
        if tables:
            return tables
    for table in soup.select("div.responsive-table table, table.items"):
        if _is_latest_transfer_table(table):
            tables.append(table)
    return tables


def _history_rows(soup: BeautifulSoup) -> list[Tag]:
    host = soup.select_one("tm-player-transfer-history")
    root: Tag | BeautifulSoup = host if host is not None else soup
    rows: list[Tag] = []
    for section in root.select("section"):
        if section.select_one("a[href*='/verein/']") is None:
            continue
        rows.append(section)
    if rows:
        return rows
    for tr in root.select("table tr"):
        if tr.select_one("a[href*='/verein/']") is None:
            continue
        rows.append(tr)
    return rows


def _parse_history_row(
    block: Tag,
    *,
    player_id: str,
    player_name: str,
    mls_club_ids: set[str],
) -> dict[str, Any] | None:
    clubs = _ordered_clubs(block)
    if len(clubs) < 2:
        logger.debug("Skipping profile transfer for %s: fewer than two clubs", player_id)
        return None
    from_club_id, from_name = clubs[0]
    to_club_id, to_name = clubs[1]
    transfer_date = _parse_date_text(" ".join(block.stripped_strings))
    if transfer_date is None:
        logger.debug("Skipping profile transfer for %s: no date", player_id)
        return None
    from_comp = MLS_TM_COMPETITION_ID if from_club_id in mls_club_ids else None
    to_comp = MLS_TM_COMPETITION_ID if to_club_id in mls_club_ids else None
    fee_text = _fee_text(block)
    market_text = _market_text(block)
    return {
        "player_id": player_id,
        "player_name": player_name,
        "transfer_date": transfer_date,
        "transfer_season": _season_label(transfer_date),
        "from_club_id": from_club_id,
        "to_club_id": to_club_id,
        "from_club_name": from_name or "Unknown",
        "to_club_name": to_name or "Unknown",
        "from_domestic_competition_id": from_comp,
        "to_domestic_competition_id": to_comp,
        "transfer_fee": _latest_fee_amount(fee_text),
        "market_value_in_eur": parse_euro_amount(market_text),
        "contract_expiration_date": None,
    }


def _fee_text(block: Tag) -> str | None:
    cells = [child for child in block.find_all("div", recursive=False)]
    if len(cells) >= 6:
        return cells[5].get_text(" ", strip=True)
    text = " ".join(block.stripped_strings)
    lowered = text.lower()
    if "end of loan" in lowered:
        return "End of loan"
    if "loan transfer" in lowered or re.search(r"\bloan\b", lowered):
        return "loan transfer"
    return text


def _market_text(block: Tag) -> str | None:
    cells = [child for child in block.find_all("div", recursive=False)]
    if len(cells) >= 5:
        return cells[4].get_text(" ", strip=True)
    for text in block.stripped_strings:
        if "€" in text:
            return text
    return None


def _player_name(soup: BeautifulSoup) -> str | None:
    heading = soup.select_one("h1.data-header__headline-wrapper, h1")
    if heading is None:
        return None
    text = " ".join(heading.stripped_strings)
    text = _SHIRT_RE.sub("", text).strip()
    return text or None


def _current_club(soup: BeautifulSoup) -> tuple[str | None, str | None]:
    for selector in (
        "span.data-header__club a[href*='/verein/']",
        "a.data-header__box__club-link[href*='/verein/']",
    ):
        anchor = soup.select_one(selector)
        club_id, name = _club_from_anchor(anchor)
        if club_id is not None:
            titled = _info_club(soup)
            return club_id, titled[1] or name
    return _info_club(soup)


def _info_club(soup: BeautifulSoup) -> tuple[str | None, str | None]:
    label = _info_label(soup, "current club")
    if label is None:
        return None, None
    sibling = label.find_next("span", class_="info-table__content--bold")
    if sibling is None:
        return None, None
    anchor = sibling.select_one("a[href*='/verein/']")
    return _club_from_anchor(anchor)


def _club_from_anchor(anchor: Tag | None) -> tuple[str | None, str | None]:
    if anchor is None:
        return None, None
    href = str(anchor.get("href", ""))
    match = CLUB_HREF_RE.search(href)
    club_id = match.group(1) if match else None
    name = anchor.get("title") or anchor.get_text(" ", strip=True) or None
    return club_id, name


def _competition_id(soup: BeautifulSoup) -> str | None:
    link = soup.select_one("a.data-header__league-link[href*='/wettbewerb/']")
    if link is None:
        return None
    match = COMPETITION_HREF_RE.search(str(link.get("href", "")))
    if match is None:
        return None
    return match.group(1)


def _contract_expiration(soup: BeautifulSoup):
    header = soup.select_one("header.data-header")
    scope = header if header is not None else soup
    for label in scope.select("span.data-header__label"):
        text = " ".join(label.stripped_strings).lower()
        if not _is_current_contract_label(text):
            continue
        content = label.select_one("span.data-header__content")
        raw = content.get_text(" ", strip=True) if content is not None else text
        parsed = _parse_contract_date(raw)
        if parsed is not None:
            return parsed
    info = _info_value(soup, "contract expires")
    if info:
        return _parse_contract_date(info)
    return None


def _market_value(soup: BeautifulSoup) -> int | None:
    wrapper = soup.select_one("a.data-header__market-value-wrapper")
    if wrapper is None:
        return None
    text = wrapper.get_text(" ", strip=True)
    text = re.sub(r"Last update:.*$", "", text, flags=re.IGNORECASE).strip()
    return parse_euro_amount(text)


def _labeled_date(soup: BeautifulSoup, needles: tuple[str, ...]):
    raw = _header_or_info(soup, needles)
    if not raw:
        return None
    return _parse_date_text(raw) or _parse_contract_date(raw)


def _header_or_info(soup: BeautifulSoup, needles: tuple[str, ...]) -> str | None:
    header = soup.select_one("header.data-header")
    if header is not None:
        for item in header.select("li.data-header__label"):
            label = " ".join(item.stripped_strings).lower()
            if not any(needle in label for needle in needles):
                continue
            content = item.select_one("span.data-header__content")
            if content is not None:
                text = " ".join(content.stripped_strings)
                if text:
                    return text
    for needle in needles:
        value = _info_value(soup, needle)
        if value:
            return value
    return None


def _is_current_contract_label(text: str) -> bool:
    """True for the player's own expiry. A loan club's 'Contract there expires' is a different label."""
    cleaned = " ".join(text.lower().split())
    return cleaned.startswith(("contract expires", "contract expiry"))


def _info_label(soup: BeautifulSoup, needle: str) -> Tag | None:
    wanted = needle.lower().strip().rstrip(":")
    for span in soup.select("span.info-table__content--regular"):
        label = " ".join(span.stripped_strings).lower().strip().rstrip(":")
        if label == wanted:
            return span
    return None


def _info_value(soup: BeautifulSoup, needle: str) -> str | None:
    label = _info_label(soup, needle)
    if label is None:
        return None
    sibling = label.find_next("span", class_="info-table__content--bold")
    if sibling is None:
        return None
    text = " ".join(sibling.stripped_strings)
    return text or None
