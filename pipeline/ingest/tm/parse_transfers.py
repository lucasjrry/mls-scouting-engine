"""BeautifulSoup parsers for MLS competition transfer tables."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any

from bs4 import BeautifulSoup, Tag

from ingest.tm.constants import MLS_TM_COMPETITION_ID, transfer_season_label
from ingest.tm.parse_fees import parse_euro_amount

logger = logging.getLogger(__name__)

PLAYER_HREF_RE = re.compile(r"/profil/spieler/(\d+)")
CLUB_HREF_RE = re.compile(r"/verein/(\d+)")
DATE_RE = re.compile(r"(\d{1,2})[./](\d{1,2})[./](\d{2,4})")


def parse_mls_transfers_html(
    html: str,
    *,
    saison_id: int,
    mls_club_ids: set[str],
) -> list[dict[str, Any]]:
    """Parse competition transfer HTML into TmTransfer-shaped dicts.

    Live Transfermarkt MLS pages use plain tables inside ``div.responsive-table``
    under per-club headlines (In/Out), not legacy ``table.items`` boxes. Exact
    transfer dates are often missing on the overview; undated rows use
    ``date(saison_id, 7, 1)`` as a season proxy.
    """
    soup = BeautifulSoup(html, "lxml")
    season = transfer_season_label(saison_id)
    default_date = date(saison_id, 7, 1)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    for box in soup.select("div.box"):
        club_link = box.select_one(
            "h2 a[href*='/transfers/verein/'], "
            "h2 a[href*='/startseite/verein/'], "
            "a[href*='/transfers/verein/'], "
            "a[href*='/startseite/verein/']"
        )
        box_club_id, box_club_name = _club_from_anchor(club_link)
        if box_club_id is None:
            continue

        tables = box.select("div.responsive-table table")
        if not tables:
            tables = box.select("table.items")
        for table in tables:
            header = _header_labels(table)
            direction = _table_direction(table, header)
            for tr in table.select("tbody > tr"):
                parsed = _parse_transfer_row(
                    tr,
                    header=header,
                    direction=direction,
                    box_club_id=box_club_id,
                    box_club_name=box_club_name,
                    season=season,
                    mls_club_ids=mls_club_ids,
                    default_date=default_date,
                )
                if parsed is None:
                    continue
                key = (
                    parsed["player_id"],
                    parsed["transfer_date"].isoformat(),
                    parsed["from_club_id"],
                    parsed["to_club_id"],
                )
                if key in seen:
                    continue
                seen.add(key)
                rows.append(parsed)

    if not rows:
        # Last-resort scan of any responsive/items table on the page.
        for table in soup.select("div.responsive-table table, table.items"):
            header = _header_labels(table)
            direction = _table_direction(table, header)
            for tr in table.select("tbody > tr"):
                parsed = _parse_transfer_row(
                    tr,
                    header=header,
                    direction=direction,
                    box_club_id=None,
                    box_club_name=None,
                    season=season,
                    mls_club_ids=mls_club_ids,
                    default_date=default_date,
                )
                if parsed is None:
                    continue
                key = (
                    parsed["player_id"],
                    parsed["transfer_date"].isoformat(),
                    parsed["from_club_id"],
                    parsed["to_club_id"],
                )
                if key in seen:
                    continue
                seen.add(key)
                rows.append(parsed)

    logger.info("Parsed %s transfer rows from MLS transfers HTML", len(rows))
    return rows


def _header_labels(table: Tag) -> list[str]:
    headers: list[str] = []
    for th in table.select("thead th"):
        headers.append(" ".join(th.stripped_strings).lower())
    return headers


def _table_direction(table: Tag, header: list[str]) -> str:
    joined = " ".join(header)
    if joined.startswith("in") or " in " in f" {joined} " or joined == "in":
        return "in"
    if joined.startswith("out") or " out " in f" {joined} " or joined == "out":
        return "out"
    first = header[0] if header else ""
    if first in {"in", "arrival", "arrivals", "zugang", "zugänge"}:
        return "in"
    if first in {"out", "departure", "departures", "abgang", "abgänge"}:
        return "out"
    for sibling in table.previous_siblings:
        if not isinstance(sibling, Tag):
            continue
        text = " ".join(sibling.stripped_strings).lower()
        if "arrival" in text or "zugang" in text:
            return "in"
        if "departure" in text or "abgang" in text:
            return "out"
        break
    return "unknown"


def _parse_transfer_row(
    tr: Tag,
    *,
    header: list[str],
    direction: str,
    box_club_id: str | None,
    box_club_name: str | None,
    season: str,
    mls_club_ids: set[str],
    default_date: date,
) -> dict[str, Any] | None:
    player_anchor = tr.select_one(
        "span.hide-for-small a[href*='/profil/spieler/'], a[href*='/profil/spieler/']"
    )
    if player_anchor is None:
        return None
    player_match = PLAYER_HREF_RE.search(str(player_anchor.get("href", "")))
    if player_match is None:
        return None
    player_id = player_match.group(1)
    player_name = (
        player_anchor.get("title")
        or player_anchor.get_text(" ", strip=True)
    )
    if not player_name:
        return None

    cells = tr.find_all("td", recursive=False)
    if not cells:
        cells = tr.find_all("td")

    # Prefer class/href targets: "Left/Joined" uses colspan=2 so header indexes drift.
    fee_anchor = tr.select_one("a[href*='transfer_id']")
    fee_text = (
        fee_anchor.get_text(" ", strip=True)
        if fee_anchor is not None
        else _cell_by_header(cells, header, ("fee", "ablöse", "abloese", "cost"))
    )
    if fee_text is None and cells:
        fee_text = cells[-1].get_text(" ", strip=True)

    mv_cell = tr.select_one("td.mw-transfer-cell")
    market_text = (
        mv_cell.get_text(" ", strip=True)
        if mv_cell is not None
        else _cell_by_header(cells, header, ("market value", "marktwert", "mv"))
    )

    other_anchor = None
    for anchor in tr.select("a[href*='/verein/']"):
        href = str(anchor.get("href", ""))
        if "/profil/" in href:
            continue
        other_anchor = anchor
        if anchor.get_text(strip=True):
            break
    other_id, other_name = _club_from_anchor(other_anchor)

    from_club_id, to_club_id, from_name, to_name = _orient_clubs(
        direction=direction,
        box_club_id=box_club_id,
        box_club_name=box_club_name,
        other_id=other_id,
        other_name=other_name,
    )
    if from_club_id is None or to_club_id is None:
        logger.debug("Skipping transfer for %s: missing club ids", player_id)
        return None

    from_comp = MLS_TM_COMPETITION_ID if from_club_id in mls_club_ids else None
    to_comp = MLS_TM_COMPETITION_ID if to_club_id in mls_club_ids else None
    if from_comp is None and to_comp is None:
        return None

    transfer_date = _extract_date(tr) or default_date
    fee_amount = parse_euro_amount(fee_text)
    # Loan / end-of-loan rows are kept with undisclosed fee semantics.
    if fee_amount is None and fee_text:
        lowered = fee_text.lower()
        if "free" in lowered:
            fee_amount = 0

    return {
        "player_id": player_id,
        "player_name": player_name,
        "transfer_date": transfer_date,
        "transfer_season": season,
        "from_club_id": from_club_id,
        "to_club_id": to_club_id,
        "from_club_name": from_name or "Unknown",
        "to_club_name": to_name or "Unknown",
        "from_domestic_competition_id": from_comp,
        "to_domestic_competition_id": to_comp,
        "transfer_fee": fee_amount,
        "market_value_in_eur": parse_euro_amount(market_text),
        "contract_expiration_date": None,
    }


def _orient_clubs(
    *,
    direction: str,
    box_club_id: str | None,
    box_club_name: str | None,
    other_id: str | None,
    other_name: str | None,
) -> tuple[str | None, str | None, str | None, str | None]:
    if direction == "in":
        return other_id, box_club_id, other_name, box_club_name
    if direction == "out":
        return box_club_id, other_id, box_club_name, other_name
    if box_club_id and other_id:
        return other_id, box_club_id, other_name, box_club_name
    return other_id, box_club_id, other_name, box_club_name


def _club_from_anchor(anchor: Tag | None) -> tuple[str | None, str | None]:
    if anchor is None:
        return None, None
    href = str(anchor.get("href", ""))
    match = CLUB_HREF_RE.search(href)
    club_id = match.group(1) if match else None
    name = anchor.get("title") or anchor.get_text(" ", strip=True) or None
    if name:
        name = name.replace("Array", "").strip()
    return club_id, name


def _extract_date(tr: Tag) -> date | None:
    text = " ".join(tr.stripped_strings)
    match = DATE_RE.search(text)
    if match is None:
        for td in tr.select("td.zentriert"):
            cell = td.get_text(" ", strip=True)
            match = DATE_RE.search(cell)
            if match:
                break
    if match is None:
        return None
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
            return None


def _cell_by_header(
    cells: list[Tag],
    header: list[str],
    needles: tuple[str, ...],
) -> str | None:
    for idx, label in enumerate(header):
        if any(needle in label for needle in needles) and idx < len(cells):
            return cells[idx].get_text(" ", strip=True)
    return None
