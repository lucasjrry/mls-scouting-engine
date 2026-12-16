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


_MONTH_NUMBERS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_NAMED_DATE_RE = re.compile(
    r"(?P<a>[A-Za-z]{3,9}|\d{1,2})[.,]?\s+(?P<b>[A-Za-z]{3,9}|\d{1,2}),?\s+(?P<year>\d{4})"
)


def parse_mls_latest_transfers_html(
    html: str,
    *,
    mls_club_ids: set[str],
) -> list[dict[str, Any]]:
    """Parse the first MLS latest-transfers page into TmTransfer-shaped dicts.

    A row is kept only when it has a real date and at least one MLS club.
    Undated rows are dropped. There is no 1 July stand-in. Loan text stays
    an undisclosed fee.
    """
    soup = BeautifulSoup(html, "lxml")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    grids = soup.select("div.grid-view")
    if grids:
        for grid in grids:
            table = grid.select_one("table.items")
            if table is None or not _is_latest_transfer_table(table):
                continue
            _consume_latest_table(
                table,
                rows,
                seen,
                mls_club_ids=mls_club_ids,
                key_dates=_key_dates(grid),
            )
    else:
        for table in soup.select("div.responsive-table table, table.items"):
            _consume_latest_table(
                table,
                rows,
                seen,
                mls_club_ids=mls_club_ids,
                key_dates=[],
            )

    logger.info("Parsed %s transfer rows from MLS latest-transfers HTML", len(rows))
    return rows


def _key_dates(grid: Tag) -> list[date]:
    """ISO dates Transfermarkt stores beside the latest-transfers table, one per row."""
    keys = grid.select_one("div.keys")
    if keys is None:
        return []
    dates: list[date] = []
    for span in keys.select("span"):
        parsed = _parse_date_text(span.get_text(strip=True))
        if parsed is not None:
            dates.append(parsed)
    return dates


def _consume_latest_table(
    table: Tag,
    rows: list[dict[str, Any]],
    seen: set[tuple[str, str, str, str]],
    *,
    mls_club_ids: set[str],
    key_dates: list[date],
) -> None:
    group_date: date | None = None
    data_index = 0
    tbody = table.find("tbody")
    if tbody is None:
        return
    for tr in tbody.find_all("tr", recursive=False):
        if _is_date_group(tr):
            group_date = _parse_date_text(" ".join(tr.stripped_strings))
            continue
        if tr.select_one("a[href*='/profil/spieler/']") is None:
            continue
        keyed = key_dates[data_index] if data_index < len(key_dates) else None
        data_index += 1
        parsed = _parse_latest_row(
            tr,
            mls_club_ids=mls_club_ids,
            group_date=keyed or group_date,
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
    if key_dates and data_index != len(key_dates):
        logger.warning(
            "Latest-transfers date list has %s entries for %s player rows",
            len(key_dates),
            data_index,
        )


def _is_latest_transfer_table(table: Tag) -> bool:
    """The page also holds a market-value table. Only the from/to list is transfers."""
    header = _header_labels(table)
    if not header:
        return True
    has_from = any(label in {"from", "left"} or "left" in label for label in header)
    has_to = any(label in {"to", "joined"} or "joined" in label for label in header)
    return has_from and has_to


def _is_date_group(tr: Tag) -> bool:
    if tr.select_one("a[href*='/profil/spieler/']") is not None:
        return False
    classes = tr.get("class") or []
    if "extrarow" in classes:
        return True
    cells = tr.find_all("td", recursive=False)
    return len(cells) == 1 and cells[0].has_attr("colspan")


def _parse_latest_row(
    tr: Tag,
    *,
    mls_club_ids: set[str],
    group_date: date | None,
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
    player_name = player_anchor.get("title") or player_anchor.get_text(" ", strip=True)
    if not player_name:
        return None

    clubs = _ordered_clubs(tr)
    if len(clubs) < 2:
        logger.debug("Skipping latest transfer for %s: fewer than two clubs", player_id)
        return None
    from_club_id, from_name = clubs[0]
    to_club_id, to_name = clubs[1]
    from_comp = MLS_TM_COMPETITION_ID if from_club_id in mls_club_ids else None
    to_comp = MLS_TM_COMPETITION_ID if to_club_id in mls_club_ids else None
    if from_comp is None and to_comp is None:
        return None

    transfer_date = _row_date(tr) or group_date
    if transfer_date is None:
        logger.debug("Skipping latest transfer for %s: no date", player_id)
        return None

    cells = tr.find_all("td", recursive=False) or tr.find_all("td")
    header = _header_labels(tr.find_parent("table")) if tr.find_parent("table") else []
    fee_anchor = tr.select_one("a[href*='transfer_id']")
    fee_text = (
        fee_anchor.get_text(" ", strip=True)
        if fee_anchor is not None
        else _cell_by_header(cells, header, ("fee", "ablöse", "abloese", "cost"))
    )
    if fee_text is None and cells:
        fee_text = cells[-1].get_text(" ", strip=True)
    market_cell = tr.select_one("td.mw-transfer-cell")
    market_text = (
        market_cell.get_text(" ", strip=True)
        if market_cell is not None
        else _cell_by_header(cells, header, ("market value", "marktwert", "mv"))
    )
    fee_amount = _latest_fee_amount(fee_text)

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
        "transfer_fee": fee_amount,
        "market_value_in_eur": parse_euro_amount(market_text),
        "contract_expiration_date": None,
    }


def _ordered_clubs(tr: Tag) -> list[tuple[str, str | None]]:
    """Left club, then joined club. A logo link and its name link share an id."""
    clubs: list[tuple[str, str | None]] = []
    for anchor in tr.select("a[href*='/verein/']"):
        href = str(anchor.get("href", ""))
        if "/profil/" in href:
            continue
        club_id, name = _club_from_anchor(anchor)
        if club_id is None:
            continue
        if clubs and clubs[-1][0] == club_id:
            if name and not clubs[-1][1]:
                clubs[-1] = (club_id, name)
            continue
        if any(club_id == existing for existing, _name in clubs):
            continue
        clubs.append((club_id, name))
    return clubs


def _latest_fee_amount(fee_text: str | None) -> int | None:
    """Loan wording stays undisclosed. A free transfer is 0."""
    if not fee_text:
        return None
    lowered = fee_text.lower()
    if "loan" in lowered:
        return None
    amount = parse_euro_amount(fee_text)
    if amount is None and "free" in lowered:
        return 0
    return amount


def _row_date(tr: Tag) -> date | None:
    for td in tr.find_all("td", recursive=False):
        parsed = _parse_date_text(td.get_text(" ", strip=True))
        if parsed is not None:
            return parsed
    return _parse_date_text(" ".join(tr.stripped_strings))


def _season_label(when: date) -> str:
    saison = when.year if when.month >= 7 else when.year - 1
    return transfer_season_label(saison)


_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def _parse_date_text(text: str) -> date | None:
    iso = _ISO_DATE_RE.search(text)
    if iso is not None:
        parsed = _safe_date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        if parsed is not None:
            return parsed
    named = _NAMED_DATE_RE.search(text)
    if named is not None:
        year = int(named.group("year"))
        first, second = named.group("a"), named.group("b")
        if first.lower() in _MONTH_NUMBERS and second.isdigit():
            return _safe_date(year, _MONTH_NUMBERS[first.lower()], int(second))
        if second.lower() in _MONTH_NUMBERS and first.isdigit():
            return _safe_date(year, _MONTH_NUMBERS[second.lower()], int(first))
    match = DATE_RE.search(text)
    if match is None:
        return None
    day, month, year = match.groups()
    year_i = int(year)
    if year_i < 100:
        year_i += 2000
    parsed = _safe_date(year_i, int(month), int(day))
    if parsed is not None:
        return parsed
    return _safe_date(year_i, int(day), int(month))


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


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
        _text_without_loan_note(fee_anchor)
        if fee_anchor is not None
        else _cell_by_header(cells, header, ("fee", "ablöse", "abloese", "cost"))
    )
    if fee_text is None and cells:
        fee_text = _text_without_loan_note(cells[-1])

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


def _text_without_loan_note(node: Tag) -> str:
    """Drop an italic loan-end date. An italic loan fee stays."""
    cleaned = BeautifulSoup(str(node), "lxml")
    for note in cleaned.select("i.normaler-text"):
        if DATE_RE.search(note.get_text(" ", strip=True)):
            note.decompose()
    return cleaned.get_text(" ", strip=True)


def _extract_date(tr: Tag) -> date | None:
    """Transfer date on the row. The italic fee note is a loan end, not the move."""
    cleaned = BeautifulSoup(str(tr), "lxml")
    for note in cleaned.select("i.normaler-text"):
        note.decompose()
    text = " ".join(cleaned.stripped_strings)
    match = DATE_RE.search(text)
    if match is None:
        for td in cleaned.select("td.zentriert"):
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
