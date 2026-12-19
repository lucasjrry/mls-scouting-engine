"""Parse MLS club roster profile PDF text into player designation rows."""

from __future__ import annotations

import re
from datetime import date, datetime
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from ingest.mls.registry import club_id_for_header
from ingest.mls.schemas import DESIGNATION_MAP, RosterProfileRow

HEADER_RE = re.compile(
    r"^(?P<header>.+?)\s*\|\s*ROSTER PROFILE\s*\(as of\s+(?P<as_of>.+?)\)\s*$",
    re.IGNORECASE,
)
AS_OF_FORMATS = (
    "%B %d, %Y",
    "%b %d, %Y",
    "%b. %d, %Y",
)
ROSTER_SECTIONS = {
    "SENIOR ROSTER": "senior",
    "SUPPLEMENTAL ROSTER": "supplemental",
    "SUPPLEMENTAL SPOT 31": "spot_31",
    "SUPPLEMENTAL SLOT 31": "spot_31",
    "OFF-ROSTER (UNAVAILABLE)": "off_roster",
}
STOP_PREFIXES = (
    "DESIGNATED PLAYERS",
    "U22 INITIATIVE PLAYERS",
    "UNAVAILABLE PLAYERS",
    "SEASON-ENDING INJURY LIST",
    "NOTES",
)
DESIGNATION_LABELS = (
    "Young Designated Player",
    "Designated Player",
    "Homegrown Player",
    "U22 Initiative",
    "TAM Player",
    "Generation adidas",
    "Player Professional Development Role",
    "Professional Player Development Role",
)
STATUS_OR_CONTRACT_RE = re.compile(
    r"\b(?:Unavailable|Loan Player|Special Discovery Player|"
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.|Feb\.|Mar\.|Apr\.|Jun\.|Jul\.|Aug\.|Sep\.|Sept\.|Oct\.|Nov\.|Dec\.|"
    r"20\d{2})\b",
    re.IGNORECASE,
)
WRAP_CONTINUATION_RE = re.compile(
    r"^(?:Development|Role|adidas|Initiative|Player|Professional|TAM|U22|"
    r"Homegrown|Designated|Young|Generation|Unavailable|Special|\d)",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"20\d{2}")
HG_SUFFIX_RE = re.compile(r"HG$")
NAME_MARK_RE = re.compile(r"[\*\^\+]+$")
JUNK_NAME_RE = re.compile(r"^[\d\W]+$")


def extract_pdf_text(source: Path | bytes) -> str:
    """Return concatenated page text from a roster-profile PDF."""
    if isinstance(source, Path):
        reader = PdfReader(str(source))
    else:
        reader = PdfReader(BytesIO(source))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages)


def parse_as_of(value: str) -> date:
    text = " ".join(value.replace(".", ". ").split()).replace(". ,", ",")
    text = text.replace("Sept.", "Sep.").replace("Sep. ", "Sep ")
    for fmt in AS_OF_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized roster-profile as-of date: {value!r}")


def map_designation(raw: str | None) -> str | None:
    if raw is None:
        return None
    return DESIGNATION_MAP.get(raw.strip().casefold())


def parse_roster_profile_text(
    text: str,
    *,
    clubs: dict[str, str],
    pulled_at: datetime | None = None,
) -> list[RosterProfileRow]:
    """Parse club pages. Summary lists after the roster are ignored."""
    rows: list[RosterProfileRow] = []
    current_header: str | None = None
    current_as_of: date | None = None
    current_slot: str | None = None
    pending: str | None = None

    def flush_pending() -> None:
        nonlocal pending
        if pending is None or current_header is None or current_as_of is None or current_slot is None:
            pending = None
            return
        parsed = _parse_player_line(pending)
        pending = None
        if parsed is None:
            return
        name, raw = parsed
        rows.append(
            RosterProfileRow(
                as_of_date=current_as_of,
                season=current_as_of.year,
                club_header=current_header,
                asa_team_id=club_id_for_header(current_header, clubs),
                player_name=name,
                raw_designation=raw,
                roster_designation=map_designation(raw),
                roster_slot=current_slot,
                pulled_at=pulled_at,
            )
        )

    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        header = HEADER_RE.match(line)
        if header:
            flush_pending()
            current_header = header.group("header").strip()
            current_as_of = parse_as_of(header.group("as_of"))
            current_slot = None
            continue
        upper = line.upper()
        if upper in ROSTER_SECTIONS:
            flush_pending()
            current_slot = ROSTER_SECTIONS[upper]
            continue
        if upper.startswith(STOP_PREFIXES) or upper.endswith("GAM AVAILABLE"):
            flush_pending()
            current_slot = None
            continue
        if current_slot is None:
            continue
        if upper.startswith("NAME ROSTER") or upper in {"CONTRACT", "THRU OPTION YEARS"}:
            continue
        if pending is not None:
            if _continues_previous(pending, line):
                pending = _join_wrapped(pending, line)
                continue
            flush_pending()
        pending = line
    flush_pending()
    if not rows:
        raise ValueError("Roster profile parse produced no player rows")
    return rows


def parse_roster_profile_pdf(
    source: Path | bytes,
    *,
    clubs: dict[str, str],
    pulled_at: datetime | None = None,
) -> list[RosterProfileRow]:
    return parse_roster_profile_text(
        extract_pdf_text(source),
        clubs=clubs,
        pulled_at=pulled_at,
    )


def _continues_previous(previous: str, line: str) -> bool:
    stripped = previous.rstrip()
    if stripped.endswith((",", "-")):
        return True
    if YEAR_RE.search(previous):
        return False
    # A name-only roster row is complete. The next player line is not a wrap.
    return not _starts_new_player(line)


def _starts_new_player(line: str) -> bool:
    if WRAP_CONTINUATION_RE.match(line):
        return False
    if YEAR_RE.search(line):
        return True
    return any(re.search(rf"\b{re.escape(label)}\b", line, flags=re.IGNORECASE) for label in DESIGNATION_LABELS)


def _join_wrapped(previous: str, line: str) -> str:
    stripped = previous.rstrip()
    if stripped.endswith("-"):
        return stripped[:-1] + line.lstrip()
    return f"{stripped} {line}"


def _parse_player_line(line: str) -> tuple[str, str | None] | None:
    text = line.strip()
    if not text or text.upper() in ROSTER_SECTIONS:
        return None
    raw: str | None = None
    name_part = text
    match = _first_designation(text)
    if match is not None:
        raw = match[0]
        name_part = text[: match[1]]
    else:
        cut = STATUS_OR_CONTRACT_RE.search(text)
        if cut is not None:
            name_part = text[: cut.start()]
    name = _clean_player_name(name_part)
    if not name or JUNK_NAME_RE.match(name):
        return None
    return name, raw


def _first_designation(text: str) -> tuple[str, int] | None:
    """Return the earliest designation label. Cap labels beat Homegrown."""
    found: list[tuple[int, int, str]] = []
    for label in DESIGNATION_LABELS:
        match = re.search(rf"\b{re.escape(label)}\b", text, flags=re.IGNORECASE)
        if match:
            found.append((match.start(), -len(label), label))
    if not found:
        return None
    found.sort()
    start, _, label = found[0]
    cap = [item for item in found if map_designation(item[2]) in {"dp", "u22_initiative", "tam"}]
    if cap:
        start, _, label = cap[0]
    return label, start


def _clean_player_name(value: str) -> str:
    name = " ".join(value.split()).strip(" -")
    name = NAME_MARK_RE.sub("", name).strip()
    if name.endswith("HG") and len(name) > 2:
        name = name[:-2].rstrip()
    return name
