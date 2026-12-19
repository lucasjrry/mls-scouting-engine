"""Deterministic-first ASA ↔ Transfermarkt player resolution.

Tier 1 is `pipeline/config/player_overrides.yaml` and always wins.
Tier 2 is an exact normalized name plus a birth date within one day.
Tier 3a is `token_sort_ratio` >= 90, or a two-token subset match, with the
same birth-date guard. Tier 3b is `token_sort_ratio` >= 98 plus a shared
club-season, and it is the only tier that may ignore a birth-date disagreement.
Anything else is quarantined out of cross-source training joins.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from rapidfuzz import fuzz
from unidecode import unidecode

logger = logging.getLogger(__name__)

# July 2026 Transfermarkt snapshot cutoff. Callers can override this.
DEFAULT_SNAPSHOT_DATE = date(2026, 7, 6)

FUZZY_DOB_THRESHOLD = 90.0
FUZZY_TENURE_THRESHOLD = 98.0
DOB_TOLERANCE_DAYS = 1
SUFFIX_TOKENS = frozenset({"jr", "sr", "ii", "iii", "iv"})

LINK_OVERRIDE = "override"
LINK_EXACT = "exact"
LINK_FUZZY = "fuzzy"
LINK_ASA_ONLY = "asa_only"
LINK_TM_ONLY = "tm_only"

METHOD_OVERRIDE = "override"
METHOD_EXACT = "exact_name_dob"
METHOD_FUZZY = "fuzzy"
METHOD_UNMATCHED = "unmatched"

REVIEW_ACCEPTED = "accepted"
REVIEW_QUARANTINED = "quarantined"

REASON_NO_CANDIDATE = "no_candidate"
REASON_BELOW = "below_threshold"
REASON_DOB = "dob_disagrees"
REASON_AMBIGUOUS = "ambiguous"
REASON_TM_ONLY = "tm_only"

SOURCE_ASA = "asa"
SOURCE_TM = "transfermarkt"

PLAYER_SCHEMA: dict[str, pl.DataType] = {
    "player_id": pl.Utf8,
    "display_name": pl.Utf8,
    "birth_date": pl.Date,
    "primary_position": pl.Utf8,
    "broad_position": pl.Utf8,
    "nationality": pl.Utf8,
    "height_ft": pl.Float64,
    "height_in": pl.Float64,
    "weight_lb": pl.Float64,
    "link_status": pl.Utf8,
}

SOURCE_SCHEMA: dict[str, pl.DataType] = {
    "source": pl.Utf8,
    "source_player_id": pl.Utf8,
    "player_id": pl.Utf8,
    "match_method": pl.Utf8,
    "match_score": pl.Float64,
    "review_status": pl.Utf8,
}

AUDIT_SCHEMA: dict[str, pl.DataType] = {
    "asa_player_id": pl.Utf8,
    "player_name": pl.Utf8,
    "birth_date": pl.Date,
    "minutes": pl.Int64,
    "best_tm_player_id": pl.Utf8,
    "best_tm_name": pl.Utf8,
    "best_tm_birth_date": pl.Date,
    "best_score": pl.Float64,
    "dob_delta_days": pl.Int64,
    "tenure_overlap": pl.Boolean,
    "reason": pl.Utf8,
}


@dataclass(frozen=True)
class PlayerOverride:
    """One human pin from ASA id to Transfermarkt id."""

    asa_player_id: str
    tm_player_id: str
    note: str | None = None


@dataclass(frozen=True)
class Resolution:
    """Canonical players, source crosswalk, and the quarantine audit."""

    players: pl.DataFrame
    source_ids: pl.DataFrame
    audit: pl.DataFrame


@dataclass
class _Asa:
    asa_player_id: str
    player_name: str
    normalized_name: str
    birth_date: date | None
    nationality: str | None
    broad_position: str | None
    primary_position: str | None
    height_ft: float | None
    height_in: float | None
    weight_lb: float | None
    minutes: int


@dataclass
class _Tm:
    tm_player_id: str
    player_name: str
    normalized_name: str
    birth_date: date | None
    nationality: str | None


@dataclass
class _Accepted:
    asa: _Asa
    tm: _Tm | None
    link_status: str
    match_method: str
    match_score: float | None
    reserved_tm_id: str | None = None


def repo_root() -> Path:
    """Repository root, independent of the caller's cwd."""
    return Path(__file__).resolve().parents[2]


def default_overrides_path() -> Path:
    return repo_root() / "pipeline" / "config" / "player_overrides.yaml"


def default_crosswalk_path() -> Path:
    return repo_root() / "pipeline" / "config" / "club_crosswalk.yaml"


def default_audit_path() -> Path:
    return repo_root() / "data" / "audit" / "unmatched_players.parquet"


def canonical_asa_player_id(asa_player_id: str) -> str:
    """Stable id for any player who appears in ASA."""
    return f"plr_asa_{asa_player_id}"


def canonical_tm_player_id(tm_player_id: str) -> str:
    """Stable id used until a Transfermarkt row is linked to an ASA player."""
    return f"plr_tm_{tm_player_id}"


def normalize_name(name: str | None) -> str:
    """ASCII-fold, drop punctuation and generational suffixes, collapse space."""
    if name is None:
        return ""
    text = unidecode(str(name)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [token for token in text.split() if token not in SUFFIX_TOKENS]
    return " ".join(tokens)


def name_score(left: str, right: str) -> float:
    """Name similarity, with a narrow boost for extra middle names.

    `token_sort_ratio` handles reordered names. A one-letter given-name
    change can reverse token order and collapse that score, so the plain
    ratio is kept as well. "Augustin Anello" and "Agustin Anello" score
    48 on token sort and 97 on ratio. `token_set_ratio` of 100 is kept
    only when the shorter name has at least two tokens and each of them
    appears in the longer name. That accepts "Nathan Saliba" inside
    "Nathan Dylan Saliba" and rejects "Pedro" inside "Joao Pedro".
    """
    if not left or not right:
        return 0.0
    sort_score = float(fuzz.token_sort_ratio(left, right))
    plain_score = float(fuzz.ratio(left, right))
    score = max(sort_score, plain_score)
    if _subset_name(left, right):
        return max(score, 100.0)
    return score


def load_overrides(path: Path) -> list[PlayerOverride]:
    """Read player overrides. Duplicate ASA or Transfermarkt ids are an error."""
    if not path.is_file():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("overrides") or []
    overrides: list[PlayerOverride] = []
    seen_asa: set[str] = set()
    seen_tm: set[str] = set()
    for entry in entries:
        asa_player_id = str(entry["asa_player_id"]).strip()
        tm_player_id = str(entry["tm_player_id"]).strip()
        if asa_player_id in seen_asa or tm_player_id in seen_tm:
            raise ValueError(
                f"Duplicate override for asa={asa_player_id} tm={tm_player_id}"
            )
        seen_asa.add(asa_player_id)
        seen_tm.add(tm_player_id)
        note = entry.get("note")
        overrides.append(
            PlayerOverride(
                asa_player_id=asa_player_id,
                tm_player_id=tm_player_id,
                note=None if note is None else str(note),
            )
        )
    return overrides


def load_club_crosswalk(path: Path) -> dict[str, str | None]:
    """Map `asa_team_id` to `tm_club_id`. Missing clubs stay None."""
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mapping: dict[str, str | None] = {}
    for entry in raw.get("clubs") or []:
        asa_team_id = str(entry["asa_team_id"]).strip()
        tm_club_id = entry.get("tm_club_id")
        mapping[asa_team_id] = None if tm_club_id is None else str(tm_club_id).strip()
    return mapping


def resolve_players(
    asa_players: pl.DataFrame,
    tm_players: pl.DataFrame,
    *,
    overrides: list[PlayerOverride] | None = None,
    minutes: pl.DataFrame | None = None,
    asa_stints: pl.DataFrame | None = None,
    transfers: pl.DataFrame | None = None,
    club_crosswalk: dict[str, str | None] | None = None,
    snapshot_date: date = DEFAULT_SNAPSHOT_DATE,
) -> Resolution:
    """Link ASA players to Transfermarkt players and quarantine the rest."""
    asa_rows = _asa_records(asa_players, minutes)
    tm_rows = _tm_records(tm_players)
    tm_by_id = {row.tm_player_id: row for row in tm_rows}
    by_name: dict[str, list[_Tm]] = defaultdict(list)
    by_dob: dict[date, list[_Tm]] = defaultdict(list)
    for row in tm_rows:
        if row.normalized_name:
            by_name[row.normalized_name].append(row)
        if row.birth_date is not None:
            by_dob[row.birth_date].append(row)

    asa_clubs = _asa_club_seasons(asa_stints, club_crosswalk or {})
    tm_clubs = _tm_club_seasons(transfers, tm_players, snapshot_date)

    accepted: dict[str, _Accepted] = {}
    stopped: set[str] = set()
    ambiguous: set[str] = set()
    available: set[str] = set(tm_by_id)

    for override in overrides or []:
        asa = next((row for row in asa_rows if row.asa_player_id == override.asa_player_id), None)
        if asa is None:
            logger.warning(
                "Override ASA id %s is not in the player extract",
                override.asa_player_id,
            )
            continue
        if asa.asa_player_id in accepted:
            continue
        accepted[asa.asa_player_id] = _Accepted(
            asa=asa,
            tm=tm_by_id.get(override.tm_player_id),
            link_status=LINK_OVERRIDE,
            match_method=METHOD_OVERRIDE,
            match_score=None,
            reserved_tm_id=override.tm_player_id,
        )
        available.discard(override.tm_player_id)

    def _open(asa: _Asa) -> bool:
        return asa.asa_player_id not in accepted and asa.asa_player_id not in stopped

    def _apply(candidates_for: Any, link_status: str, match_method: str) -> None:
        proposals: list[tuple[_Asa, _Tm, float]] = []
        for asa in asa_rows:
            if not _open(asa):
                continue
            hits = candidates_for(asa)
            dedup: dict[str, tuple[_Tm, float]] = {}
            for tm, score in hits:
                dedup[tm.tm_player_id] = (tm, score)
            if len(dedup) > 1:
                stopped.add(asa.asa_player_id)
                ambiguous.add(asa.asa_player_id)
                continue
            if len(dedup) == 1:
                tm, score = next(iter(dedup.values()))
                proposals.append((asa, tm, score))

        grouped: dict[str, list[tuple[_Asa, _Tm, float]]] = defaultdict(list)
        for proposal in proposals:
            grouped[proposal[1].tm_player_id].append(proposal)
        for tm_id, group in grouped.items():
            if len(group) > 1:
                for asa, _tm, _score in group:
                    stopped.add(asa.asa_player_id)
                    ambiguous.add(asa.asa_player_id)
                available.discard(tm_id)
                continue
            asa, tm, score = group[0]
            accepted[asa.asa_player_id] = _Accepted(
                asa=asa,
                tm=tm,
                link_status=link_status,
                match_method=match_method,
                match_score=score,
                reserved_tm_id=tm.tm_player_id,
            )
            available.discard(tm.tm_player_id)

    def _tier2(asa: _Asa) -> list[tuple[_Tm, float]]:
        if not asa.normalized_name or asa.birth_date is None:
            return []
        hits: list[tuple[_Tm, float]] = []
        for tm in by_name.get(asa.normalized_name, []):
            if tm.tm_player_id not in available or tm.birth_date is None:
                continue
            if abs((asa.birth_date - tm.birth_date).days) <= DOB_TOLERANCE_DAYS:
                hits.append((tm, 100.0))
        return hits

    def _tier3a(asa: _Asa) -> list[tuple[_Tm, float]]:
        if not asa.normalized_name or asa.birth_date is None:
            return []
        hits: list[tuple[_Tm, float]] = []
        seen: set[str] = set()
        for offset in (-DOB_TOLERANCE_DAYS, 0, DOB_TOLERANCE_DAYS):
            day = asa.birth_date + timedelta(days=offset)
            for tm in by_dob.get(day, []):
                if tm.tm_player_id not in available or tm.tm_player_id in seen:
                    continue
                seen.add(tm.tm_player_id)
                score = name_score(asa.normalized_name, tm.normalized_name)
                if score >= FUZZY_DOB_THRESHOLD:
                    hits.append((tm, score))
        return hits

    def _tier3b(asa: _Asa) -> list[tuple[_Tm, float]]:
        if not asa.normalized_name:
            return []
        keys = asa_clubs.get(asa.asa_player_id, set())
        if not keys:
            return []
        hits: list[tuple[_Tm, float]] = []
        for tm in tm_rows:
            if tm.tm_player_id not in available:
                continue
            if not keys & tm_clubs.get(tm.tm_player_id, set()):
                continue
            score = name_score(asa.normalized_name, tm.normalized_name)
            if score >= FUZZY_TENURE_THRESHOLD:
                hits.append((tm, score))
        return hits

    _apply(_tier2, LINK_EXACT, METHOD_EXACT)
    _apply(_tier3a, LINK_FUZZY, METHOD_FUZZY)
    _apply(_tier3b, LINK_FUZZY, METHOD_FUZZY)

    claimed_tm = {
        link.reserved_tm_id
        for link in accepted.values()
        if link.reserved_tm_id is not None
    }

    player_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for asa in asa_rows:
        link = accepted.get(asa.asa_player_id)
        player_id = canonical_asa_player_id(asa.asa_player_id)
        if link is None:
            best, best_score, delta, overlap = _best_tm(asa, tm_rows, asa_clubs, tm_clubs)
            reason = _quarantine_reason(
                ambiguous=asa.asa_player_id in ambiguous,
                best_score=best_score,
                delta=delta,
            )
            player_rows.append(_asa_player_row(asa, None, player_id, LINK_ASA_ONLY))
            source_rows.append(
                _source_row(
                    SOURCE_ASA,
                    asa.asa_player_id,
                    player_id,
                    METHOD_UNMATCHED,
                    None,
                    REVIEW_QUARANTINED,
                )
            )
            audit_rows.append(
                {
                    "asa_player_id": asa.asa_player_id,
                    "player_name": asa.player_name,
                    "birth_date": asa.birth_date,
                    "minutes": asa.minutes,
                    "best_tm_player_id": None if best is None else best.tm_player_id,
                    "best_tm_name": None if best is None else best.player_name,
                    "best_tm_birth_date": None if best is None else best.birth_date,
                    "best_score": best_score,
                    "dob_delta_days": delta,
                    "tenure_overlap": overlap,
                    "reason": reason,
                }
            )
            continue

        player_rows.append(_asa_player_row(asa, link.tm, player_id, link.link_status))
        source_rows.append(
            _source_row(
                SOURCE_ASA,
                asa.asa_player_id,
                player_id,
                link.match_method,
                link.match_score,
                REVIEW_ACCEPTED,
            )
        )
        tm_id = link.reserved_tm_id
        if tm_id is not None:
            source_rows.append(
                _source_row(
                    SOURCE_TM,
                    tm_id,
                    player_id,
                    link.match_method,
                    link.match_score,
                    REVIEW_ACCEPTED,
                )
            )

    for tm in tm_rows:
        if tm.tm_player_id in claimed_tm:
            continue
        player_id = canonical_tm_player_id(tm.tm_player_id)
        player_rows.append(
            {
                "player_id": player_id,
                "display_name": tm.player_name or tm.tm_player_id,
                "birth_date": tm.birth_date,
                "primary_position": None,
                "broad_position": None,
                "nationality": tm.nationality,
                "height_ft": None,
                "height_in": None,
                "weight_lb": None,
                "link_status": LINK_TM_ONLY,
            }
        )
        source_rows.append(
            _source_row(
                SOURCE_TM,
                tm.tm_player_id,
                player_id,
                METHOD_UNMATCHED,
                None,
                REVIEW_QUARANTINED,
            )
        )
        audit_rows.append(
            {
                "asa_player_id": None,
                "player_name": tm.player_name,
                "birth_date": tm.birth_date,
                "minutes": 0,
                "best_tm_player_id": tm.tm_player_id,
                "best_tm_name": tm.player_name,
                "best_tm_birth_date": tm.birth_date,
                "best_score": None,
                "dob_delta_days": None,
                "tenure_overlap": False,
                "reason": REASON_TM_ONLY,
            }
        )

    players = pl.DataFrame(player_rows, schema=PLAYER_SCHEMA).sort("player_id")
    source_ids = pl.DataFrame(source_rows, schema=SOURCE_SCHEMA).sort(
        ["source", "source_player_id"]
    )
    audit = _sort_audit(pl.DataFrame(audit_rows, schema=AUDIT_SCHEMA))
    logger.info(
        "Resolved %s players (%s accepted links, %s audit rows)",
        players.height,
        sum(1 for link in accepted.values()),
        audit.height,
    )
    return Resolution(players=players, source_ids=source_ids, audit=audit)


def write_audit(frame: pl.DataFrame, path: Path) -> None:
    """Write the quarantine audit, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def _subset_name(left: str, right: str) -> bool:
    left_tokens = left.split()
    right_tokens = right.split()
    if len(left_tokens) > len(right_tokens):
        shorter, longer = right_tokens, left_tokens
    else:
        shorter, longer = left_tokens, right_tokens
    if len(shorter) < 2 or not set(shorter).issubset(set(longer)):
        return False
    return fuzz.token_set_ratio(left, right) == 100


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan", "nat"}:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    if number is None:
        return None
    return int(number)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def _asa_records(frame: pl.DataFrame, minutes: pl.DataFrame | None) -> list[_Asa]:
    minute_map: dict[str, int] = defaultdict(int)
    if minutes is not None and not minutes.is_empty() and "asa_player_id" in minutes.columns:
        for row in minutes.iter_rows(named=True):
            asa_player_id = _text(row.get("asa_player_id"))
            if asa_player_id is None:
                continue
            minute_map[asa_player_id] += _as_int(row.get("minutes")) or 0

    records: list[_Asa] = []
    seen: set[str] = set()
    if frame.is_empty() or "asa_player_id" not in frame.columns:
        return records
    for row in frame.iter_rows(named=True):
        asa_player_id = _text(row.get("asa_player_id"))
        if asa_player_id is None or asa_player_id in seen:
            continue
        seen.add(asa_player_id)
        player_name = _text(row.get("player_name")) or asa_player_id
        records.append(
            _Asa(
                asa_player_id=asa_player_id,
                player_name=player_name,
                normalized_name=normalize_name(player_name),
                birth_date=_as_date(row.get("birth_date")),
                nationality=_text(row.get("nationality")),
                broad_position=_text(row.get("primary_broad_position")),
                primary_position=_text(row.get("primary_general_position")),
                height_ft=_as_float(row.get("height_ft")),
                height_in=_as_float(row.get("height_in")),
                weight_lb=_as_float(row.get("weight_lb")),
                minutes=minute_map.get(asa_player_id, 0),
            )
        )
    return records


def _tm_records(frame: pl.DataFrame) -> list[_Tm]:
    records: list[_Tm] = []
    seen: set[str] = set()
    if frame.is_empty() or "tm_player_id" not in frame.columns:
        return records
    for row in frame.iter_rows(named=True):
        tm_player_id = _text(row.get("tm_player_id"))
        if tm_player_id is None or tm_player_id in seen:
            continue
        seen.add(tm_player_id)
        player_name = _text(row.get("player_name")) or tm_player_id
        birth = row.get("date_of_birth", row.get("birth_date"))
        nationality = row.get("country_of_citizenship", row.get("nationality"))
        records.append(
            _Tm(
                tm_player_id=tm_player_id,
                player_name=player_name,
                normalized_name=normalize_name(player_name),
                birth_date=_as_date(birth),
                nationality=_text(nationality),
            )
        )
    return records


def _asa_club_seasons(
    stints: pl.DataFrame | None,
    crosswalk: dict[str, str | None],
) -> dict[str, set[tuple[str, int]]]:
    seasons: dict[str, set[tuple[str, int]]] = defaultdict(set)
    if stints is None or stints.is_empty():
        return seasons
    required = {"asa_player_id", "season", "asa_team_id"}
    if not required.issubset(stints.columns):
        return seasons
    for row in stints.iter_rows(named=True):
        asa_player_id = _text(row.get("asa_player_id"))
        season = _as_int(row.get("season"))
        tm_club_id = crosswalk.get(_text(row.get("asa_team_id")) or "")
        if asa_player_id is None or season is None or not tm_club_id:
            continue
        seasons[asa_player_id].add((tm_club_id, season))
    return seasons


def _tm_club_seasons(
    transfers: pl.DataFrame | None,
    tm_players: pl.DataFrame,
    snapshot_date: date,
) -> dict[str, set[tuple[str, int]]]:
    """Club-seasons touched by transfer intervals and the current-club tail."""
    by_player: dict[str, list[tuple[date, str]]] = defaultdict(list)
    if (
        transfers is not None
        and not transfers.is_empty()
        and {"tm_player_id", "transfer_date", "to_tm_club_id"}.issubset(transfers.columns)
    ):
        for row in transfers.iter_rows(named=True):
            tm_player_id = _text(row.get("tm_player_id"))
            transfer_date = _as_date(row.get("transfer_date"))
            club_id = _text(row.get("to_tm_club_id"))
            if tm_player_id is None or transfer_date is None or club_id is None:
                continue
            by_player[tm_player_id].append((transfer_date, club_id))

    current: dict[str, str] = {}
    if not tm_players.is_empty() and "tm_player_id" in tm_players.columns:
        for row in tm_players.iter_rows(named=True):
            tm_player_id = _text(row.get("tm_player_id"))
            club_id = _text(row.get("tm_club_id"))
            if tm_player_id is not None and club_id is not None:
                current[tm_player_id] = club_id

    seasons: dict[str, set[tuple[str, int]]] = defaultdict(set)
    player_ids = set(by_player) | set(current)
    for tm_player_id in player_ids:
        moves = sorted(by_player.get(tm_player_id, []))
        intervals: list[tuple[str, date, date]] = []
        for index, (start, club_id) in enumerate(moves):
            if index + 1 < len(moves):
                end = moves[index + 1][0] - timedelta(days=1)
            else:
                end = snapshot_date
            if end >= start:
                intervals.append((club_id, start, end))
        current_club = current.get(tm_player_id)
        last_club = moves[-1][1] if moves else None
        if current_club is not None and current_club != last_club:
            intervals.append((current_club, date(snapshot_date.year, 1, 1), snapshot_date))
        for club_id, start, end in intervals:
            for year in range(start.year, end.year + 1):
                seasons[tm_player_id].add((club_id, year))
    return seasons


def _best_tm(
    asa: _Asa,
    tm_rows: list[_Tm],
    asa_clubs: dict[str, set[tuple[str, int]]],
    tm_clubs: dict[str, set[tuple[str, int]]],
) -> tuple[_Tm | None, float | None, int | None, bool]:
    best: _Tm | None = None
    best_score: float | None = None
    best_delta: int | None = None
    best_key: tuple[float, int, str] | None = None
    asa_keys = asa_clubs.get(asa.asa_player_id, set())
    for tm in tm_rows:
        score = name_score(asa.normalized_name, tm.normalized_name)
        if score <= 0:
            continue
        delta = _dob_delta(asa.birth_date, tm.birth_date)
        abs_delta = abs(delta) if delta is not None else 10**9
        key = (score, -abs_delta, tm.tm_player_id)
        if best_key is None or key > best_key:
            best_key = key
            best = tm
            best_score = score
            best_delta = delta
    if best is None or best_score is None:
        return None, None, None, False
    overlap = bool(asa_keys & tm_clubs.get(best.tm_player_id, set()))
    return best, best_score, best_delta, overlap


def _dob_delta(left: date | None, right: date | None) -> int | None:
    if left is None or right is None:
        return None
    return (left - right).days


def _quarantine_reason(*, ambiguous: bool, best_score: float | None, delta: int | None) -> str:
    if ambiguous:
        return REASON_AMBIGUOUS
    if best_score is None:
        return REASON_NO_CANDIDATE
    if best_score >= FUZZY_DOB_THRESHOLD:
        dob_ok = delta is not None and abs(delta) <= DOB_TOLERANCE_DAYS
        if not dob_ok:
            return REASON_DOB
        return REASON_AMBIGUOUS
    return REASON_BELOW


def _asa_player_row(
    asa: _Asa,
    tm: _Tm | None,
    player_id: str,
    link_status: str,
) -> dict[str, Any]:
    display = asa.player_name or (tm.player_name if tm is not None else "") or asa.asa_player_id
    birth = asa.birth_date if asa.birth_date is not None else (None if tm is None else tm.birth_date)
    nationality = asa.nationality or (None if tm is None else tm.nationality)
    return {
        "player_id": player_id,
        "display_name": display,
        "birth_date": birth,
        "primary_position": asa.primary_position,
        "broad_position": asa.broad_position,
        "nationality": nationality,
        "height_ft": asa.height_ft,
        "height_in": asa.height_in,
        "weight_lb": asa.weight_lb,
        "link_status": link_status,
    }


def _source_row(
    source: str,
    source_player_id: str,
    player_id: str,
    match_method: str,
    match_score: float | None,
    review_status: str,
) -> dict[str, Any]:
    return {
        "source": source,
        "source_player_id": source_player_id,
        "player_id": player_id,
        "match_method": match_method,
        "match_score": match_score,
        "review_status": review_status,
    }


def _sort_audit(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return frame
    return (
        frame.with_columns(pl.col("reason").eq(REASON_TM_ONLY).alias("_tm_only"))
        .sort(
            ["_tm_only", "minutes", "player_name"],
            descending=[False, True, False],
            nulls_last=True,
        )
        .drop("_tm_only")
    )
