"""Load the static MLS1 club registry used for squad URL construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ingest.tm.constants import CLUBS_YAML_PATH, MLS_TM_COMPETITION_ID


@dataclass(frozen=True)
class MlsClub:
    tm_club_id: str
    slug: str
    name: str

    @property
    def domestic_competition_id(self) -> str:
        return MLS_TM_COMPETITION_ID


def load_mls_clubs(path: Path | None = None) -> list[MlsClub]:
    yaml_path = path or CLUBS_YAML_PATH
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "clubs" not in raw:
        raise ValueError(f"Expected a top-level 'clubs' list in {yaml_path}")
    clubs: list[MlsClub] = []
    for row in raw["clubs"]:
        clubs.append(_club_from_mapping(row))
    if not clubs:
        raise ValueError(f"No clubs listed in {yaml_path}")
    return clubs


def mls_club_ids(path: Path | None = None) -> set[str]:
    return {club.tm_club_id for club in load_mls_clubs(path)}


def clubs_as_tm_rows(path: Path | None = None) -> list[dict[str, Any]]:
    """Rows matching TmClub field names for normalize_clubs."""
    return [
        {
            "club_id": club.tm_club_id,
            "name": club.name,
            "domestic_competition_id": club.domestic_competition_id,
        }
        for club in load_mls_clubs(path)
    ]


def _club_from_mapping(row: Any) -> MlsClub:
    if not isinstance(row, dict):
        raise TypeError(f"Club entry must be a mapping, got {type(row)!r}")
    return MlsClub(
        tm_club_id=str(row["tm_club_id"]).strip(),
        slug=str(row["slug"]).strip(),
        name=str(row["name"]).strip(),
    )
