"""Load the roster-profile snapshot registry and club-header map."""

from __future__ import annotations

from pathlib import Path

import yaml

from ingest.mls.schemas import RosterSnapshot
from resolve.entity_matcher import repo_root


def default_snapshots_path() -> Path:
    return repo_root() / "pipeline" / "config" / "roster_profile_snapshots.yaml"


def default_roster_overrides_path() -> Path:
    return repo_root() / "pipeline" / "config" / "roster_overrides.yaml"


def default_roster_root() -> Path:
    return repo_root() / "data" / "raw" / "mls" / "roster_profiles"


def load_registry(path: Path | None = None) -> tuple[list[RosterSnapshot], dict[str, str]]:
    yaml_path = path or default_snapshots_path()
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    snapshots = [RosterSnapshot.model_validate(row) for row in raw.get("snapshots") or []]
    if not snapshots:
        raise ValueError(f"No roster-profile snapshots listed in {yaml_path}")
    clubs: dict[str, str] = {}
    for row in raw.get("clubs") or []:
        header = str(row["header"]).strip()
        clubs[header] = str(row["asa_team_id"])
        clubs[header.casefold()] = str(row["asa_team_id"])
    if not clubs:
        raise ValueError(f"No roster-profile clubs listed in {yaml_path}")
    return snapshots, clubs


def club_id_for_header(header: str, clubs: dict[str, str]) -> str:
    key = header.strip()
    if key in clubs:
        return clubs[key]
    folded = key.casefold()
    if folded in clubs:
        return clubs[folded]
    raise KeyError(f"No ASA team id for roster-profile club header {header!r}")


def box_pdf_url(share_id: str) -> str:
    return f"https://mlssoccer.box.com/shared/static/{share_id}.pdf"
