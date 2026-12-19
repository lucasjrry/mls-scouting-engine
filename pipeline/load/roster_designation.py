"""Fill salary roster_designation from matched MLS club roster profiles."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import polars as pl
import yaml

from ingest.mls.registry import default_roster_overrides_path
from resolve.entity_matcher import name_score, normalize_name

FUZZY_THRESHOLD = 90.0

AUDIT_SCHEMA = {
    "as_of_date": pl.Date,
    "season": pl.Int64,
    "asa_team_id": pl.Utf8,
    "club_header": pl.Utf8,
    "player_name": pl.Utf8,
    "raw_designation": pl.Utf8,
    "reason": pl.Utf8,
}


@dataclass(frozen=True)
class RosterOverride:
    asa_team_id: str
    player_name: str
    asa_player_id: str
    as_of_date: date | None = None


def default_roster_audit_path() -> Path:
    from resolve.entity_matcher import repo_root

    return repo_root() / "data" / "audit" / "unmatched_roster_profiles.parquet"


def load_roster_overrides(path: Path | None = None) -> list[RosterOverride]:
    yaml_path = path or default_roster_overrides_path()
    if not yaml_path.is_file():
        return []
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    overrides: list[RosterOverride] = []
    for row in raw.get("overrides") or []:
        as_of = row.get("as_of_date")
        overrides.append(
            RosterOverride(
                asa_team_id=str(row["asa_team_id"]),
                player_name=str(row["player_name"]),
                asa_player_id=str(row["asa_player_id"]),
                as_of_date=date.fromisoformat(str(as_of)) if as_of else None,
            )
        )
    return overrides


def fill_roster_designations(
    salaries: pl.DataFrame,
    players: pl.DataFrame,
    profiles: pl.DataFrame,
    *,
    overrides: list[RosterOverride] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach the as-of profile designation to each salary row.

    A missing profile frame leaves every designation unchanged. Matching stays
    inside one club and season, then the salary row takes the latest snapshot
    dated on or before its MLSPA release.
    """
    if salaries.is_empty():
        return salaries, pl.DataFrame(schema=AUDIT_SCHEMA)
    prepared = salaries.with_columns(pl.col("roster_designation").cast(pl.Utf8))
    if profiles.is_empty() or players.is_empty():
        return prepared, pl.DataFrame(schema=AUDIT_SCHEMA)

    matched, audit = match_profile_players(
        profiles,
        players,
        salaries,
        overrides=overrides or [],
    )
    filled = apply_as_of_designations(prepared, matched, profiles)
    return filled, audit


def match_profile_players(
    profiles: pl.DataFrame,
    players: pl.DataFrame,
    salaries: pl.DataFrame,
    *,
    overrides: list[RosterOverride],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    names = players.select(
        pl.col("asa_player_id").cast(pl.Utf8),
        pl.col("player_name").cast(pl.Utf8),
    ).unique(subset=["asa_player_id"], keep="last")
    candidates = (
        salaries.select(
            pl.col("asa_player_id").cast(pl.Utf8),
            pl.col("asa_team_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int64),
        )
        .unique()
        .join(names, on="asa_player_id", how="left")
    )
    override_lookup = {
        (item.asa_team_id, normalize_name(item.player_name), item.as_of_date): item.asa_player_id
        for item in overrides
    }
    matched_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    candidate_groups: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in candidates.iter_rows(named=True):
        key = (str(row["asa_team_id"]), int(row["season"]))
        candidate_groups.setdefault(key, []).append(row)

    for row in profiles.iter_rows(named=True):
        team_id = str(row["asa_team_id"])
        season = int(row["season"])
        as_of = _as_date(row["as_of_date"])
        profile_name = str(row["player_name"])
        override_id = override_lookup.get((team_id, normalize_name(profile_name), as_of))
        if override_id is None:
            override_id = override_lookup.get((team_id, normalize_name(profile_name), None))
        group = candidate_groups.get((team_id, season), [])
        asa_player_id, reason = _match_one(profile_name, group, override_id)
        payload = {
            "as_of_date": as_of,
            "season": season,
            "asa_team_id": team_id,
            "asa_player_id": asa_player_id,
            "player_name": profile_name,
            "raw_designation": row.get("raw_designation"),
            "roster_designation": row.get("roster_designation"),
            "club_header": row.get("club_header"),
        }
        if asa_player_id is None:
            audit_rows.append(
                {
                    "as_of_date": as_of,
                    "season": season,
                    "asa_team_id": team_id,
                    "club_header": row.get("club_header"),
                    "player_name": profile_name,
                    "raw_designation": row.get("raw_designation"),
                    "reason": reason,
                }
            )
            continue
        matched_rows.append(payload)

    matched = (
        pl.DataFrame(matched_rows)
        if matched_rows
        else pl.DataFrame(
            schema={
                "as_of_date": pl.Date,
                "season": pl.Int64,
                "asa_team_id": pl.Utf8,
                "asa_player_id": pl.Utf8,
                "player_name": pl.Utf8,
                "raw_designation": pl.Utf8,
                "roster_designation": pl.Utf8,
                "club_header": pl.Utf8,
            }
        )
    )
    audit = pl.DataFrame(audit_rows, schema=AUDIT_SCHEMA) if audit_rows else pl.DataFrame(schema=AUDIT_SCHEMA)
    return matched, audit


def apply_as_of_designations(
    salaries: pl.DataFrame,
    matched: pl.DataFrame,
    profiles: pl.DataFrame | None = None,
) -> pl.DataFrame:
    snapshot_source = profiles if profiles is not None and not profiles.is_empty() else matched
    if snapshot_source.is_empty():
        return salaries.with_columns(pl.lit(None).cast(pl.Utf8).alias("roster_designation"))

    snapshots = (
        snapshot_source.select("season", "as_of_date")
        .unique()
        .sort(["season", "as_of_date"])
    )
    snapshot_map: dict[int, list[date]] = {}
    for row in snapshots.iter_rows(named=True):
        as_of = _as_date(row["as_of_date"])
        if as_of is None:
            continue
        snapshot_map.setdefault(int(row["season"]), []).append(as_of)

    designation_lookup: dict[tuple[str, str, int, date | None], str | None] = {}
    if not matched.is_empty():
        for row in matched.iter_rows(named=True):
            key = (
                str(row["asa_player_id"]),
                str(row["asa_team_id"]),
                int(row["season"]),
                _as_date(row["as_of_date"]),
            )
            incoming = row.get("roster_designation")
            if key not in designation_lookup or (
                designation_lookup[key] is None and incoming is not None
            ):
                designation_lookup[key] = incoming

    designations: list[str | None] = []
    for row in salaries.iter_rows(named=True):
        season = int(row["season"])
        release = _as_date(row["mlspa_release"])
        chosen = _snapshot_on_or_before(snapshot_map.get(season, []), release)
        if chosen is None or row.get("asa_player_id") is None or row.get("asa_team_id") is None:
            designations.append(None)
            continue
        designations.append(
            designation_lookup.get(
                (str(row["asa_player_id"]), str(row["asa_team_id"]), season, chosen)
            )
        )
    return salaries.with_columns(pl.Series("roster_designation", designations, dtype=pl.Utf8))


def _match_one(
    profile_name: str,
    candidates: list[dict[str, object]],
    override_id: str | None,
) -> tuple[str | None, str]:
    if override_id:
        return override_id, "override"
    needle = normalize_name(profile_name)
    if not needle or not candidates:
        return None, "unmatched"
    exact = [
        row
        for row in candidates
        if normalize_name(str(row.get("player_name") or "")) == needle
    ]
    unique_exact = {str(row["asa_player_id"]) for row in exact}
    if len(unique_exact) == 1:
        return next(iter(unique_exact)), "exact"
    if len(unique_exact) > 1:
        return None, "ambiguous"

    scored: list[tuple[float, str]] = []
    for row in candidates:
        score = name_score(needle, normalize_name(str(row.get("player_name") or "")))
        if score >= FUZZY_THRESHOLD:
            scored.append((score, str(row["asa_player_id"])))
    if not scored:
        return None, "unmatched"
    scored.sort(reverse=True)
    best_score, best_id = scored[0]
    tied = {player_id for score, player_id in scored if score == best_score}
    if len(tied) > 1:
        return None, "ambiguous"
    return best_id, "fuzzy"


def _snapshot_on_or_before(snapshots: list[date], release: date | None) -> date | None:
    if release is None:
        return None
    eligible = [item for item in snapshots if item <= release]
    if not eligible:
        return None
    return max(eligible)


def _as_date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    return date.fromisoformat(text[:10])
