"""Read raw Parquet into the frames entity resolution needs.

Transfermarkt facts stay on the DuckDB snapshot. The latest scrape squad is
appended only for player ids the snapshot does not already contain. Players
with an exact ASA name and birth date who were outside the MLS filter are
appended too, with their valuation history.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from ingest.tm.constants import SNAPSHOT_AS_OF
from ingest.tm.pull import default_snapshot_path
from resolve.entity_matcher import (
    Resolution,
    default_crosswalk_path,
    default_overrides_path,
    load_club_crosswalk,
    load_overrides,
    repo_root,
    resolve_players,
)
from resolve.snapshot_recover import recover_snapshot_players


@dataclass(frozen=True)
class WarehouseInputs:
    """Resolved identities plus the source frames the loader upserts."""

    resolution: Resolution
    asa_teams: pl.DataFrame
    tm_clubs: pl.DataFrame
    goals_added: pl.DataFrame
    xpass: pl.DataFrame
    salaries: pl.DataFrame
    transfers: pl.DataFrame
    valuations: pl.DataFrame
    crosswalk: dict[str, str | None]


def default_asa_root() -> Path:
    return repo_root() / "data" / "raw" / "asa"


def default_tm_root() -> Path:
    return repo_root() / "data" / "raw" / "tm" / "source=duckdb"


def default_scrape_root() -> Path:
    return repo_root() / "data" / "raw" / "tm" / "source=scrape"


def read_dataset(root: Path, dataset: str) -> pl.DataFrame:
    """Concatenate every parquet file under `dataset=<name>`."""
    if not root.exists():
        return pl.DataFrame()
    paths = sorted(
        path
        for path in root.glob(f"**/dataset={dataset}/**/*.parquet")
        if path.is_file()
    )
    if not paths:
        return pl.DataFrame()
    frames = [pl.read_parquet(path) for path in paths]
    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames, how="diagonal_relaxed")


def require_dataset(root: Path, dataset: str) -> pl.DataFrame:
    """Read a dataset and fail when the partition was never written."""
    frame = read_dataset(root, dataset)
    if frame.is_empty() and not any(root.glob(f"**/dataset={dataset}/**/*.parquet")):
        raise FileNotFoundError(f"No {dataset} parquet under {root}")
    return frame


def read_latest_scrape_players(scrape_root: Path | None) -> pl.DataFrame:
    """Latest `as_of` squad. Missing scrape output is an empty frame."""
    if scrape_root is None or not scrape_root.is_dir():
        return pl.DataFrame()
    days = sorted(path for path in scrape_root.glob("as_of=*") if path.is_dir())
    if not days:
        return pl.DataFrame()
    path = days[-1] / "dataset=players" / "data.parquet"
    if not path.is_file():
        return pl.DataFrame()
    return pl.read_parquet(path)


def combine_tm_players(primary: pl.DataFrame, extra: pl.DataFrame) -> pl.DataFrame:
    """Keep snapshot rows and append scrape ids the snapshot does not have."""
    if extra.is_empty() or "tm_player_id" not in extra.columns:
        return primary
    if primary.is_empty() or "tm_player_id" not in primary.columns:
        return extra
    existing = set(primary["tm_player_id"].to_list())
    fresh = extra.filter(~pl.col("tm_player_id").is_in(list(existing)))
    if fresh.is_empty():
        return primary
    return pl.concat([primary, fresh], how="diagonal_relaxed")


def minutes_by_player(goals_added: pl.DataFrame) -> pl.DataFrame:
    """Total MLS minutes per ASA player across clubs."""
    if goals_added.is_empty() or "asa_player_id" not in goals_added.columns:
        return pl.DataFrame(schema={"asa_player_id": pl.Utf8, "minutes": pl.Int64})
    return goals_added.group_by("asa_player_id").agg(pl.col("minutes").sum().alias("minutes"))


def asa_stints(goals_added: pl.DataFrame, salaries: pl.DataFrame) -> pl.DataFrame:
    """Player-club-season rows used for the tenure guard."""
    frames: list[pl.DataFrame] = []
    for frame in (goals_added, salaries):
        if frame.is_empty():
            continue
        needed = {"asa_player_id", "season", "asa_team_id"}
        if not needed.issubset(frame.columns):
            continue
        frames.append(frame.select("asa_player_id", "season", "asa_team_id"))
    if not frames:
        return pl.DataFrame(
            schema={
                "asa_player_id": pl.Utf8,
                "season": pl.Int64,
                "asa_team_id": pl.Utf8,
            }
        )
    return pl.concat(frames, how="diagonal_relaxed").unique()


def load_inputs(
    *,
    asa_root: Path | None = None,
    tm_root: Path | None = None,
    scrape_root: Path | None = None,
    overrides_path: Path | None = None,
    crosswalk_path: Path | None = None,
    snapshot_date: date = SNAPSHOT_AS_OF,
    snapshot_path: Path | None = None,
    include_scrape_players: bool = True,
) -> WarehouseInputs:
    """Resolve identities from the raw roots and return the frames to load."""
    asa_root = asa_root or default_asa_root()
    tm_root = tm_root or default_tm_root()
    overrides_path = overrides_path or default_overrides_path()
    crosswalk_path = crosswalk_path or default_crosswalk_path()
    if include_scrape_players and scrape_root is None:
        scrape_root = default_scrape_root()

    asa_players = require_dataset(asa_root, "players")
    asa_teams = require_dataset(asa_root, "teams")
    tm_players = require_dataset(tm_root, "players")
    tm_clubs = read_dataset(tm_root, "clubs")
    goals_added = read_dataset(asa_root, "player_goals_added")
    xpass = read_dataset(asa_root, "player_xpass")
    salaries = read_dataset(asa_root, "salaries")
    transfers = read_dataset(tm_root, "transfers")
    valuations = read_dataset(tm_root, "valuations")

    if include_scrape_players:
        tm_players = combine_tm_players(tm_players, read_latest_scrape_players(scrape_root))

    existing_ids: set[str] = set()
    if "tm_player_id" in tm_players.columns:
        existing_ids = {
            str(player_id) for player_id in tm_players["tm_player_id"].drop_nulls().to_list()
        }
    recovered_players, recovered_values = recover_snapshot_players(
        asa_players,
        existing_ids,
        snapshot_path or default_snapshot_path(),
        pulled_at=datetime.now(UTC),
    )
    tm_players = combine_tm_players(tm_players, recovered_players)
    if not recovered_values.is_empty():
        valuations = (
            recovered_values
            if valuations.is_empty()
            else pl.concat([valuations, recovered_values], how="diagonal_relaxed")
        )

    crosswalk = load_club_crosswalk(crosswalk_path)
    resolution = resolve_players(
        asa_players,
        tm_players,
        overrides=load_overrides(overrides_path),
        minutes=minutes_by_player(goals_added),
        asa_stints=asa_stints(goals_added, salaries),
        transfers=transfers,
        club_crosswalk=crosswalk,
        snapshot_date=snapshot_date,
    )
    return WarehouseInputs(
        resolution=resolution,
        asa_teams=asa_teams,
        tm_clubs=tm_clubs,
        goals_added=goals_added,
        xpass=xpass,
        salaries=salaries,
        transfers=transfers,
        valuations=valuations,
        crosswalk=crosswalk,
    )
