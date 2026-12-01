"""Pull ASA v1 datasets through itscalledsoccer into raw Parquet."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from itscalledsoccer import AmericanSoccerAnalysis

from ingest.normalize import (
    normalize_goals_added,
    normalize_players,
    normalize_salaries,
    normalize_teams,
    normalize_xpass,
)

logger = logging.getLogger(__name__)

DEFAULT_COMPETITIONS = ("mls", "mlsnp")
SALARY_COMPETITIONS = frozenset({"mls"})
REGULAR_SEASON_STAGE = "Regular Season"


def default_raw_root() -> Path:
    """Repo-root data/raw/asa, independent of the caller's cwd."""
    return Path(__file__).resolve().parents[2] / "data" / "raw" / "asa"


def write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def _season_kwargs(season: int, stage_name: str | None) -> dict:
    kwargs: dict = {
        "season_name": str(season),
        "split_by_teams": True,
        "split_by_seasons": True,
    }
    if stage_name is not None:
        kwargs["stage_name"] = stage_name
    return kwargs


def pull_reference(
    client: AmericanSoccerAnalysis,
    *,
    competition_id: str,
    raw_root: Path,
    pulled_at: datetime,
) -> None:
    players = client.get_players(leagues=competition_id)
    teams = client.get_teams(leagues=competition_id)

    players_out = normalize_players(
        players if isinstance(players, pl.DataFrame) else pl.DataFrame(),
        competition_id=competition_id,
        pulled_at=pulled_at,
    )
    teams_out = normalize_teams(
        teams if isinstance(teams, pl.DataFrame) else pl.DataFrame(),
        competition_id=competition_id,
        pulled_at=pulled_at,
    )

    write_parquet(
        players_out,
        raw_root / f"competition_id={competition_id}" / "dataset=players" / "data.parquet",
    )
    write_parquet(
        teams_out,
        raw_root / f"competition_id={competition_id}" / "dataset=teams" / "data.parquet",
    )
    logger.info(
        "Wrote %s players (%s rows) and teams (%s rows)",
        competition_id,
        players_out.height,
        teams_out.height,
    )


def pull_goals_added_season(
    client: AmericanSoccerAnalysis,
    *,
    competition_id: str,
    season: int,
    stage_name: str | None,
    raw_root: Path,
    pulled_at: datetime,
) -> int:
    kwargs = _season_kwargs(season, stage_name)
    outfield = client.get_player_goals_added(leagues=competition_id, **kwargs)
    keepers = client.get_goalkeeper_goals_added(leagues=competition_id, **kwargs)

    outfield_frame = outfield if isinstance(outfield, pl.DataFrame) else pl.DataFrame()
    keeper_frame = keepers if isinstance(keepers, pl.DataFrame) else pl.DataFrame()

    outfield_norm = normalize_goals_added(
        outfield_frame,
        competition_id=competition_id,
        entity="player",
        stage_name=stage_name,
        pulled_at=pulled_at,
    )
    keeper_norm = normalize_goals_added(
        keeper_frame,
        competition_id=competition_id,
        entity="goalkeeper",
        stage_name=stage_name,
        pulled_at=pulled_at,
    )

    if outfield_norm.is_empty() and keeper_norm.is_empty():
        logger.info(
            "Skipping empty goals-added for %s season %s",
            competition_id,
            season,
        )
        return 0

    frames = [frame for frame in (outfield_norm, keeper_norm) if not frame.is_empty()]
    combined = pl.concat(frames, how="diagonal_relaxed")
    path = (
        raw_root
        / f"competition_id={competition_id}"
        / "dataset=player_goals_added"
        / f"season={season}"
        / "data.parquet"
    )
    write_parquet(combined, path)
    logger.info(
        "Wrote goals-added %s %s (%s rows) -> %s",
        competition_id,
        season,
        combined.height,
        path,
    )
    return combined.height


def pull_xpass_season(
    client: AmericanSoccerAnalysis,
    *,
    competition_id: str,
    season: int,
    stage_name: str | None,
    raw_root: Path,
    pulled_at: datetime,
) -> int:
    kwargs = _season_kwargs(season, stage_name)
    frame = client.get_player_xpass(leagues=competition_id, **kwargs)
    source = frame if isinstance(frame, pl.DataFrame) else pl.DataFrame()
    if source.is_empty():
        logger.info("Skipping empty xpass for %s season %s", competition_id, season)
        return 0

    normalized = normalize_xpass(
        source,
        competition_id=competition_id,
        stage_name=stage_name,
        pulled_at=pulled_at,
    )
    if normalized.is_empty():
        logger.info("Skipping empty xpass for %s season %s", competition_id, season)
        return 0

    path = (
        raw_root
        / f"competition_id={competition_id}"
        / "dataset=player_xpass"
        / f"season={season}"
        / "data.parquet"
    )
    write_parquet(normalized, path)
    logger.info(
        "Wrote xpass %s %s (%s rows) -> %s",
        competition_id,
        season,
        normalized.height,
        path,
    )
    return normalized.height


def pull_salaries_season(
    client: AmericanSoccerAnalysis,
    *,
    competition_id: str,
    season: int,
    raw_root: Path,
    pulled_at: datetime,
) -> int:
    if competition_id not in SALARY_COMPETITIONS:
        logger.info("Skipping salaries for %s (MLS only)", competition_id)
        return 0

    frame = client.get_player_salaries(
        leagues=competition_id,
        season_name=str(season),
    )
    source = frame if isinstance(frame, pl.DataFrame) else pl.DataFrame()
    if source.is_empty():
        logger.info("Skipping empty salaries for %s season %s", competition_id, season)
        return 0

    normalized = normalize_salaries(
        source,
        competition_id=competition_id,
        pulled_at=pulled_at,
    )
    if normalized.is_empty():
        logger.info("Skipping empty salaries for %s season %s", competition_id, season)
        return 0

    path = (
        raw_root
        / f"competition_id={competition_id}"
        / "dataset=salaries"
        / f"season={season}"
        / "data.parquet"
    )
    write_parquet(normalized, path)
    logger.info(
        "Wrote salaries %s %s (%s rows) -> %s",
        competition_id,
        season,
        normalized.height,
        path,
    )
    return normalized.height


def pull_asa(
    *,
    competitions: list[str] | tuple[str, ...] = DEFAULT_COMPETITIONS,
    season_start: int = 2018,
    season_end: int = 2026,
    stage: str = "regular",
    raw_root: Path | None = None,
    client: AmericanSoccerAnalysis | None = None,
) -> dict[str, int]:
    """Pull reference and seasonal ASA datasets into data/raw/asa.

    stage:
      - \"regular\": filter with stage_name=Regular Season
      - \"all\": omit stage_name so cup and playoff minutes remain
    """
    root = raw_root or default_raw_root()
    asa = client or AmericanSoccerAnalysis()
    pulled_at = datetime.now(UTC)
    stage_name = None if stage == "all" else REGULAR_SEASON_STAGE
    seasons = range(season_start, season_end + 1)
    counts = {
        "players": 0,
        "teams": 0,
        "goals_added": 0,
        "xpass": 0,
        "salaries": 0,
    }

    for competition_id in competitions:
        pull_reference(
            asa,
            competition_id=competition_id,
            raw_root=root,
            pulled_at=pulled_at,
        )
        counts["players"] += 1
        counts["teams"] += 1

        for season in seasons:
            counts["goals_added"] += pull_goals_added_season(
                asa,
                competition_id=competition_id,
                season=season,
                stage_name=stage_name,
                raw_root=root,
                pulled_at=pulled_at,
            )
            counts["xpass"] += pull_xpass_season(
                asa,
                competition_id=competition_id,
                season=season,
                stage_name=stage_name,
                raw_root=root,
                pulled_at=pulled_at,
            )
            counts["salaries"] += pull_salaries_season(
                asa,
                competition_id=competition_id,
                season=season,
                raw_root=root,
                pulled_at=pulled_at,
            )

    return counts
