"""Write a TransfermarktSource to hive-style Parquet under data/raw/tm."""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from ingest.tm.protocol import TransfermarktSource

logger = logging.getLogger(__name__)

DATASETS = ("players", "clubs", "transfers", "valuations")


def default_raw_root() -> Path:
    """Repo-root data/raw/tm, independent of the caller's cwd."""
    return Path(__file__).resolve().parents[3] / "data" / "raw" / "tm"


def default_snapshot_path() -> Path:
    """Repo-root data/external/transfermarkt-datasets.duckdb."""
    return (
        Path(__file__).resolve().parents[3]
        / "data"
        / "external"
        / "transfermarkt-datasets.duckdb"
    )


def write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def pull_transfermarkt(
    source: TransfermarktSource,
    *,
    raw_root: Path,
) -> dict[str, pl.DataFrame]:
    """Load the four normalized frames and write dataset=*/data.parquet."""
    frames = {
        "players": source.load_players(),
        "clubs": source.load_clubs(),
        "transfers": source.load_transfers(),
        "valuations": source.load_valuations(),
    }
    for name in DATASETS:
        path = raw_root / f"dataset={name}" / "data.parquet"
        write_parquet(frames[name], path)
        logger.info("Wrote %s (%s rows) -> %s", name, frames[name].height, path)
    return frames
