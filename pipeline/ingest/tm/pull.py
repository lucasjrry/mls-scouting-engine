"""Write a TransfermarktSource to hive-style Parquet under data/raw/tm.

The DuckDB snapshot and each scrape day have separate roots so a scrape
cannot replace historical Parquet. A later facts load unions them.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import polars as pl

from ingest.tm.protocol import TransfermarktSource

logger = logging.getLogger(__name__)

DATASETS = ("players", "clubs", "transfers", "valuations")


def default_raw_root() -> Path:
    """Repo-root data/raw/tm, independent of the caller's cwd."""
    return Path(__file__).resolve().parents[3] / "data" / "raw" / "tm"


def duckdb_raw_root() -> Path:
    """Historical snapshot Parquet. Scrapes must not write here."""
    return default_raw_root() / "source=duckdb"


def scrape_raw_root(as_of: date) -> Path:
    """One UTC scrape day. Another day does not replace this partition."""
    return default_raw_root() / "source=scrape" / f"as_of={as_of.isoformat()}"


def profile_raw_root(as_of: date, player_id: str) -> Path:
    """One player on one UTC scrape day. Another player does not replace this partition."""
    return scrape_raw_root(as_of) / f"profile={player_id}"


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
    datasets: tuple[str, ...] | None = None,
) -> dict[str, pl.DataFrame]:
    """Load normalized frames and write dataset=*/data.parquet.

    When ``datasets`` is set, only those Parquet files are written. Other
    on-disk datasets are left untouched (used by mode-scoped scrapes).
    """
    frames = {
        "players": source.load_players(),
        "clubs": source.load_clubs(),
        "transfers": source.load_transfers(),
        "valuations": source.load_valuations(),
    }
    to_write = DATASETS if datasets is None else datasets
    unknown = set(to_write) - set(DATASETS)
    if unknown:
        raise ValueError(f"Unknown Transfermarkt datasets: {sorted(unknown)}")
    for name in to_write:
        path = raw_root / f"dataset={name}" / "data.parquet"
        write_parquet(frames[name], path)
        logger.info("Wrote %s (%s rows) -> %s", name, frames[name].height, path)
    return frames
