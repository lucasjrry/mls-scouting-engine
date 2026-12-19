"""Download and parse official MLS club roster profile PDFs."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from ingest.asa import write_parquet
from ingest.mls.parse import parse_roster_profile_pdf
from ingest.mls.registry import (
    box_pdf_url,
    default_roster_root,
    load_registry,
)
from ingest.mls.schemas import RosterProfileRow

logger = logging.getLogger(__name__)

DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*;q=0.8",
}

PROFILE_SCHEMA = {
    "competition_id": pl.Utf8,
    "as_of_date": pl.Date,
    "season": pl.Int64,
    "club_header": pl.Utf8,
    "asa_team_id": pl.Utf8,
    "player_name": pl.Utf8,
    "raw_designation": pl.Utf8,
    "roster_designation": pl.Utf8,
    "roster_slot": pl.Utf8,
    "pulled_at": pl.Datetime(time_zone="UTC"),
}


def pull_roster_profiles(
    *,
    raw_root: Path | None = None,
    registry_path: Path | None = None,
    use_cache: bool = True,
    pulled_at: datetime | None = None,
    client: httpx.Client | None = None,
) -> dict[str, int]:
    """Download each registered PDF, parse it, and write snapshot Parquet."""
    pulled = pulled_at or datetime.now(UTC)
    root = raw_root or default_roster_root()
    snapshots, clubs = load_registry(registry_path)
    owns_client = client is None
    http = client or httpx.Client(headers=DOWNLOAD_HEADERS, follow_redirects=True, timeout=90.0)
    counts = {"snapshots": 0, "rows": 0, "downloaded": 0}
    try:
        for snapshot in snapshots:
            pdf_path, downloaded = _download_snapshot(
                http,
                share_id=snapshot.box_share_id,
                announced_as_of=snapshot.announced_as_of.isoformat(),
                root=root,
                use_cache=use_cache,
            )
            if downloaded:
                counts["downloaded"] += 1
            rows = parse_roster_profile_pdf(pdf_path, clubs=clubs, pulled_at=pulled)
            as_of = rows[0].as_of_date
            if any(row.as_of_date != as_of for row in rows):
                raise ValueError(f"Mixed as-of dates in {pdf_path}")
            frame = _rows_to_frame(rows).unique(
                subset=[
                    "as_of_date",
                    "asa_team_id",
                    "player_name",
                    "raw_designation",
                    "roster_slot",
                ],
                keep="first",
            )
            out = root / f"as_of={as_of.isoformat()}" / "dataset=roster_profiles" / "data.parquet"
            write_parquet(frame, out)
            pdf_dest = root / f"as_of={as_of.isoformat()}" / pdf_path.name
            if pdf_path != pdf_dest:
                pdf_dest.parent.mkdir(parents=True, exist_ok=True)
                pdf_dest.write_bytes(pdf_path.read_bytes())
            counts["snapshots"] += 1
            counts["rows"] += frame.height
            logger.info(
                "Wrote roster profiles as_of=%s season=%s rows=%s -> %s",
                as_of.isoformat(),
                snapshot.season,
                frame.height,
                out,
            )
    finally:
        if owns_client:
            http.close()
    return counts


def _download_snapshot(
    client: httpx.Client,
    *,
    share_id: str,
    announced_as_of: str,
    root: Path,
    use_cache: bool,
) -> tuple[Path, bool]:
    cache_dir = root / "_pdf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{announced_as_of}.pdf"
    if use_cache and path.is_file() and path.stat().st_size > 0:
        logger.info("Using cached roster profile PDF %s", path)
        return path, False
    url = box_pdf_url(share_id)
    logger.info("Downloading roster profile PDF %s", url)
    response = client.get(url)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError(f"Roster profile download was not a PDF: {url}")
    path.write_bytes(response.content)
    return path, True


def _rows_to_frame(rows: list[RosterProfileRow]) -> pl.DataFrame:
    payload = [row.model_dump() for row in rows]
    return pl.DataFrame(payload, schema=PROFILE_SCHEMA)
