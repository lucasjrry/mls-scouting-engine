"""Read raw Parquet into the frames entity resolution needs.

Transfermarkt player identity stays on the DuckDB snapshot. The latest scrape
day that actually wrote a squad is appended only for player ids the snapshot
does not already contain. A later transfers-only or profile-only day does not
hide that squad.
Transfer rows also append every scrape day, including profile partitions. A
profile row fills a transfer key the snapshot and earlier scrape days do not
already have, so a historical fee and contract stay on the earlier row. A
1 July scrape stand-in is dropped when the same clubs have a real date. Profile
player rows are appended the same way as a scrape-only squad id. The latest
squad-page valuation panel and profile valuations are unioned onto the snapshot
history. Players with an exact ASA name and birth date who were outside the MLS
filter are appended too, with their valuation history.
Roster-profile designations are matched onto salary rows after the ASA extract
is read. ASA salary Parquet stays null.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from ingest.mls.registry import default_roster_root
from ingest.tm.constants import CONTRACT_SOURCE_PROFILE, CONTRACT_SOURCE_SCRAPE, SNAPSHOT_AS_OF
from ingest.tm.pull import default_snapshot_path
from load.roster_designation import fill_roster_designations, load_roster_overrides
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
    replaced_transfer_proxies: pl.DataFrame
    valuations: pl.DataFrame
    profiles: pl.DataFrame
    roster_audit: pl.DataFrame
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


_MOVE_KEYS = ("tm_player_id", "from_tm_club_id", "to_tm_club_id")
_TRANSFER_KEY = ("tm_player_id", "transfer_date", "from_tm_club_id", "to_tm_club_id")
_PROXY_KEY_SCHEMA: dict[str, pl.DataType] = {
    "tm_player_id": pl.Utf8,
    "transfer_date": pl.Date,
    "from_tm_club_id": pl.Utf8,
    "to_tm_club_id": pl.Utf8,
}


def empty_replaced_transfer_proxies() -> pl.DataFrame:
    """Key rows removed because a real date replaced a 1 July scrape stand-in."""
    return pl.DataFrame(schema=_PROXY_KEY_SCHEMA)


def read_scrape_transfers(scrape_root: Path | None) -> pl.DataFrame:
    """Scrape transfer days, oldest first. A missing root is an empty frame."""
    if scrape_root is None or not scrape_root.is_dir():
        return pl.DataFrame()
    days = sorted(path for path in scrape_root.glob("as_of=*") if path.is_dir())
    frames: list[pl.DataFrame] = []
    for day in days:
        frame = read_dataset(day, "transfers")
        if not frame.is_empty():
            frames.append(frame)
    if not frames:
        return pl.DataFrame()
    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames, how="diagonal_relaxed")


def drop_july1_transfer_proxies(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Drop a scrape 1 July row when the same clubs have another real date.

    A snapshot row dated 1 July stays. Two real dates stay. The second frame
    is the dropped proxy key.
    """
    empty = empty_replaced_transfer_proxies()
    needed = {
        "tm_player_id",
        "transfer_date",
        "from_tm_club_id",
        "to_tm_club_id",
        "contract_source",
    }
    if frame.is_empty() or not needed.issubset(frame.columns):
        return frame, empty

    indexed = frame.with_row_index("_row")
    norm = indexed.with_columns(
        pl.col("tm_player_id").cast(pl.Utf8),
        pl.col("from_tm_club_id").cast(pl.Utf8),
        pl.col("to_tm_club_id").cast(pl.Utf8),
    )
    is_proxy = (
        (pl.col("contract_source") == CONTRACT_SOURCE_SCRAPE)
        & pl.col("transfer_date").is_not_null()
        & (pl.col("transfer_date").dt.month() == 7)
        & (pl.col("transfer_date").dt.day() == 1)
    )
    proxies = norm.filter(is_proxy)
    if proxies.is_empty():
        return frame, empty
    others = norm.filter(~is_proxy & pl.col("transfer_date").is_not_null()).select(
        *_MOVE_KEYS,
        pl.col("transfer_date").alias("_other_date"),
    )
    if others.is_empty():
        return frame, empty
    matched = proxies.join(others, on=list(_MOVE_KEYS), how="inner").filter(
        pl.col("transfer_date") != pl.col("_other_date")
    )
    if matched.is_empty():
        return frame, empty
    indexed = _copy_proxy_fee(indexed, norm, matched)
    drop_rows = matched["_row"].unique().to_list()
    dropped = (
        norm.filter(pl.col("_row").is_in(drop_rows))
        .select("tm_player_id", "transfer_date", "from_tm_club_id", "to_tm_club_id")
        .unique()
        .with_columns(pl.col("transfer_date").cast(pl.Date))
    )
    kept = indexed.filter(~pl.col("_row").is_in(drop_rows)).drop("_row")
    return kept, dropped


def _copy_proxy_fee(
    indexed: pl.DataFrame,
    norm: pl.DataFrame,
    matched: pl.DataFrame,
) -> pl.DataFrame:
    """Keep a 1 July fee when the one real date for those clubs has none."""
    if "fee_eur" not in norm.columns:
        return indexed
    fee_kind = (
        pl.col("fee_kind")
        if "fee_kind" in matched.columns
        else pl.lit(None).cast(pl.Utf8)
    )
    donors = (
        matched.filter(pl.col("fee_eur").is_not_null())
        .group_by(list(_MOVE_KEYS))
        .agg(
            pl.col("_other_date").n_unique().alias("_n_dates"),
            pl.col("fee_eur").drop_nulls().first().alias("_fee"),
            fee_kind.drop_nulls().first().alias("_kind"),
        )
        .filter(pl.col("_n_dates") == 1)
    )
    if donors.is_empty():
        return indexed
    other_rows = (
        norm.join(donors.select(list(_MOVE_KEYS) + ["_fee", "_kind"]), on=list(_MOVE_KEYS), how="inner")
        .filter(pl.col("fee_eur").is_null())
        .select("_row", "_fee", "_kind")
        .unique(subset=["_row"])
    )
    if other_rows.is_empty():
        return indexed
    filled = indexed.join(other_rows, on="_row", how="left")
    took_fee = pl.col("fee_eur").is_null() & pl.col("_fee").is_not_null()
    return filled.with_columns(
        pl.coalesce(pl.col("fee_eur"), pl.col("_fee")).alias("fee_eur"),
        pl.when(took_fee).then(pl.col("_kind")).otherwise(pl.col("fee_kind")).alias("fee_kind"),
    ).drop("_fee", "_kind")


def drop_profile_rows_already_keyed(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the earlier row when a profile scrape repeats that transfer key.

    Profile history re-reads a player's whole career. Those rows do not carry
    the snapshot fee kind or the contract at the move, so they must not replace
    a snapshot or earlier scrape row. A profile date the log does not have stays.
    """
    needed = {*_TRANSFER_KEY, "contract_source"}
    if frame.is_empty() or not needed.issubset(frame.columns):
        return frame
    indexed = frame.with_row_index("_row").with_columns(
        pl.col("tm_player_id").cast(pl.Utf8),
        pl.col("from_tm_club_id").cast(pl.Utf8),
        pl.col("to_tm_club_id").cast(pl.Utf8),
        pl.col("transfer_date").cast(pl.Date, strict=False),
    )
    profile = indexed.filter(pl.col("contract_source") == CONTRACT_SOURCE_PROFILE)
    earlier = indexed.filter(pl.col("contract_source") != CONTRACT_SOURCE_PROFILE)
    if profile.is_empty() or earlier.is_empty():
        return frame
    collisions = profile.join(
        earlier.select(list(_TRANSFER_KEY)).unique(),
        on=list(_TRANSFER_KEY),
        how="inner",
    )
    if collisions.is_empty():
        return frame
    drop_rows = collisions["_row"].unique().to_list()
    return indexed.filter(~pl.col("_row").is_in(drop_rows)).drop("_row")


def combine_transfer_facts(
    snapshot: pl.DataFrame,
    scrape: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Snapshot rows first, then scrape days. Later scrape rows win on the full key.

    A profile row is kept only when that key is still missing. A 1 July scrape
    stand-in is then dropped when the same clubs have another date.
    """
    if scrape.is_empty():
        frame = snapshot
    elif snapshot.is_empty():
        frame = scrape
    else:
        frame = pl.concat([snapshot, scrape], how="diagonal_relaxed")
    return drop_july1_transfer_proxies(drop_profile_rows_already_keyed(frame))


def read_latest_scrape_dataset(scrape_root: Path | None, dataset: str) -> pl.DataFrame:
    """Latest scrape day that wrote `dataset`. A later day without it is skipped."""
    if scrape_root is None or not scrape_root.is_dir():
        return pl.DataFrame()
    days = sorted(path for path in scrape_root.glob("as_of=*") if path.is_dir())
    for day in reversed(days):
        path = day / f"dataset={dataset}" / "data.parquet"
        if path.is_file():
            return pl.read_parquet(path)
    return pl.DataFrame()


def read_latest_scrape_players(scrape_root: Path | None) -> pl.DataFrame:
    """Latest squad scrape. Missing scrape output is an empty frame."""
    return read_latest_scrape_dataset(scrape_root, "players")


def read_latest_scrape_valuations(scrape_root: Path | None) -> pl.DataFrame:
    """Latest squad-page valuation panel. Missing scrape output is an empty frame."""
    return read_latest_scrape_dataset(scrape_root, "valuations")


def read_profile_dataset(scrape_root: Path | None, dataset: str) -> pl.DataFrame:
    """Every profile partition under each scrape day. A missing root is empty."""
    if scrape_root is None or not scrape_root.is_dir():
        return pl.DataFrame()
    frames: list[pl.DataFrame] = []
    for day in sorted(path for path in scrape_root.glob("as_of=*") if path.is_dir()):
        for profile in sorted(path for path in day.glob("profile=*") if path.is_dir()):
            frame = read_dataset(profile, dataset)
            if not frame.is_empty():
                frames.append(frame)
    if not frames:
        return pl.DataFrame()
    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames, how="diagonal_relaxed")


def combine_valuations(*frames: pl.DataFrame) -> pl.DataFrame:
    """Concatenate valuation panels in the order they should win on a later dedupe."""
    present = [frame for frame in frames if not frame.is_empty()]
    if not present:
        return frames[0] if frames else pl.DataFrame()
    if len(present) == 1:
        return present[0]
    return pl.concat(present, how="diagonal_relaxed")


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
    roster_root: Path | None = None,
    roster_overrides_path: Path | None = None,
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
    snapshot_transfers = read_dataset(tm_root, "transfers")
    valuations = read_dataset(tm_root, "valuations")

    if include_scrape_players:
        tm_players = combine_tm_players(tm_players, read_latest_scrape_players(scrape_root))
        tm_players = combine_tm_players(
            tm_players,
            read_profile_dataset(scrape_root, "players"),
        )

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
        transfers=snapshot_transfers,
        club_crosswalk=crosswalk,
        snapshot_date=snapshot_date,
    )
    transfer_root = scrape_root if scrape_root is not None else default_scrape_root()
    transfers, replaced_transfer_proxies = combine_transfer_facts(
        snapshot_transfers,
        read_scrape_transfers(transfer_root),
    )
    profile_root = scrape_root if scrape_root is not None else default_scrape_root()
    valuations = combine_valuations(
        valuations,
        read_latest_scrape_valuations(profile_root),
        read_profile_dataset(profile_root, "valuations"),
    )
    profiles = read_profile_dataset(profile_root, "players")
    roster_profiles = read_dataset(roster_root or default_roster_root(), "roster_profiles")
    salaries, roster_audit = fill_roster_designations(
        salaries,
        asa_players,
        roster_profiles,
        overrides=load_roster_overrides(roster_overrides_path),
    )
    return WarehouseInputs(
        resolution=resolution,
        asa_teams=asa_teams,
        tm_clubs=tm_clubs,
        goals_added=goals_added,
        xpass=xpass,
        salaries=salaries,
        transfers=transfers,
        replaced_transfer_proxies=replaced_transfer_proxies,
        valuations=valuations,
        profiles=profiles,
        roster_audit=roster_audit,
        crosswalk=crosswalk,
    )
