"""CLI entrypoint for ASA, Transfermarkt, and MLS roster-profile Parquet pulls."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from ingest.asa import DEFAULT_COMPETITIONS, pull_asa
from ingest.asa import default_raw_root as asa_raw_root
from ingest.mls.pull import pull_roster_profiles
from ingest.mls.registry import default_roster_root
from ingest.tm.audit import audit_frames, format_audit
from ingest.tm.client import CachedHtmlClient, TransportMode, default_raw_cache_dir
from ingest.tm.constants import ScrapeMode
from ingest.tm.duckdb import DuckDBTransfermarktSource
from ingest.tm.http_cache import HtmlCache
from ingest.tm.pull import (
    default_snapshot_path,
    duckdb_raw_root,
    profile_raw_root,
    pull_transfermarkt,
    scrape_raw_root,
)
from ingest.tm.scrape import ScrapedTransfermarktSource, default_season


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ingest",
        description="Pull ASA, Transfermarkt, and MLS roster-profile extracts into raw Parquet.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pull = subparsers.add_parser("pull", help="Pull ASA datasets to data/raw/asa")
    pull.add_argument(
        "--competitions",
        nargs="+",
        default=list(DEFAULT_COMPETITIONS),
        help="ASA league codes (default: mls mlsnp)",
    )
    pull.add_argument("--season-start", type=int, default=2018)
    pull.add_argument("--season-end", type=int, default=2026)
    pull.add_argument(
        "--stage",
        choices=("regular", "all"),
        default="regular",
        help="regular = Regular Season only; all = every stage",
    )
    pull.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="Override output root (default: <repo>/data/raw/asa)",
    )
    pull.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable INFO logging",
    )

    tm = subparsers.add_parser("tm", help="Transfermarkt ingest")
    tm_sub = tm.add_subparsers(dest="tm_command", required=True)

    tm_pull = tm_sub.add_parser(
        "pull",
        help="Read the DuckDB snapshot and write data/raw/tm/source=duckdb",
    )
    tm_pull.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Path to transfermarkt-datasets.duckdb (default: data/external/...)",
    )
    tm_pull.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="Override output root (default: <repo>/data/raw/tm/source=duckdb)",
    )
    tm_pull.add_argument(
        "--audit",
        action="store_true",
        help="Print row counts, missing fees, and MLS club coverage after the write",
    )
    tm_pull.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable INFO logging",
    )

    tm_scrape = tm_sub.add_parser(
        "scrape",
        help="Scrape post-July 2026 MLS windows into data/raw/tm/source=scrape/as_of=<date>",
    )
    tm_scrape.add_argument(
        "--mode",
        choices=("transfers", "valuations", "latest", "profile"),
        required=True,
        help=(
            "transfers = MLS season In/Out tables; "
            "latest = detailed MLS latest-transfers page, then a profile pull "
            "for each player on that transfer table; "
            "valuations = ~30 club squad pages; "
            "profile = one player's transfer history and profile page"
        ),
    )
    tm_scrape.add_argument(
        "--player-id",
        default=None,
        help="Transfermarkt player id. Required with --mode profile.",
    )
    tm_scrape.add_argument(
        "--season",
        type=int,
        default=None,
        help=(
            "Transfermarkt saison_id. transfers default: UTC year. "
            "valuations default: UTC year-1 (MLS kader UI year = saison_id+1; "
            "UI 2026 → --season 2025)."
        ),
    )
    tm_scrape.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help=(
            "Override output root "
            "(default: <repo>/data/raw/tm/source=scrape/as_of=<UTC date>)"
        ),
    )
    tm_scrape.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="HTML cache root (default: data/raw/tm/html_cache)",
    )
    tm_scrape.add_argument(
        "--transport",
        choices=("auto", "httpx", "playwright"),
        default="playwright",
        help=(
            "Fetch transport (default: playwright = warm browser session). "
            "auto = httpx then Playwright on block; httpx = no browser."
        ),
    )
    tm_scrape.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore existing HTML cache entries (still rewrite cache after fetch)",
    )
    tm_scrape.add_argument(
        "--cache-only",
        action="store_true",
        help="Fail on cache miss; never hit the network",
    )
    tm_scrape.add_argument(
        "--headed",
        action="store_true",
        help="Show the Playwright browser window (helps solve AWS WAF interactively)",
    )
    tm_scrape.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Per-request timeout seconds for httpx/Playwright (default: 90)",
    )
    tm_scrape.add_argument(
        "--audit",
        action="store_true",
        help="Print row counts after the write",
    )
    tm_scrape.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable INFO logging",
    )

    mls = subparsers.add_parser("mls", help="MLS ingest")
    mls_sub = mls.add_subparsers(dest="mls_command", required=True)
    mls_profiles = mls_sub.add_parser(
        "profiles",
        help="Download official MLS club roster profile PDFs and write raw Parquet",
    )
    mls_profiles.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="Override output root (default: <repo>/data/raw/mls/roster_profiles)",
    )
    mls_profiles.add_argument(
        "--no-cache",
        action="store_true",
        help="Redownload PDFs even when a cached copy exists",
    )
    mls_profiles.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable INFO logging",
    )
    return parser


def _pull_roster_profiles(args: argparse.Namespace) -> int:
    raw_root = args.raw_root or default_roster_root()
    counts = pull_roster_profiles(
        raw_root=raw_root,
        use_cache=not args.no_cache,
    )
    print(
        "MLS roster profiles complete "
        f"(snapshots={counts['snapshots']}, "
        f"rows={counts['rows']}, "
        f"downloaded={counts['downloaded']}, "
        f"raw_root={raw_root})"
    )
    return 0


def _pull_asa(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.season_start > args.season_end:
        parser.error("--season-start must be <= --season-end")
    raw_root = args.raw_root or asa_raw_root()
    counts = pull_asa(
        competitions=args.competitions,
        season_start=args.season_start,
        season_end=args.season_end,
        stage=args.stage,
        raw_root=raw_root,
    )
    print(
        "ASA pull complete "
        f"(goals_added_rows={counts['goals_added']}, "
        f"xpass_rows={counts['xpass']}, "
        f"salary_rows={counts['salaries']}, "
        f"raw_root={raw_root})"
    )
    return 0


def _pull_transfermarkt(args: argparse.Namespace) -> int:
    snapshot = args.snapshot or default_snapshot_path()
    raw_root = args.raw_root or duckdb_raw_root()
    if not snapshot.is_file():
        print(f"Snapshot not found: {snapshot}", file=sys.stderr)
        return 1
    frames = pull_transfermarkt(
        DuckDBTransfermarktSource(snapshot),
        raw_root=raw_root,
    )
    print(
        "Transfermarkt pull complete "
        f"(players={frames['players'].height}, "
        f"clubs={frames['clubs'].height}, "
        f"transfers={frames['transfers'].height}, "
        f"valuations={frames['valuations'].height}, "
        f"raw_root={raw_root})"
    )
    if args.audit:
        print(format_audit(audit_frames(frames)))
    return 0


def _scrape_transfermarkt(args: argparse.Namespace) -> int:
    if args.no_cache and args.cache_only:
        print("Cannot combine --no-cache and --cache-only", file=sys.stderr)
        return 2

    mode: ScrapeMode = args.mode
    if mode == "profile" and not args.player_id:
        print("--mode profile requires --player-id", file=sys.stderr)
        return 2
    if mode != "profile" and args.player_id:
        print("--player-id is only valid with --mode profile", file=sys.stderr)
        return 2
    season = args.season if args.season is not None else default_season(mode)
    pulled_at = datetime.now(UTC)
    day_root = args.raw_root or scrape_raw_root(pulled_at.date())
    if mode == "profile":
        raw_root = args.raw_root or profile_raw_root(pulled_at.date(), str(args.player_id))
    else:
        raw_root = day_root
    cache_dir = args.cache_dir or default_raw_cache_dir()
    transport: TransportMode = args.transport

    cache = HtmlCache(cache_dir, as_of=pulled_at.date())
    client = CachedHtmlClient(
        cache,
        transport=transport,
        use_cache=not args.no_cache,
        cache_only=args.cache_only,
        timeout_seconds=args.timeout,
        headed=args.headed,
    )
    profile_count = 0
    try:
        source = ScrapedTransfermarktSource(
            client,
            mode=mode,
            season=season,
            pulled_at=pulled_at,
            player_id=str(args.player_id) if args.player_id else None,
        )
        frames = pull_transfermarkt(
            source,
            raw_root=raw_root,
            datasets=source.datasets_for_mode(),
        )
        if mode == "latest":
            profile_count = _pull_latest_profiles(
                client,
                player_ids=source.latest_player_ids(),
                day_root=day_root,
                pulled_at=pulled_at,
                clubs_path=source.clubs_path,
            )
    finally:
        client.close()
    written = ",".join(source.datasets_for_mode())
    extra = f", profiles={profile_count}" if mode == "latest" else ""
    print(
        "Transfermarkt scrape complete "
        f"(mode={mode}, season={season}, written={written}{extra}, "
        f"players={frames['players'].height}, "
        f"clubs={frames['clubs'].height}, "
        f"transfers={frames['transfers'].height}, "
        f"valuations={frames['valuations'].height}, "
        f"raw_root={raw_root})"
    )
    if args.audit:
        print(format_audit(audit_frames(frames)))
    return 0


def _pull_latest_profiles(
    client: CachedHtmlClient,
    *,
    player_ids: list[str],
    day_root: Path,
    pulled_at: datetime,
    clubs_path: Path,
) -> int:
    """Profile-pull each player on the latest-transfers table."""
    written = 0
    failed: list[str] = []
    for player_id in player_ids:
        try:
            source = ScrapedTransfermarktSource(
                client,
                mode="profile",
                pulled_at=pulled_at,
                player_id=player_id,
                clubs_path=clubs_path,
            )
            pull_transfermarkt(
                source,
                raw_root=day_root / f"profile={player_id}",
                datasets=source.datasets_for_mode(),
            )
        except Exception:
            logging.getLogger(__name__).exception(
                "Profile pull failed for player %s",
                player_id,
            )
            failed.append(player_id)
            continue
        written += 1
    if failed:
        raise RuntimeError(
            "Profile pull failed for "
            f"{len(failed)} player(s): {', '.join(failed)}"
        )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "pull":
        return _pull_asa(args, parser)
    if args.command == "tm" and args.tm_command == "pull":
        return _pull_transfermarkt(args)
    if args.command == "tm" and args.tm_command == "scrape":
        return _scrape_transfermarkt(args)
    if args.command == "mls" and args.mls_command == "profiles":
        return _pull_roster_profiles(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
