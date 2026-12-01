"""CLI entrypoint for ASA and Transfermarkt raw Parquet pulls."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ingest.asa import DEFAULT_COMPETITIONS, pull_asa
from ingest.asa import default_raw_root as asa_raw_root
from ingest.tm.audit import audit_frames, format_audit
from ingest.tm.duckdb import DuckDBTransfermarktSource
from ingest.tm.pull import default_raw_root as tm_raw_root
from ingest.tm.pull import default_snapshot_path, pull_transfermarkt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ingest",
        description="Pull ASA and Transfermarkt extracts into raw Parquet.",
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

    tm = subparsers.add_parser("tm", help="Transfermarkt snapshot ingest")
    tm_sub = tm.add_subparsers(dest="tm_command", required=True)
    tm_pull = tm_sub.add_parser(
        "pull",
        help="Read the DuckDB snapshot and write data/raw/tm",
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
        help="Override output root (default: <repo>/data/raw/tm)",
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
    return parser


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
    raw_root = args.raw_root or tm_raw_root()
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "pull":
        return _pull_asa(args, parser)
    if args.command == "tm" and args.tm_command == "pull":
        return _pull_transfermarkt(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
