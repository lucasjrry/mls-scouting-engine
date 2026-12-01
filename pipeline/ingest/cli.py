"""CLI entrypoint for ASA raw Parquet pulls."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ingest.asa import DEFAULT_COMPETITIONS, default_raw_root, pull_asa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ingest",
        description="Pull ASA v1 stats and salaries into raw Parquet.",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "pull":
        if args.season_start > args.season_end:
            parser.error("--season-start must be <= --season-end")
        raw_root = args.raw_root or default_raw_root()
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

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
