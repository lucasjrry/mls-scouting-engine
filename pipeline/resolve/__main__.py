"""Write the unmatched-player audit from raw Parquet."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from ingest.tm.constants import SNAPSHOT_AS_OF
from resolve.entity_matcher import default_audit_path, write_audit
from resolve.inputs import default_asa_root, default_scrape_root, default_tm_root, load_inputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m resolve",
        description="Resolve ASA and Transfermarkt players and write the audit parquet.",
    )
    parser.add_argument("--asa-root", type=Path, default=None)
    parser.add_argument("--tm-root", type=Path, default=None)
    parser.add_argument("--scrape-root", type=Path, default=None)
    parser.add_argument("--audit-path", type=Path, default=None)
    parser.add_argument("--snapshot-date", type=date.fromisoformat, default=None)
    parser.add_argument(
        "--no-scrape-players",
        action="store_true",
        help="Do not append scrape-only Transfermarkt ids",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    inputs = load_inputs(
        asa_root=args.asa_root or default_asa_root(),
        tm_root=args.tm_root or default_tm_root(),
        scrape_root=None
        if args.no_scrape_players
        else (args.scrape_root or default_scrape_root()),
        snapshot_date=args.snapshot_date or SNAPSHOT_AS_OF,
        include_scrape_players=not args.no_scrape_players,
    )
    audit_path = args.audit_path or default_audit_path()
    write_audit(inputs.resolution.audit, audit_path)
    counts = (
        inputs.resolution.players.group_by("link_status")
        .len()
        .sort("link_status")
        .iter_rows(named=True)
    )
    summary = ", ".join(f"{row['link_status']}={row['len']}" for row in counts)
    print(
        f"Resolved players ({summary}); "
        f"audit_rows={inputs.resolution.audit.height}; "
        f"audit_path={audit_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
