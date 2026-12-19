"""Write walk-forward transfer scores."""

from __future__ import annotations

import argparse
import logging
import sys

from sqlalchemy.exc import OperationalError

from transfer_scores.store import load_transfer_scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m transfer_scores",
        description="Walk-forward predicted fees, letter grades, and SHAP for MLS transfers.",
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        count = load_transfer_scores(args.database_url)
    except (FileNotFoundError, RuntimeError, ValueError, OperationalError) as exc:
        print(str(exc).splitlines()[0], file=sys.stderr)
        return 1
    print(f"Scored rows={count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
