"""Fit the ex-ante transfer fee backtest."""

from __future__ import annotations

import argparse
import logging
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from sqlalchemy.exc import OperationalError

from fees.train import read_labeled, walk_forward


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fees",
        description="Walk-forward XGBoost backtest of disclosed MLS transfer fees.",
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("mlflow").setLevel(logging.ERROR)
    try:
        labeled = read_labeled(args.database_url)
        summaries = walk_forward(labeled, tracking_uri=args.tracking_uri)
    except (FileNotFoundError, RuntimeError, ValueError, OperationalError) as exc:
        print(str(exc).splitlines()[0], file=sys.stderr)
        return 1
    for row in summaries:
        print(
            f"year={row['season']} train={row['n_train']} val={row['n_val']} "
            f"mae_eur={row['mae_eur']:.0f} median_ae_eur={row['median_ae_eur']:.0f} "
            f"baseline_mae_eur={row['baseline_mae_eur']:.0f} "
            f"direction_mae_eur={row['direction_mae_eur']:.0f}"
        )
    print(f"Logged runs={len(summaries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
