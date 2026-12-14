"""Fit the U21 outfield quantile backtest and log it in local MLflow."""

from __future__ import annotations

import argparse
import logging
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from sqlalchemy.exc import OperationalError

from potential.train import read_features, walk_forward


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m potential",
        description="Walk-forward U21 outfield quantile models, logged in local MLflow.",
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
        features = read_features(args.database_url)
        summaries = walk_forward(features, tracking_uri=args.tracking_uri)
    except (FileNotFoundError, RuntimeError, ValueError, OperationalError) as exc:
        print(str(exc).splitlines()[0], file=sys.stderr)
        return 1
    for row in summaries:
        pinball = row["pinball"][0.5]
        print(
            f"season={row['season']} horizon={row['horizon']} "
            f"train={row['n_train']} val={row['n_val']} pinball_p50={pinball:.4f}"
        )
    print(f"Logged runs={len(summaries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
