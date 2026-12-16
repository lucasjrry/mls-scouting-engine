"""Fit the outfield quantile backtest, or write horizon-1 scores."""

from __future__ import annotations

import argparse
import logging
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from sqlalchemy.exc import OperationalError

from potential.store import load_predictions
from potential.train import read_features, walk_forward


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m potential",
        description="Walk-forward birth-class quantile backtest, or score horizon-1 potential.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="backtest",
        choices=["backtest", "score"],
        help="backtest logs MLflow runs; score writes ml.pred_player_potential",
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
        if args.command == "score":
            count = load_predictions(args.database_url)
        else:
            features = read_features(args.database_url)
            summaries = walk_forward(features, tracking_uri=args.tracking_uri)
    except (FileNotFoundError, RuntimeError, ValueError, OperationalError) as exc:
        print(str(exc).splitlines()[0], file=sys.stderr)
        return 1
    if args.command == "score":
        print(f"Scored rows={count}")
        return 0
    for row in summaries:
        pinball = row["pinball"][0.5]
        coverage = row["coverage"]
        print(
            f"season={row['season']} horizon={row['horizon']} "
            f"train={row['n_train']} val={row['n_val']} pinball_p50={pinball:.4f} "
            f"coverage_p10={coverage[0.1]:.3f} coverage_p50={coverage[0.5]:.3f} "
            f"coverage_p90={coverage[0.9]:.3f}"
        )
    print(f"Logged runs={len(summaries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
