"""Walk-forward LightGBM quantile fits for the outfield birth-year class."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import mean_pinball_loss
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from load.postgres_loader import resolve_database_url
from potential.calibrate import apply_calibration, quantile_coverage, residual_shifts
from potential.dataset import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HORIZONS,
    LABEL_COLUMN,
    NUMERIC_FEATURES,
    QUANTILES,
    build_labeled_frame,
    eligible_seasons,
    split_labeled,
)
from resolve.entity_matcher import repo_root

EXPERIMENT_NAME = "u21-potential"
NUM_LEAVES = 15
MIN_CHILD_SAMPLES = 30
LEARNING_RATE = 0.05
MAX_ROUNDS = 300
FIXED_ROUNDS = 100
EARLY_STOPPING_ROUNDS = 30
READ_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            "player_id",
            "competition_id",
            "entity",
            "season",
            "feature_season",
            "birth_year",
            "goals_added_per_90_raw",
            *FEATURE_COLUMNS,
        ]
    )
)


def default_tracking_uri() -> str:
    """Local MLflow directory at the repo root. Git ignores `mlruns/`."""
    path = repo_root() / "mlruns"
    path.mkdir(parents=True, exist_ok=True)
    return path.as_uri()


def read_features(database_url: str | None = None) -> pl.DataFrame:
    """Read the season-ahead feature table."""
    engine = create_engine(resolve_database_url(database_url))
    try:
        return _read_features(engine)
    finally:
        engine.dispose()


def walk_forward(
    features: pl.DataFrame,
    *,
    tracking_uri: str | None = None,
) -> list[dict[str, Any]]:
    """Fit every labeled backtest season and log one MLflow run per horizon."""
    uri = tracking_uri or default_tracking_uri()
    summaries: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        labeled = build_labeled_frame(features, horizon)
        for season in eligible_seasons(labeled):
            train, validation = split_labeled(labeled, season)
            fitted = fit_horizon(
                train,
                validation,
                season=season,
                horizon=horizon,
                tracking_uri=uri,
            )
            summaries.append(
                {
                    "season": fitted["season"],
                    "horizon": fitted["horizon"],
                    "n_train": fitted["n_train"],
                    "n_val": fitted["n_val"],
                    "pinball": fitted["pinball"],
                    "coverage": fitted["coverage"],
                    "pinball_calibrated": fitted["pinball_calibrated"],
                }
            )
    return summaries


def fit_quantiles(
    train: pl.DataFrame,
) -> tuple[dict[float, lgb.Booster], dict[str, pd.Index]]:
    """Fit P10, P50, and P90 on labels already realized before the prediction season.

    Same split and tree settings as the backtest. Nothing is written to MLflow.
    """
    if train.is_empty():
        raise ValueError("quantile fit needs training rows")
    fit_frame, stop_frame = _stop_split(train)
    categories = _categories(train)
    boosters = {
        alpha: _fit_one(fit_frame, stop_frame, categories, alpha) for alpha in QUANTILES
    }
    return boosters, categories


def prediction_shifts(
    train: pl.DataFrame,
    boosters: dict[float, lgb.Booster],
    categories: dict[str, pd.Index],
) -> dict[float, float]:
    """Shift from the latest training season. The prediction season is not in `train`."""
    _, stop_frame = _stop_split(train)
    if stop_frame is None:
        return {alpha: 0.0 for alpha in QUANTILES}
    design = _design(stop_frame, categories)
    predicted = {
        alpha: np.asarray(booster.predict(design), dtype=np.float64)
        for alpha, booster in boosters.items()
    }
    return residual_shifts(stop_frame.get_column(LABEL_COLUMN).to_numpy(), predicted)


def fit_horizon(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    *,
    season: int,
    horizon: int,
    tracking_uri: str,
) -> dict[str, Any]:
    """Fit P10, P50, and P90. Pinball loss is scored on the validation rows."""
    _, stop_frame = _stop_split(train)
    boosters, categories = fit_quantiles(train)
    shifts = prediction_shifts(train, boosters, categories)
    val_matrix = _design(validation, categories)
    val_label = validation.get_column(LABEL_COLUMN).to_numpy()
    train_matrix = _design(train, categories)
    train_label = train.get_column(LABEL_COLUMN).to_numpy()
    pinball: dict[float, float] = {}
    val_pred: dict[float, Any] = {}
    train_pred: dict[float, Any] = {}

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"season-{season}-h{horizon}"):
        mlflow.log_params(
            {
                "prediction_season": season,
                "horizon": horizon,
                "n_train": train.height,
                "n_val": validation.height,
                "num_leaves": NUM_LEAVES,
                "min_child_samples": MIN_CHILD_SAMPLES,
                "learning_rate": LEARNING_RATE,
                "max_rounds": MAX_ROUNDS if stop_frame is not None else FIXED_ROUNDS,
                "shift_p10": shifts[0.1],
                "shift_p50": shifts[0.5],
                "shift_p90": shifts[0.9],
            }
        )
        for alpha in QUANTILES:
            booster = boosters[alpha]
            predicted = booster.predict(val_matrix)
            loss = float(mean_pinball_loss(val_label, predicted, alpha=alpha))
            name = f"p{int(alpha * 100)}"
            pinball[alpha] = loss
            val_pred[alpha] = predicted
            train_pred[alpha] = booster.predict(train_matrix)
            mlflow.log_metric(f"pinball_{name}", loss)
            mlflow.lightgbm.log_model(
                booster,
                name=name,
                pip_requirements=["lightgbm"],
                await_registration_for=0,
            )
        calibrated = apply_calibration(val_pred, shifts)
        coverage = {
            alpha: quantile_coverage(val_label, calibrated[alpha]) for alpha in QUANTILES
        }
        pinball_calibrated = float(
            mean_pinball_loss(val_label, calibrated[0.5], alpha=0.5)
        )
        for alpha, rate in coverage.items():
            mlflow.log_metric(f"coverage_p{int(alpha * 100)}", rate)
        mlflow.log_metric("pinball_calibrated_p50", pinball_calibrated)
    return {
        "season": season,
        "horizon": horizon,
        "n_train": train.height,
        "n_val": validation.height,
        "pinball": pinball,
        "coverage": coverage,
        "pinball_calibrated": pinball_calibrated,
        "shifts": shifts,
        "val_label": val_label,
        "val_pred": val_pred,
        "train_label": train_label,
        "train_pred": train_pred,
    }


def _read_features(engine: Engine) -> pl.DataFrame:
    query = f"SELECT {', '.join(READ_COLUMNS)} FROM ml.feat_player_season"
    with engine.connect() as conn:
        rows = conn.execute(text(query)).mappings().all()
    schema = _read_schema()
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame([dict(row) for row in rows], schema=schema)


def _read_schema() -> dict[str, pl.DataType]:
    integers = {
        "season",
        "feature_season",
        "minutes",
        "age_years",
        "birth_year",
        "mls_minutes",
        "mls_minutes_prev",
        "mls_minutes_velocity",
        "mlsnp_minutes",
        "mlsnp_minutes_prev",
        "mlsnp_minutes_velocity",
    }
    schema: dict[str, pl.DataType] = {}
    for name in READ_COLUMNS:
        if name in integers:
            schema[name] = pl.Int64
        elif name in {"player_id", "competition_id", "entity", "general_position"}:
            schema[name] = pl.Utf8
        else:
            schema[name] = pl.Float64
    return schema


def _stop_split(train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Hold out the latest training season for early stopping.

    A single training season uses a fixed round count and never sees season T.
    """
    seasons = train.get_column("season").unique().sort().to_list()
    if len(seasons) < 2:
        return train, None
    latest = seasons[-1]
    fit_frame = train.filter(pl.col("season") < latest)
    if fit_frame.is_empty():
        return train, None
    return fit_frame, train.filter(pl.col("season") == latest)


def _categories(frame: pl.DataFrame) -> dict[str, pd.Index]:
    design = frame.select(list(CATEGORICAL_FEATURES)).to_pandas()
    return {column: design[column].astype("category").cat.categories for column in CATEGORICAL_FEATURES}


def _design(frame: pl.DataFrame, categories: dict[str, pd.Index]) -> pd.DataFrame:
    design = frame.select([*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]).to_pandas()
    for column in NUMERIC_FEATURES:
        design[column] = design[column].astype("float64")
    for column in CATEGORICAL_FEATURES:
        design[column] = pd.Categorical(design[column], categories=categories[column])
    return design


def _fit_one(
    fit_frame: pl.DataFrame,
    stop_frame: pl.DataFrame | None,
    categories: dict[str, pd.Index],
    alpha: float,
) -> lgb.Booster:
    params = {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "num_leaves": NUM_LEAVES,
        "min_child_samples": MIN_CHILD_SAMPLES,
        "learning_rate": LEARNING_RATE,
        "verbose": -1,
        "seed": 7,
        "num_threads": 1,
        "deterministic": True,
    }
    train_set = lgb.Dataset(
        _design(fit_frame, categories),
        label=fit_frame.get_column(LABEL_COLUMN).to_numpy(),
        categorical_feature=list(CATEGORICAL_FEATURES),
        free_raw_data=False,
    )
    if stop_frame is None:
        return lgb.train(params, train_set, num_boost_round=FIXED_ROUNDS)
    stop_set = lgb.Dataset(
        _design(stop_frame, categories),
        label=stop_frame.get_column(LABEL_COLUMN).to_numpy(),
        categorical_feature=list(CATEGORICAL_FEATURES),
        reference=train_set,
        free_raw_data=False,
    )
    return lgb.train(
        params,
        train_set,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[stop_set],
        valid_names=["stop"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
