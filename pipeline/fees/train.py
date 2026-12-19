"""Walk-forward XGBoost fits for disclosed MLS-touching transfer fees."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from datetime import UTC, date, datetime
from typing import Any

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from fees.dataset import (
    CATEGORICAL_FEATURES,
    FEATURE_READ_COLUMNS,
    FEE_COLUMN,
    LABEL_COLUMN,
    MARKET_VALUE_COLUMNS,
    NUMERIC_FEATURES,
    PLAYER_COLUMNS,
    SOURCE_ID_COLUMNS,
    TRANSFER_COLUMNS,
    build_labeled_frame,
    eligible_seasons,
    split_labeled,
)
from load.postgres_loader import resolve_database_url
from resolve.entity_matcher import repo_root

EXPERIMENT_NAME = "ex-ante-fee"
MAX_DEPTH = 4
MIN_CHILD_WEIGHT = 5
LEARNING_RATE = 0.05
MAX_ROUNDS = 300
FIXED_ROUNDS = 100
EARLY_STOPPING_ROUNDS = 30
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8


def default_tracking_uri() -> str:
    """Local MLflow directory at the repo root. Git ignores `mlruns/`."""
    path = repo_root() / "mlruns"
    path.mkdir(parents=True, exist_ok=True)
    return path.as_uri()


def read_labeled(database_url: str | None = None, *, as_of: date | None = None) -> pl.DataFrame:
    """Read warehouse tables and build the paid-fee frame as of the UTC day."""
    engine = create_engine(resolve_database_url(database_url))
    try:
        inputs = _read_inputs(engine)
    finally:
        engine.dispose()
    cutoff = as_of or datetime.now(UTC).date()
    return build_labeled_frame(*inputs, as_of=cutoff)


def walk_forward(
    labeled: pl.DataFrame,
    *,
    tracking_uri: str | None = None,
) -> list[dict[str, Any]]:
    """Fit every backtest year and log one MLflow run per year."""
    uri = tracking_uri or default_tracking_uri()
    summaries: list[dict[str, Any]] = []
    for season in eligible_seasons(labeled):
        train, validation = split_labeled(labeled, season)
        fitted = fit_year(train, validation, season=season, tracking_uri=uri)
        summaries.append(
            {
                "season": fitted["season"],
                "n_train": fitted["n_train"],
                "n_val": fitted["n_val"],
                "mae_eur": fitted["mae_eur"],
                "median_ae_eur": fitted["median_ae_eur"],
                "baseline_mae_eur": fitted["baseline_mae_eur"],
                "direction_mae_eur": fitted["direction_mae_eur"],
            }
        )
    return summaries


def fit_year(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    *,
    season: int,
    tracking_uri: str,
) -> dict[str, Any]:
    """Fit log fee on years before `season`. Score euro error on year `season`."""
    if train.is_empty() or validation.is_empty():
        raise ValueError("fee fit needs training and validation rows")
    booster, categories = fit_booster(train)
    val_pred_log = predict_log(booster, validation, categories)
    train_pred_log = predict_log(booster, train, categories)
    val_fee = validation.get_column(FEE_COLUMN).to_numpy().astype(np.float64)
    train_fee = train.get_column(FEE_COLUMN).to_numpy().astype(np.float64)
    val_pred = log_to_eur(val_pred_log)
    train_pred = log_to_eur(train_pred_log)
    baseline = _median_baseline(train, validation)
    direction_baseline = _direction_baseline(train, validation)

    mae = float(mean_absolute_error(val_fee, val_pred))
    median_ae = float(np.median(np.abs(val_fee - val_pred)))
    baseline_mae = float(mean_absolute_error(val_fee, baseline))
    direction_mae = float(mean_absolute_error(val_fee, direction_baseline))
    train_mae = float(mean_absolute_error(train_fee, train_pred))

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"year-{season}"):
        mlflow.log_params(
            {
                "prediction_year": season,
                "n_train": train.height,
                "n_val": validation.height,
                "max_depth": MAX_DEPTH,
                "min_child_weight": MIN_CHILD_WEIGHT,
                "learning_rate": LEARNING_RATE,
                "max_rounds": MAX_ROUNDS,
            }
        )
        mlflow.log_metric("mae_eur", mae)
        mlflow.log_metric("median_ae_eur", median_ae)
        mlflow.log_metric("baseline_mae_eur", baseline_mae)
        mlflow.log_metric("direction_mae_eur", direction_mae)
        mlflow.log_metric("train_mae_eur", train_mae)
        mlflow.xgboost.log_model(
            booster,
            name="fee",
            pip_requirements=["xgboost"],
            await_registration_for=0,
        )
    return {
        "season": season,
        "n_train": train.height,
        "n_val": validation.height,
        "mae_eur": mae,
        "median_ae_eur": median_ae,
        "baseline_mae_eur": baseline_mae,
        "direction_mae_eur": direction_mae,
        "train_mae_eur": train_mae,
        "val_fee": val_fee,
        "val_pred": val_pred,
        "train_fee": train_fee,
        "train_pred": train_pred,
        "booster": booster,
        "categories": categories,
    }


def fit_booster(train: pl.DataFrame) -> tuple[xgb.Booster, dict[str, pd.Index]]:
    """Fit XGBoost on log fee. Early stopping uses the latest training year only."""
    if train.is_empty():
        raise ValueError("fee fit needs training rows")
    fit_frame, stop_frame = _stop_split(train)
    categories = _categories(train)
    params = {
        "objective": "reg:squarederror",
        "max_depth": MAX_DEPTH,
        "min_child_weight": MIN_CHILD_WEIGHT,
        "learning_rate": LEARNING_RATE,
        "subsample": SUBSAMPLE,
        "colsample_bytree": COLSAMPLE_BYTREE,
        "seed": 7,
        "nthread": 1,
        "tree_method": "hist",
    }
    train_set = xgb.DMatrix(
        _design(fit_frame, categories),
        label=fit_frame.get_column(LABEL_COLUMN).to_numpy(),
        enable_categorical=True,
    )
    if stop_frame is None:
        booster = xgb.train(params, train_set, num_boost_round=FIXED_ROUNDS)
        return booster, categories
    stop_set = xgb.DMatrix(
        _design(stop_frame, categories),
        label=stop_frame.get_column(LABEL_COLUMN).to_numpy(),
        enable_categorical=True,
    )
    booster = xgb.train(
        params,
        train_set,
        num_boost_round=MAX_ROUNDS,
        evals=[(stop_set, "stop")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
    )
    return booster, categories


def predict_log(
    booster: xgb.Booster,
    frame: pl.DataFrame,
    categories: dict[str, pd.Index],
) -> np.ndarray:
    matrix = xgb.DMatrix(_design(frame, categories), enable_categorical=True)
    return np.asarray(booster.predict(matrix), dtype=np.float64)


def log_to_eur(predicted_log: np.ndarray) -> np.ndarray:
    """Convert log1p fee back to euros. A negative euro prediction is stored as 0."""
    return np.clip(np.expm1(predicted_log), 0.0, None)


def _read_inputs(engine: Engine) -> tuple[pl.DataFrame, ...]:
    return (
        _read_table(engine, "facts.fact_transfers", TRANSFER_COLUMNS, _transfer_schema()),
        _read_table(engine, "core.dim_players", PLAYER_COLUMNS, _player_schema()),
        _read_table(engine, "core.player_source_ids", SOURCE_ID_COLUMNS, _source_schema()),
        _read_table(engine, "ml.feat_player_season", FEATURE_READ_COLUMNS, _feature_schema()),
        _read_table(engine, "facts.fact_market_values", MARKET_VALUE_COLUMNS, _value_schema()),
    )


def _read_table(
    engine: Engine,
    table: str,
    columns: tuple[str, ...],
    schema: dict[str, pl.DataType],
) -> pl.DataFrame:
    query = f"SELECT {', '.join(columns)} FROM {table}"
    with engine.connect() as conn:
        rows = conn.execute(text(query)).mappings().all()
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame([dict(row) for row in rows], schema=schema)


def _transfer_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "player_id": pl.Utf8,
        "transfer_date": pl.Date,
        "from_tm_club_id": pl.Utf8,
        "to_tm_club_id": pl.Utf8,
        "from_competition_id": pl.Utf8,
        "to_competition_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "fee_eur": pl.Int64,
        "fee_kind": pl.Utf8,
        "contract_months_remaining": pl.Int64,
        "contract_source": pl.Utf8,
    }


def _player_schema() -> dict[str, pl.DataType]:
    return {"player_id": pl.Utf8, "birth_date": pl.Date, "primary_position": pl.Utf8}


def _source_schema() -> dict[str, pl.DataType]:
    return {
        "source": pl.Utf8,
        "source_player_id": pl.Utf8,
        "player_id": pl.Utf8,
        "review_status": pl.Utf8,
    }


def _feature_schema() -> dict[str, pl.DataType]:
    return {
        "player_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "entity": pl.Utf8,
        "season": pl.Int64,
        "general_position": pl.Utf8,
        "minutes": pl.Int64,
        "goals_added_per_90": pl.Float64,
        "shrunk": pl.Boolean,
    }


def _value_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "as_of_date": pl.Date,
        "tm_market_value_eur": pl.Int64,
    }


def _stop_split(train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Hold out the latest training year for early stopping.

    A single training year uses a fixed round count and never sees year T.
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
    return {
        column: design[column].astype("category").cat.categories for column in CATEGORICAL_FEATURES
    }


def _design(frame: pl.DataFrame, categories: dict[str, pd.Index]) -> pd.DataFrame:
    design = frame.select([*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]).to_pandas()
    for column in NUMERIC_FEATURES:
        design[column] = pd.to_numeric(design[column], errors="coerce").astype("float64")
    for column in CATEGORICAL_FEATURES:
        design[column] = pd.Categorical(design[column], categories=categories[column])
    return design


def _median_baseline(train: pl.DataFrame, validation: pl.DataFrame) -> np.ndarray:
    median = float(train.get_column(FEE_COLUMN).median())
    return np.full(validation.height, median, dtype=np.float64)


def _direction_baseline(train: pl.DataFrame, validation: pl.DataFrame) -> np.ndarray:
    overall = float(train.get_column(FEE_COLUMN).median())
    medians = {
        str(row["direction"]): float(row["median_fee"])
        for row in train.group_by("direction")
        .agg(pl.col(FEE_COLUMN).median().alias("median_fee"))
        .iter_rows(named=True)
        if row["direction"] is not None
    }
    values = []
    for direction in validation.get_column("direction").to_list():
        values.append(medians.get(str(direction), overall) if direction is not None else overall)
    return np.asarray(values, dtype=np.float64)
