"""Walk-forward expected goals-added and ex-post surplus for closed MLS arrivals."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from datetime import UTC, date, datetime
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from grades.dataset import (
    ACTUAL_COLUMN,
    FEE_COLUMN,
    MARKET_VALUE_COLUMNS,
    PLAYER_COLUMNS,
    SALARY_COLUMNS,
    SOURCE_ID_COLUMNS,
    STAT_COLUMNS,
    TEAM_COLUMNS,
    TRANSFER_COLUMNS,
    build_grade_frame,
    eligible_seasons,
    split_grades,
)
from load.postgres_loader import resolve_database_url
from resolve.entity_matcher import repo_root

EXPERIMENT_NAME = "ex-post-grade"
MIN_FIT_ROWS = 20
NUMERIC_FEATURES: tuple[str, ...] = (
    FEE_COLUMN,
    "guaranteed_compensation",
    "age_years",
    "designation_known",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("designation_bucket", "position", "direction")


def default_tracking_uri() -> str:
    """Local MLflow directory at the repo root. Git ignores `mlruns/`."""
    path = repo_root() / "mlruns"
    path.mkdir(parents=True, exist_ok=True)
    return path.as_uri()


def read_grades(database_url: str | None = None, *, as_of: date | None = None) -> pl.DataFrame:
    """Read warehouse tables and build the closed grade frame as of the UTC day."""
    engine = create_engine(resolve_database_url(database_url))
    try:
        inputs = _read_inputs(engine)
    finally:
        engine.dispose()
    cutoff = as_of or datetime.now(UTC).date()
    return build_grade_frame(*inputs, as_of=cutoff)


def walk_forward(
    grades: pl.DataFrame,
    *,
    tracking_uri: str | None = None,
) -> list[dict[str, Any]]:
    """Fit every closed year and log one MLflow run per year."""
    uri = tracking_uri or default_tracking_uri()
    summaries: list[dict[str, Any]] = []
    for season in eligible_seasons(grades):
        train, validation = split_grades(grades, season)
        fitted = fit_year(train, validation, season=season, tracking_uri=uri)
        summaries.append(
            {
                "season": fitted["season"],
                "n_train": fitted["n_train"],
                "n_val": fitted["n_val"],
                "mae_gplus": fitted["mae_gplus"],
                "baseline_mae_gplus": fitted["baseline_mae_gplus"],
                "n_designation": fitted["n_designation"],
                "n_resale": fitted["n_resale"],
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
    """Fit expected g+ on years before `season`. Score year `season`."""
    if train.is_empty() or validation.is_empty():
        raise ValueError("grade fit needs training and validation rows")
    train_ready = with_designation_bucket(train)
    val_ready = with_designation_bucket(validation)
    model = fit_expected(train_ready)
    train_expected = predict_expected(model, train_ready)
    val_expected = predict_expected(model, val_ready)
    train_scored = score_surplus(train_ready, train_expected, scale_from=None)
    scales = surplus_scales(train_scored)
    val_scored = score_surplus(val_ready, val_expected, scale_from=scales)
    val_actual = val_ready.get_column(ACTUAL_COLUMN).to_numpy().astype(np.float64)
    baseline = designation_baseline(train_ready, val_ready)
    mae = float(mean_absolute_error(val_actual, val_expected))
    baseline_mae = float(mean_absolute_error(val_actual, baseline))
    n_designation = int(val_ready.get_column("designation_known").sum())
    n_resale = int((~val_ready.get_column("resale_missing")).sum())

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"year-{season}"):
        mlflow.log_params(
            {
                "prediction_year": season,
                "n_train": train.height,
                "n_val": validation.height,
                "min_fit_rows": MIN_FIT_ROWS,
            }
        )
        mlflow.log_metric("mae_gplus", mae)
        mlflow.log_metric("baseline_mae_gplus", baseline_mae)
        mlflow.log_metric("n_designation", n_designation)
        mlflow.log_metric("n_resale", n_resale)
        mlflow.sklearn.log_model(
            model,
            name="expected_gplus",
            serialization_format="cloudpickle",
        )
    return {
        "season": season,
        "n_train": train.height,
        "n_val": validation.height,
        "mae_gplus": mae,
        "baseline_mae_gplus": baseline_mae,
        "n_designation": n_designation,
        "n_resale": n_resale,
        "val_expected": val_expected,
        "val_scored": val_scored,
        "train_scored": train_scored,
        "scales": scales,
        "model": model,
    }


def with_designation_bucket(frame: pl.DataFrame) -> pl.DataFrame:
    """Unknown, undesignated, and the four cap labels stay distinct."""
    return frame.with_columns(
        pl.when(~pl.col("designation_known"))
        .then(pl.lit("unknown"))
        .when(pl.col("roster_designation").is_null())
        .then(pl.lit("undesignated"))
        .otherwise(pl.col("roster_designation"))
        .alias("designation_bucket")
    )


def fit_expected(train: pl.DataFrame) -> Pipeline | _MedianModel:
    """Fit expected window g+. A thin training set keeps the designation median."""
    if train.height < MIN_FIT_ROWS:
        return _MedianModel.fit(train)
    model = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            SimpleImputer(strategy="median"),
                            list(NUMERIC_FEATURES),
                        ),
                        (
                            "cat",
                            Pipeline(
                                [
                                    ("impute", SimpleImputer(strategy="most_frequent")),
                                    (
                                        "onehot",
                                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                    ),
                                ]
                            ),
                            list(CATEGORICAL_FEATURES),
                        ),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_depth=3,
                    learning_rate=0.08,
                    max_iter=120,
                    min_samples_leaf=5,
                    random_state=7,
                ),
            ),
        ]
    )
    model.fit(_design(train), train.get_column(ACTUAL_COLUMN).to_numpy().astype(np.float64))
    return model


def predict_expected(model: Pipeline | _MedianModel, frame: pl.DataFrame) -> np.ndarray:
    if isinstance(model, _MedianModel):
        return model.predict(frame)
    return np.asarray(model.predict(_design(frame)), dtype=np.float64)


def designation_baseline(train: pl.DataFrame, validation: pl.DataFrame) -> np.ndarray:
    overall = float(train.get_column(ACTUAL_COLUMN).median())
    medians = {
        str(row["designation_bucket"]): float(row["median_gplus"])
        for row in train.group_by("designation_bucket")
        .agg(pl.col(ACTUAL_COLUMN).median().alias("median_gplus"))
        .iter_rows(named=True)
        if row["designation_bucket"] is not None and row["median_gplus"] is not None
    }
    values = []
    for bucket in validation.get_column("designation_bucket").to_list():
        if bucket is None or str(bucket) == "unknown":
            values.append(overall)
        else:
            values.append(medians.get(str(bucket), overall))
    return np.asarray(values, dtype=np.float64)


def score_surplus(
    frame: pl.DataFrame,
    expected: np.ndarray,
    *,
    scale_from: dict[str, float] | None,
) -> pl.DataFrame:
    """Production surplus, then training-window z-scores. Resale stays in euros until then."""
    scored = frame.with_columns(
        [
            pl.Series("expected_gplus", expected, dtype=pl.Float64),
        ]
    ).with_columns(
        (pl.col(ACTUAL_COLUMN) - pl.col("expected_gplus")).alias("production_surplus")
    )
    scales = scale_from or surplus_scales(scored)
    production_z = _zscore(
        scored.get_column("production_surplus"),
        scales["production_mean"],
        scales["production_std"],
    )
    resale_z = _zscore(
        scored.get_column("resale_delta_eur"),
        scales["resale_mean"],
        scales["resale_std"],
    )
    composite = [
        float(prod if missing or np.isnan(delta) else prod + delta)
        for prod, delta, missing in zip(
            production_z,
            resale_z,
            scored.get_column("resale_missing").to_list(),
            strict=True,
        )
    ]
    return scored.with_columns(
        [
            pl.Series("production_z", production_z, dtype=pl.Float64),
            pl.Series("resale_z", resale_z, dtype=pl.Float64),
            pl.Series("composite_surplus", composite, dtype=pl.Float64),
        ]
    )


def surplus_scales(train_scored: pl.DataFrame) -> dict[str, float]:
    """Means and standard deviations from training rows only."""
    production = train_scored.get_column("production_surplus").drop_nulls()
    resale = train_scored.filter(~pl.col("resale_missing")).get_column("resale_delta_eur").drop_nulls()
    return {
        "production_mean": _mean(production),
        "production_std": _std(production),
        "resale_mean": _mean(resale),
        "resale_std": _std(resale),
    }


class _MedianModel:
    """Designation-median fallback when the training set is too small to boost."""

    def __init__(self, overall: float, medians: dict[str, float]) -> None:
        self.overall = overall
        self.medians = medians

    @classmethod
    def fit(cls, train: pl.DataFrame) -> _MedianModel:
        overall = float(train.get_column(ACTUAL_COLUMN).median() or 0.0)
        medians = {
            str(row["designation_bucket"]): float(row["median_gplus"])
            for row in train.group_by("designation_bucket")
            .agg(pl.col(ACTUAL_COLUMN).median().alias("median_gplus"))
            .iter_rows(named=True)
            if row["designation_bucket"] is not None and row["median_gplus"] is not None
        }
        return cls(overall, medians)

    def predict(self, frame: pl.DataFrame) -> np.ndarray:
        values = []
        for bucket in frame.get_column("designation_bucket").to_list():
            if bucket is None or str(bucket) == "unknown":
                values.append(self.overall)
            else:
                values.append(self.medians.get(str(bucket), self.overall))
        return np.asarray(values, dtype=np.float64)


def _design(frame: pl.DataFrame) -> pd.DataFrame:
    design = frame.select([*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]).to_pandas()
    for column in NUMERIC_FEATURES:
        design[column] = pd.to_numeric(design[column], errors="coerce").astype("float64")
    for column in CATEGORICAL_FEATURES:
        design[column] = design[column].astype("object")
    return design


def _zscore(series: pl.Series, mean: float, std: float) -> np.ndarray:
    values = series.cast(pl.Float64).to_numpy()
    scale = std if std > 0 else 1.0
    return (values - mean) / scale


def _mean(series: pl.Series) -> float:
    if series.is_empty():
        return 0.0
    value = series.mean()
    return 0.0 if value is None else float(value)


def _std(series: pl.Series) -> float:
    if series.len() < 2:
        return 1.0
    value = series.std()
    if value is None or float(value) == 0.0:
        return 1.0
    return float(value)


def _read_inputs(engine: Engine) -> tuple[pl.DataFrame, ...]:
    return (
        _read_table(engine, "facts.fact_transfers", TRANSFER_COLUMNS, _transfer_schema()),
        _read_table(engine, "core.dim_players", PLAYER_COLUMNS, _player_schema()),
        _read_table(engine, "core.player_source_ids", SOURCE_ID_COLUMNS, _source_schema()),
        _read_table(engine, "core.dim_teams", TEAM_COLUMNS, _team_schema()),
        _read_table(engine, "facts.fact_player_season_stats", STAT_COLUMNS, _stat_schema()),
        _read_table(engine, "facts.fact_player_salaries", SALARY_COLUMNS, _salary_schema()),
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


def _team_schema() -> dict[str, pl.DataType]:
    return {"team_id": pl.Utf8, "asa_team_id": pl.Utf8, "tm_club_id": pl.Utf8}


def _stat_schema() -> dict[str, pl.DataType]:
    return {
        "player_id": pl.Utf8,
        "team_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "season": pl.Int64,
        "stage_name": pl.Utf8,
        "entity": pl.Utf8,
        "general_position": pl.Utf8,
        "minutes": pl.Int64,
        "goals_added": pl.Float64,
    }


def _salary_schema() -> dict[str, pl.DataType]:
    return {
        "player_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "team_id": pl.Utf8,
        "season": pl.Int64,
        "mlspa_release": pl.Utf8,
        "guaranteed_compensation": pl.Float64,
        "roster_designation": pl.Utf8,
    }


def _value_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "as_of_date": pl.Date,
        "tm_market_value_eur": pl.Int64,
    }
