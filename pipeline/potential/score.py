"""Horizon-1 outfield scores and P50 SHAP explanations.

`prediction_season` is the feature row's as-of season. Every outfield player
in that season's birth-year class is scored, including players who never reach
450 minutes afterward. The minutes floor stays a training-label rule. Quantiles
are the raw fits: they are not calibrated and they are not forced into order.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import shap

from potential.calibrate import apply_calibration
from potential.dataset import (
    FEATURE_COLUMNS,
    LABEL_SEASON,
    OUTFIELD_ENTITY,
    build_labeled_frame,
    in_birth_class,
    split_labeled,
)
from potential.train import _design, fit_quantiles, prediction_shifts

P50 = 0.5
HORIZON = 1


def scoring_rows(features: pl.DataFrame, season: int) -> pl.DataFrame:
    """In-class outfield rows whose as-of season is the prediction season."""
    if features.is_empty():
        return features.clear()
    return features.filter(
        (pl.col("entity") == OUTFIELD_ENTITY)
        & in_birth_class()
        & (pl.col("season") == season)
    )


def horizon_one_training(features: pl.DataFrame, season: int) -> pl.DataFrame:
    """Horizon-1 labels realized before `season`. Season T itself is never a fit row."""
    labeled = build_labeled_frame(features, HORIZON)
    train, _validation = split_labeled(labeled, season)
    return train


def prediction_seasons(features: pl.DataFrame) -> list[int]:
    """Seasons that have both earlier labels and in-class outfield rows to score."""
    if features.is_empty():
        return []
    candidates = (
        features.filter((pl.col("entity") == OUTFIELD_ENTITY) & in_birth_class())
        .get_column("season")
        .drop_nulls()
        .unique()
        .sort()
        .to_list()
    )
    seasons: list[int] = []
    for season in candidates:
        season_id = int(season)
        if horizon_one_training(features, season_id).is_empty():
            continue
        if scoring_rows(features, season_id).is_empty():
            continue
        seasons.append(season_id)
    return seasons


def score_features(features: pl.DataFrame) -> pl.DataFrame:
    """Refit horizon 1 for each prediction season and attach P50 SHAP JSON."""
    frames = [score_season(features, season) for season in prediction_seasons(features)]
    frames = [frame for frame in frames if not frame.is_empty()]
    if not frames:
        return _empty_scores()
    return pl.concat(frames, how="vertical").sort(
        ["prediction_season", "competition_id", "player_id"]
    )


def score_season(features: pl.DataFrame, season: int) -> pl.DataFrame:
    """Score one as-of season from labels realized before it."""
    rows_to_score = scoring_rows(features, season)
    train = horizon_one_training(features, season)
    if rows_to_score.is_empty() or train.is_empty():
        return _empty_scores()
    leaked = train.filter((pl.col("season") >= season) | (pl.col(LABEL_SEASON) >= season))
    if not leaked.is_empty():
        raise ValueError(f"season {season} training includes a label that is not yet realized")
    boosters, categories = fit_quantiles(train)
    design = _design(rows_to_score, categories)
    predicted = {
        alpha: np.asarray(booster.predict(design), dtype=np.float64)
        for alpha, booster in boosters.items()
    }
    ordered = apply_calibration(predicted, prediction_shifts(train, boosters, categories))
    explanations = _p50_explanations(boosters[P50], design)
    p10 = ordered[0.1]
    p50 = ordered[0.5]
    p90 = ordered[0.9]
    records = rows_to_score.select(["player_id", "competition_id", "birth_year"]).to_dicts()
    for index, record in enumerate(records):
        record["prediction_season"] = season
        record["pred_g_plus_p10"] = float(p10[index])
        record["pred_g_plus_p50"] = float(p50[index])
        record["pred_g_plus_p90"] = float(p90[index])
        record["upside_score"] = float(p90[index] - p50[index])
        record["shap_explanation"] = json.dumps(explanations[index], allow_nan=False)
    return pl.DataFrame(records)


def _p50_explanations(booster: Any, design: pd.DataFrame) -> list[dict[str, Any]]:
    explainer = shap.TreeExplainer(booster)
    values = np.asarray(explainer.shap_values(design), dtype=np.float64)
    if values.ndim == 3:
        values = values[0]
    if values.ndim != 2 or values.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError("P50 SHAP values do not match the model inputs")
    base_value = float(np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[0])
    names = list(design.columns)
    payloads: list[dict[str, Any]] = []
    for row_index in range(values.shape[0]):
        entries = [
            {
                "name": name,
                "value": _json_value(design.iloc[row_index][name]),
                "shap": _json_number(values[row_index, column_index]),
            }
            for column_index, name in enumerate(names)
        ]
        entries.sort(key=lambda item: (-abs(float(item["shap"] or 0.0)), str(item["name"])))
        payloads.append({"model": "p50", "base_value": base_value, "features": entries})
    return payloads


def _json_number(value: Any) -> float | None:
    number = _json_value(value)
    if isinstance(number, (int, float)):
        return float(number)
    return None


def _json_value(value: Any) -> float | str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (pd.Series, np.ndarray)):
        return _json_value(value.item() if np.size(value) == 1 else None)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, np.integer)):
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return None
    return number


def _empty_scores() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "player_id": pl.Utf8,
            "competition_id": pl.Utf8,
            "prediction_season": pl.Int64,
            "birth_year": pl.Int64,
            "pred_g_plus_p10": pl.Float64,
            "pred_g_plus_p50": pl.Float64,
            "pred_g_plus_p90": pl.Float64,
            "upside_score": pl.Float64,
            "shap_explanation": pl.Utf8,
        }
    )
