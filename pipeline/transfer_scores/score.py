"""Walk-forward predicted fees, letter grades, and SHAP for transfer scores."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import shap
import xgboost as xgb
from sklearn.pipeline import Pipeline

from fees.dataset import FEATURE_COLUMNS, ROW_KEYS, SEASON_COLUMN, split_labeled
from fees.train import _design as fee_design
from fees.train import fit_booster, log_to_eur, predict_log
from grades.dataset import split_grades
from grades.train import (
    CATEGORICAL_FEATURES as GRADE_CATEGORICAL_FEATURES,
)
from grades.train import (
    NUMERIC_FEATURES as GRADE_NUMERIC_FEATURES,
)
from grades.train import _design as grade_design
from grades.train import (
    fit_expected,
    predict_expected,
    score_surplus,
    surplus_scales,
    with_designation_bucket,
)
from transfer_scores.dataset import (
    SCORE_COLUMNS,
    letter_cuts,
    letter_grade,
    paid_score_rows,
    score_seasons,
)

GRADE_INPUTS: tuple[str, ...] = (*GRADE_NUMERIC_FEATURES, *GRADE_CATEGORICAL_FEATURES)


def score_transfers(
    paid: pl.DataFrame,
    free: pl.DataFrame,
    grades: pl.DataFrame,
) -> pl.DataFrame:
    """Score every year that has earlier paid fees. Do not write Postgres."""
    paid_rows = paid_score_rows(paid)
    frames = [score_year(paid, free, grades, season) for season in score_seasons(paid_rows, free)]
    frames = [frame for frame in frames if not frame.is_empty()]
    if not frames:
        return empty_scores()
    return pl.concat(frames, how="vertical").sort(["season", "player_id", "transfer_date"])


def score_year(
    paid: pl.DataFrame,
    free: pl.DataFrame,
    grades: pl.DataFrame,
    season: int,
) -> pl.DataFrame:
    """Fit year T from earlier paid fees and earlier closed grades."""
    train_paid, _validation = split_labeled(paid, season)
    year_paid = paid_score_rows(paid).filter(pl.col(SEASON_COLUMN) == season)
    year_free = (
        free.filter(pl.col(SEASON_COLUMN) == season) if not free.is_empty() else free
    )
    scored = _concat_score_rows(year_paid, year_free)
    if train_paid.is_empty() or scored.is_empty():
        return empty_scores()
    leaked = train_paid.filter(pl.col(SEASON_COLUMN) >= season)
    if not leaked.is_empty():
        raise ValueError(f"season {season} fee training includes year T or later")
    booster, categories = fit_booster(train_paid)
    predicted = log_to_eur(predict_log(booster, scored, categories))
    fee_explanations = _fee_explanations(booster, scored, categories)
    graded = _grade_year(grades, season)
    records = scored.select(
        [
            *ROW_KEYS,
            "player_id",
            "competition_id",
            SEASON_COLUMN,
            "direction",
            "fee_kind",
            "fee_eur",
        ]
    ).to_dicts()
    for index, record in enumerate(records):
        pred_fee = float(predicted[index])
        record["pred_fee_eur"] = pred_fee
        if record["fee_kind"] == "free":
            record["fee_eur"] = None
            record["fee_avoided_eur"] = pred_fee
            record["ex_ante_surplus_eur"] = pred_fee
        else:
            observed = float(record["fee_eur"])
            record["fee_eur"] = observed
            record["fee_avoided_eur"] = None
            record["ex_ante_surplus_eur"] = pred_fee - observed
        grade = graded.get(_row_key(record))
        record["composite_surplus"] = None if grade is None else grade["composite_surplus"]
        record["ex_post_grade"] = None if grade is None else grade["ex_post_grade"]
        payload = {"fee": fee_explanations[index], "grade": None if grade is None else grade["shap"]}
        record["shap_explanation"] = json.dumps(payload, allow_nan=False)
    return pl.DataFrame(records, schema=empty_scores().schema).select(list(SCORE_COLUMNS))


def fee_training_rows(paid: pl.DataFrame, season: int) -> pl.DataFrame:
    """Paid rows the year-T fee fit is allowed to see."""
    train, _validation = split_labeled(paid, season)
    return train


def _grade_year(grades: pl.DataFrame, season: int) -> dict[tuple[Any, ...], dict[str, Any]]:
    if grades.is_empty():
        return {}
    train, validation = split_grades(grades, season)
    if train.is_empty() or validation.is_empty():
        return {}
    train_ready = with_designation_bucket(train)
    val_ready = with_designation_bucket(validation)
    model = fit_expected(train_ready)
    train_scored = score_surplus(
        train_ready,
        predict_expected(model, train_ready),
        scale_from=None,
    )
    cuts = letter_cuts(train_scored.get_column("composite_surplus"))
    val_scored = score_surplus(
        val_ready,
        predict_expected(model, val_ready),
        scale_from=surplus_scales(train_scored),
    )
    explanations = _grade_explanations(model, val_ready)
    attached: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index, record in enumerate(val_scored.select([*ROW_KEYS, "composite_surplus"]).to_dicts()):
        composite = record["composite_surplus"]
        composite_value = None if composite is None else float(composite)
        attached[_row_key(record)] = {
            "composite_surplus": composite_value,
            "ex_post_grade": letter_grade(composite_value, cuts),
            "shap": None if explanations is None else explanations[index],
        }
    return attached


def _concat_score_rows(paid: pl.DataFrame, free: pl.DataFrame) -> pl.DataFrame:
    frames = [frame for frame in (paid, free) if not frame.is_empty()]
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def _fee_explanations(
    booster: Any,
    frame: pl.DataFrame,
    categories: dict[str, pd.Index],
) -> list[dict[str, Any]]:
    """TreeSHAP on the log-fee booster. Native contribs stay additive with categoricals."""
    design = fee_design(frame, categories)
    matrix = xgb.DMatrix(design, enable_categorical=True)
    contribs = np.asarray(booster.predict(matrix, pred_contribs=True), dtype=np.float64)
    if contribs.ndim != 2 or contribs.shape[1] != len(FEATURE_COLUMNS) + 1:
        raise ValueError("fee SHAP values do not match the model inputs")
    return [
        _payload(
            "fee",
            float(contribs[index, -1]),
            list(FEATURE_COLUMNS),
            design.iloc[index],
            contribs[index, :-1],
        )
        for index in range(contribs.shape[0])
    ]


def _grade_explanations(model: Any, frame: pl.DataFrame) -> list[dict[str, Any]] | None:
    if not isinstance(model, Pipeline):
        return None
    design = grade_design(frame)
    prep = model.named_steps["prep"]
    booster = model.named_steps["model"]
    matrix = np.asarray(prep.transform(design), dtype=np.float64)
    encoded_names = [str(name) for name in prep.get_feature_names_out()]
    explainer = shap.TreeExplainer(booster)
    values = np.asarray(explainer.shap_values(matrix), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(encoded_names):
        raise ValueError("grade SHAP values do not match the encoded inputs")
    base_value = float(np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[0])
    payloads: list[dict[str, Any]] = []
    for index in range(values.shape[0]):
        collapsed = _collapse_grade_shap(encoded_names, values[index])
        payloads.append(
            _payload(
                "expected_gplus",
                base_value,
                list(GRADE_INPUTS),
                design.iloc[index],
                np.asarray([collapsed[name] for name in GRADE_INPUTS], dtype=np.float64),
            )
        )
    return payloads


def _collapse_grade_shap(encoded_names: list[str], values: np.ndarray) -> dict[str, float]:
    collapsed = {name: 0.0 for name in GRADE_INPUTS}
    for name, value in zip(encoded_names, values, strict=True):
        source = _grade_source_name(name)
        collapsed[source] += float(value)
    return collapsed


def _grade_source_name(encoded: str) -> str:
    stripped = encoded.split("__", 1)[-1]
    if stripped in GRADE_NUMERIC_FEATURES:
        return stripped
    for column in GRADE_CATEGORICAL_FEATURES:
        if stripped == column or stripped.startswith(f"{column}_"):
            return column
    raise ValueError(f"grade SHAP column {encoded} does not map to a model input")


def _payload(
    model_name: str,
    base_value: float,
    names: list[str],
    row: pd.Series,
    shap_values: np.ndarray,
) -> dict[str, Any]:
    entries = [
        {
            "name": name,
            "value": _json_value(row[name]),
            "shap": _json_number(shap_values[index]),
        }
        for index, name in enumerate(names)
    ]
    entries.sort(key=lambda item: (-abs(float(item["shap"] or 0.0)), str(item["name"])))
    return {"model": model_name, "base_value": base_value, "features": entries}


def _row_key(record: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(record[name] for name in ROW_KEYS)


def _json_number(value: Any) -> float | None:
    number = _json_value(value)
    if isinstance(number, (int, float)):
        return float(number)
    return None


def _json_value(value: Any) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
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


def empty_scores() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "tm_player_id": pl.Utf8,
            "transfer_date": pl.Date,
            "from_tm_club_id": pl.Utf8,
            "to_tm_club_id": pl.Utf8,
            "player_id": pl.Utf8,
            "competition_id": pl.Utf8,
            "season": pl.Int64,
            "direction": pl.Utf8,
            "fee_kind": pl.Utf8,
            "fee_eur": pl.Float64,
            "pred_fee_eur": pl.Float64,
            "ex_ante_surplus_eur": pl.Float64,
            "fee_avoided_eur": pl.Float64,
            "composite_surplus": pl.Float64,
            "ex_post_grade": pl.Utf8,
            "shap_explanation": pl.Utf8,
        }
    )
