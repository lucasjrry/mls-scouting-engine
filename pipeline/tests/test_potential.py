"""In-memory checks for the U21 quantile split and horizon-1 scores. No Postgres."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import mean_pinball_loss

from ingest.schemas import ACTION_COLUMN, OUTFIELD_ACTIONS
from potential.calibrate import apply_calibration, quantile_coverage, residual_shifts
from potential.dataset import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    LABEL_SEASON,
    build_labeled_frame,
    oldest_birth_year,
    split_labeled,
)
from potential.score import horizon_one_training, score_season, scoring_rows
from potential.train import fit_horizon, fit_quantiles, prediction_shifts


def test_training_labels_stay_before_t_and_validation_is_season_t():
    features = _history()
    horizon_one = build_labeled_frame(features, 1)
    train, validation = split_labeled(horizon_one, 2024)
    assert train.filter(pl.col("season") >= 2024).is_empty()
    assert train.filter(pl.col(LABEL_SEASON) >= 2024).is_empty()
    assert validation.filter(pl.col("season") != 2024).is_empty()
    assert validation.height == 1

    horizon_two = build_labeled_frame(features, 2)
    train_two, validation_two = split_labeled(horizon_two, 2024)
    assert train_two.filter(pl.col("season") >= 2024).is_empty()
    assert train_two.filter(pl.col(LABEL_SEASON) >= 2024).is_empty()
    assert train_two.get_column("season").to_list() == [2022]
    assert validation_two.filter(pl.col("season") != 2024).is_empty()
    assert validation_two.get_column(LABEL_SEASON).to_list() == [2025]
    assert horizon_one.filter(pl.col("entity") == "goalkeeper").is_empty()
    assert horizon_one.filter(pl.col("player_id") == "short").is_empty()
    assert horizon_one.filter(pl.col("player_id") == "veteran").is_empty()


def test_a_future_season_does_not_change_training_keys():
    features = _history()
    before, _ = split_labeled(build_labeled_frame(features, 1), 2024)
    leaked = pl.concat(
        [features, pl.DataFrame([_row(player_id="later", season=2027, age_years=18)])],
        how="diagonal_relaxed",
    )
    after, _ = split_labeled(build_labeled_frame(leaked, 1), 2024)
    keys = ["player_id", "competition_id", "entity", "season"]
    assert before.select(keys).equals(after.select(keys))


def test_pinball_is_scored_on_the_validation_rows_only(tmp_path):
    fitted = fit_horizon(
        *_split_constant_labels(),
        season=2024,
        horizon=1,
        tracking_uri=tmp_path.as_uri(),
    )
    for alpha, predicted in fitted["val_pred"].items():
        expected = mean_pinball_loss(fitted["val_label"], predicted, alpha=alpha)
        train_loss = mean_pinball_loss(
            fitted["train_label"],
            fitted["train_pred"][alpha],
            alpha=alpha,
        )
        assert fitted["pinball"][alpha] == pytest.approx(expected)
        assert fitted["pinball"][alpha] != pytest.approx(train_loss)


def test_birth_class_follows_the_year_the_season_ends():
    assert oldest_birth_year(2026) == 2003
    assert oldest_birth_year(2027) == 2004
    assert oldest_birth_year(2028) == 2005


def test_scoring_keeps_the_oldest_class_and_drops_the_prior_one():
    features = pl.DataFrame(
        [
            _row(player_id="class_2004", season=2027, age_years=23, birth_year=2004),
            _row(player_id="class_2003", season=2027, age_years=24, birth_year=2003),
            _row(player_id="undated", season=2027, age_years=18, birth_year=None),
            _row(
                player_id="keeper",
                season=2027,
                age_years=20,
                birth_year=2006,
                entity="goalkeeper",
            ),
        ]
    )
    ids = set(scoring_rows(features, 2027).get_column("player_id").to_list())
    assert ids == {"class_2004"}


def test_score_keeps_unlabeled_u21s_and_fits_only_earlier_labels():
    features = _score_frame()
    train = horizon_one_training(features, 2024)
    assert train.filter(pl.col("season") >= 2024).is_empty()
    assert train.filter(pl.col(LABEL_SEASON) >= 2024).is_empty()
    assert set(train.get_column(LABEL_COLUMN).unique().to_list()) == {0.0}

    scored = score_season(features, 2024)
    ids = set(scored.get_column("player_id").to_list())
    assert "keeper" not in ids
    assert "veteran" not in ids
    assert "prospect" in ids
    prospect = scored.filter(pl.col("player_id") == "prospect").row(0, named=True)
    assert prospect["pred_g_plus_p10"] <= prospect["pred_g_plus_p50"] <= prospect["pred_g_plus_p90"]
    assert prospect["upside_score"] == pytest.approx(
        prospect["pred_g_plus_p90"] - prospect["pred_g_plus_p50"]
    )
    assert prospect["upside_score"] >= 0


def test_crossed_quantiles_are_stored_in_order():
    ordered = apply_calibration(
        {0.1: np.array([0.30]), 0.5: np.array([0.10]), 0.9: np.array([0.20])},
        {0.1: 0.0, 0.5: 0.0, 0.9: 0.0},
    )
    assert ordered[0.1][0] == pytest.approx(0.10)
    assert ordered[0.5][0] == pytest.approx(0.20)
    assert ordered[0.9][0] == pytest.approx(0.30)
    assert ordered[0.9][0] - ordered[0.5][0] == pytest.approx(0.10)


def test_a_later_season_does_not_change_the_shift():
    features = _score_frame()
    before = _shifts_for(features, 2024)
    leaked = pl.concat(
        [
            features,
            pl.DataFrame(
                [_row(player_id="later", season=2027, age_years=18, goals_added_per_90_raw=50.0)]
            ),
        ],
        how="diagonal_relaxed",
    )
    after = _shifts_for(leaked, 2024)
    for alpha in before:
        assert after[alpha] == pytest.approx(before[alpha])
    train = horizon_one_training(leaked, 2024)
    assert train.filter(pl.col("season") >= 2024).is_empty()
    assert train.filter(pl.col(LABEL_SEASON) >= 2024).is_empty()


def test_coverage_is_the_share_at_or_below_the_prediction():
    labels = np.array([0.0, 1.0, 2.0, 3.0])
    predicted = np.array([1.0, 1.0, 1.0, 1.0])
    assert quantile_coverage(labels, predicted) == pytest.approx(0.5)
    short = np.ones(10)
    assert residual_shifts(short, {0.1: short, 0.5: short, 0.9: short}) == {
        0.1: 0.0,
        0.5: 0.0,
        0.9: 0.0,
    }


def _shifts_for(features: pl.DataFrame, season: int) -> dict[float, float]:
    train = horizon_one_training(features, season)
    boosters, categories = fit_quantiles(train)
    return prediction_shifts(train, boosters, categories)


def test_p50_shap_lists_every_feature_and_is_json():
    scored = score_season(_score_frame(), 2024)
    prospect = scored.filter(pl.col("player_id") == "prospect").row(0, named=True)
    payload = json.loads(prospect["shap_explanation"])
    encoded = json.dumps(payload, allow_nan=False)
    assert json.loads(encoded)["model"] == "p50"
    features = payload["features"]
    assert len(features) == len(FEATURE_COLUMNS)
    assert {item["name"] for item in features} == set(FEATURE_COLUMNS)
    weights = [abs(item["shap"] or 0.0) for item in features]
    assert weights == sorted(weights, reverse=True)
    curve = next(item for item in features if item["name"] == "age_curve_delta")
    assert curve["value"] is None


def _score_frame() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for index in range(40):
        player_id = f"fit-{index}"
        for season, age in ((2022, 19), (2023, 20), (2024, 21), (2025, 22)):
            rows.append(
                _row(
                    player_id=player_id,
                    season=season,
                    age_years=age,
                    goals_added_per_90_raw=0.0 if season < 2025 else 5.0,
                )
            )
    rows.append(
        _row(
            player_id="prospect",
            season=2024,
            age_years=19,
            minutes=100,
            age_curve_delta=None,
        )
    )
    rows.append(_row(player_id="keeper", season=2024, age_years=20, entity="goalkeeper"))
    rows.append(_row(player_id="veteran", season=2024, age_years=30))
    return pl.DataFrame(rows)


def _split_constant_labels() -> tuple[pl.DataFrame, pl.DataFrame]:
    rows: list[dict[str, object]] = []
    for index in range(40):
        player_id = f"fit-{index}"
        rows.append(_row(player_id=player_id, season=2022, age_years=19, goals_added_per_90_raw=0.0))
        rows.append(_row(player_id=player_id, season=2023, age_years=20, goals_added_per_90_raw=0.0))
        rows.append(_row(player_id=player_id, season=2024, age_years=21, goals_added_per_90_raw=0.0))
        rows.append(
            _row(
                player_id=player_id,
                season=2025,
                age_years=22,
                goals_added_per_90_raw=5.0,
            )
        )
    labeled = build_labeled_frame(pl.DataFrame(rows), 1)
    return split_labeled(labeled, 2024)


def _history() -> pl.DataFrame:
    rows = [
        _row(player_id="kid", season=season, age_years=age, goals_added_per_90_raw=raw)
        for season, age, raw in (
            (2022, 18, 0.1),
            (2023, 19, 0.2),
            (2024, 20, 0.3),
            (2025, 21, 0.4),
            (2026, 22, 0.5),
        )
    ]
    rows.append(
        _row(
            player_id="short",
            season=2024,
            age_years=20,
            minutes=200,
            goals_added_per_90_raw=1.0,
        )
    )
    rows.append(_row(player_id="short", season=2023, age_years=19, goals_added_per_90_raw=0.2))
    rows.append(_row(player_id="keeper", season=2023, age_years=20, entity="goalkeeper"))
    rows.append(_row(player_id="keeper", season=2024, age_years=21, entity="goalkeeper"))
    rows.append(_row(player_id="veteran", season=2023, age_years=28))
    rows.append(_row(player_id="veteran", season=2024, age_years=29))
    return pl.DataFrame(rows)


def _row(**overrides: object) -> dict[str, object]:
    season = int(overrides.get("season", 2024))
    row: dict[str, object] = {
        "player_id": "p1",
        "competition_id": "mls",
        "entity": "player",
        "season": season,
        "feature_season": season - 1,
        "general_position": "CM",
        "minutes": 900,
        "goals_added_per_90_raw": 0.1,
        "goals_added_per_90": 0.1,
        "age_years": 20,
        "age_curve_delta": 0.0,
        "mls_minutes": 900,
        "mls_minutes_prev": 0,
        "mls_minutes_velocity": 900,
        "mlsnp_minutes": 0,
        "mlsnp_minutes_prev": 0,
        "mlsnp_minutes_velocity": 0,
    }
    for action in OUTFIELD_ACTIONS:
        row[f"{ACTION_COLUMN[action]}_per_90"] = 0.0
    row.update(overrides)
    if "feature_season" not in overrides:
        row["feature_season"] = int(row["season"]) - 1
    if "birth_year" not in overrides:
        age = row["age_years"]
        row["birth_year"] = None if age is None else int(row["season"]) - int(age)
    return row
