"""In-memory checks for the U21 quantile split. No Postgres."""

from __future__ import annotations

import polars as pl
import pytest
from sklearn.metrics import mean_pinball_loss

from ingest.schemas import ACTION_COLUMN, OUTFIELD_ACTIONS
from potential.dataset import LABEL_SEASON, build_labeled_frame, split_labeled
from potential.train import fit_horizon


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
    return row
