"""In-memory checks for season-ahead rates and shrinkage. No Postgres."""

from __future__ import annotations

import polars as pl
import pytest

from features.rates import MINUTES_THRESHOLD, build_features
from ingest.normalize import GOALS_ADDED_ACTION_COLUMNS


def test_season_t_does_not_change_the_feature_or_the_prior():
    base = pl.DataFrame(
        [
            _stat(player_id="wide", season=2024, minutes=900, goals_added=9.0),
            _stat(player_id="low", season=2024, minutes=90, goals_added=1.8),
        ]
    )
    leaked = pl.concat(
        [
            base,
            pl.DataFrame([_stat(player_id="wide", season=2025, minutes=2000, goals_added=200.0)]),
        ],
        how="diagonal_relaxed",
    )
    before = build_features(base).filter(pl.col("season") == 2025).sort("player_id")
    after = build_features(leaked).filter(pl.col("season") == 2025).sort("player_id")
    assert before.equals(after)
    wide = after.filter(pl.col("player_id") == "wide").row(0, named=True)
    assert wide["minutes"] == 900
    assert wide["goals_added_per_90_raw"] == pytest.approx(0.9)
    assert wide["feature_season"] == 2024


def test_two_clubs_are_summed_before_the_per_90():
    features = build_features(
        pl.DataFrame(
            [
                _stat(minutes=300, goals_added=3.0, general_position="CB"),
                _stat(minutes=200, goals_added=2.0, general_position="ST"),
                _stat(
                    minutes=1000,
                    goals_added=50.0,
                    general_position="ST",
                    stage_name="Playoffs",
                ),
            ]
        )
    ).filter(pl.col("season") == 2025)
    assert features.height == 1
    row = features.row(0, named=True)
    assert row["minutes"] == 500
    assert row["general_position"] == "CB"
    assert row["goals_added_per_90_raw"] == pytest.approx(0.9)
    assert row["goals_added_per_90"] == pytest.approx(0.9)
    assert row["shrunk"] is False


def test_full_minutes_keep_the_raw_rate():
    features = build_features(
        pl.DataFrame(
            [
                _stat(player_id="full", minutes=450, goals_added=0.0),
                _stat(player_id="anchor", minutes=900, goals_added=18.0),
            ]
        )
    )
    full = features.filter(
        (pl.col("player_id") == "full") & (pl.col("season") == 2025)
    ).row(0, named=True)
    assert full["goals_added_per_90_raw"] == pytest.approx(0.0)
    assert full["prior_goals_added_per_90"] == pytest.approx(1.2)
    assert full["goals_added_per_90"] == pytest.approx(0.0)
    assert full["shrunk"] is False
    assert full["minutes"] == MINUTES_THRESHOLD


def test_short_minutes_shrink_toward_the_same_position_and_competition():
    features = build_features(
        pl.DataFrame(
            [
                _stat(
                    player_id="cb_anchor",
                    minutes=900,
                    goals_added=9.0,
                    goals_added_dribbling=4.5,
                    general_position="CB",
                ),
                _stat(
                    player_id="cb_low",
                    minutes=90,
                    goals_added=1.8,
                    goals_added_dribbling=0.9,
                    general_position="CB",
                ),
                _stat(
                    player_id="st_anchor",
                    minutes=900,
                    goals_added=18.0,
                    general_position="ST",
                ),
                _stat(
                    player_id="st_low",
                    minutes=90,
                    goals_added=0.0,
                    general_position="ST",
                ),
                _stat(
                    player_id="other_anchor",
                    competition_id="mlsnp",
                    minutes=900,
                    goals_added=0.0,
                    general_position="CB",
                ),
                _stat(
                    player_id="other_low",
                    competition_id="mlsnp",
                    minutes=90,
                    goals_added=0.9,
                    general_position="CB",
                ),
            ]
        )
    ).filter(pl.col("season") == 2025)

    cb_low = _row(features, "cb_low")
    assert cb_low["goals_added_per_90_raw"] == pytest.approx(1.8)
    assert cb_low["prior_goals_added_per_90"] == pytest.approx(0.9)
    assert cb_low["goals_added_per_90"] == pytest.approx(1.05)
    assert cb_low["goals_added_dribbling_per_90"] == pytest.approx(0.525)
    assert cb_low["goals_added_claiming_per_90"] is None
    assert cb_low["shrunk"] is True

    st_low = _row(features, "st_low")
    assert st_low["prior_goals_added_per_90"] == pytest.approx(1.8)
    assert st_low["goals_added_per_90"] == pytest.approx(1.5)

    other_low = _row(features, "other_low")
    assert other_low["prior_goals_added_per_90"] == pytest.approx(0.0)
    assert other_low["goals_added_per_90"] == pytest.approx(0.15)


def test_missing_prior_season_produces_no_row():
    features = build_features(
        pl.DataFrame([_stat(player_id="old", season=2023, minutes=900, goals_added=9.0)])
    )
    assert features.filter(
        (pl.col("player_id") == "old") & (pl.col("season") == 2025)
    ).is_empty()
    kept = features.filter(pl.col("season") == 2024)
    assert kept.height == 1
    assert kept["feature_season"].to_list() == [2023]


def _row(features: pl.DataFrame, player_id: str) -> dict[str, object]:
    return features.filter(pl.col("player_id") == player_id).row(0, named=True)


def _stat(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "player_id": "p1",
        "competition_id": "mls",
        "entity": "player",
        "season": 2024,
        "stage_name": "Regular Season",
        "general_position": "CB",
        "minutes": 900,
        "goals_added": 9.0,
    }
    for column in GOALS_ADDED_ACTION_COLUMNS:
        row[column] = None
    row.update(overrides)
    return row
