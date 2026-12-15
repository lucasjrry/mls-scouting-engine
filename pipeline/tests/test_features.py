"""In-memory checks for season-ahead rates and shrinkage. No Postgres."""

from __future__ import annotations

from datetime import date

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


def test_age_curve_follows_age_and_ignores_the_as_of_season():
    anchors = [
        _stat(
            player_id=f"age-{age}",
            minutes=900,
            goals_added=float(age),
            birth_date=_born(age),
        )
        for age in range(18, 26)
    ]
    mover = [
        _stat(player_id="mover", season=2023, minutes=100, goals_added=1.0, birth_date=_born(24)),
        _stat(player_id="mover", season=2024, minutes=400, goals_added=2.0, birth_date=_born(24)),
    ]
    base = pl.DataFrame([*anchors, *mover])
    leaked = pl.concat(
        [
            base,
            pl.DataFrame(
                [
                    _stat(
                        player_id="age-18",
                        season=2025,
                        minutes=2000,
                        goals_added=200.0,
                        birth_date=_born(18),
                    )
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    before = build_features(base).filter(pl.col("season") == 2025)
    after = build_features(leaked).filter(pl.col("season") == 2025)
    youngest = _row(before, "age-18")
    assert youngest["age_years"] == 18
    assert youngest["birth_year"] == 2006
    assert youngest["age_curve_per_90"] == pytest.approx(1.8)
    assert youngest["age_curve_delta"] == pytest.approx(0.0)
    assert _row(after, "age-18")["age_curve_per_90"] == pytest.approx(youngest["age_curve_per_90"])
    assert _row(after, "mover")["mls_minutes"] == 400
    assert _row(after, "mover")["mls_minutes_prev"] == 100
    assert _row(after, "mover")["mls_minutes_velocity"] == 300


def test_sparse_position_uses_the_position_mean():
    features = build_features(
        pl.DataFrame(
            [
                _stat(
                    player_id="young",
                    minutes=900,
                    goals_added=10.0,
                    general_position="ST",
                    birth_date=_born(20),
                ),
                _stat(
                    player_id="older",
                    minutes=900,
                    goals_added=30.0,
                    general_position="ST",
                    birth_date=_born(30),
                ),
            ]
        )
    )
    young = _row(features.filter(pl.col("season") == 2025), "young")
    assert young["age_curve_per_90"] == pytest.approx(2.0)
    assert young["age_curve_delta"] == pytest.approx(-1.0)


def test_missing_birth_date_leaves_age_and_delta_null():
    row = _row(build_features(pl.DataFrame([_stat()])), "p1")
    assert row["age_years"] is None
    assert row["birth_year"] is None
    assert row["age_curve_per_90"] is None
    assert row["age_curve_delta"] is None


def test_direct_mls_debut_velocity_is_the_debut_minutes():
    row = _row(
        build_features(
            pl.DataFrame(
                [
                    _stat(player_id="debut", minutes=800, goals_added=4.0),
                    _stat(player_id="mls-prior", season=2023, minutes=900, goals_added=1.0),
                    _stat(
                        player_id="reserve",
                        competition_id="mlsnp",
                        season=2023,
                        minutes=900,
                        goals_added=1.0,
                    ),
                    _stat(
                        player_id="reserve",
                        competition_id="mlsnp",
                        season=2024,
                        minutes=900,
                        goals_added=1.0,
                    ),
                ]
            )
        ),
        "debut",
    )
    assert row["mls_minutes"] == 800
    assert row["mls_minutes_prev"] == 0
    assert row["mls_minutes_velocity"] == 800
    assert row["mlsnp_minutes"] == 0
    assert row["mlsnp_minutes_prev"] == 0
    assert row["mlsnp_minutes_velocity"] == 0


def test_mlsnp_then_mls_keeps_both_minute_series():
    row = _row(
        build_features(
            pl.DataFrame(
                [
                    _stat(
                        player_id="promo",
                        competition_id="mlsnp",
                        season=2023,
                        minutes=900,
                        goals_added=3.0,
                    ),
                    _stat(
                        player_id="promo",
                        competition_id="mls",
                        season=2024,
                        minutes=600,
                        goals_added=4.0,
                    ),
                    _stat(player_id="mls-prior", season=2023, minutes=900, goals_added=1.0),
                    _stat(
                        player_id="reserve-now",
                        competition_id="mlsnp",
                        season=2024,
                        minutes=900,
                        goals_added=1.0,
                    ),
                ]
            )
        ).filter(pl.col("season") == 2025),
        "promo",
    )
    assert row["competition_id"] == "mls"
    assert row["mls_minutes"] == 600
    assert row["mls_minutes_prev"] == 0
    assert row["mls_minutes_velocity"] == 600
    assert row["mlsnp_minutes"] == 0
    assert row["mlsnp_minutes_prev"] == 900
    assert row["mlsnp_minutes_velocity"] == -900


def test_velocity_before_the_extract_is_null():
    row = _row(
        build_features(
            pl.DataFrame([_stat(player_id="early", season=2018, minutes=500, goals_added=2.0)])
        ),
        "early",
    )
    assert row["feature_season"] == 2018
    assert row["mls_minutes"] == 500
    assert row["mls_minutes_prev"] is None
    assert row["mls_minutes_velocity"] is None
    assert row["mlsnp_minutes"] is None
    assert row["mlsnp_minutes_prev"] is None
    assert row["mlsnp_minutes_velocity"] is None


def test_mlsnp_before_it_is_observed_stays_null():
    features = build_features(
        pl.DataFrame(
            [
                _stat(player_id="senior", season=2021, minutes=1000, goals_added=2.0),
                _stat(player_id="senior", season=2022, minutes=1200, goals_added=3.0),
                _stat(
                    player_id="reserve",
                    competition_id="mlsnp",
                    season=2022,
                    minutes=700,
                    goals_added=1.0,
                ),
            ]
        )
    )
    senior = _row(features.filter(pl.col("season") == 2023), "senior")
    assert senior["mls_minutes"] == 1200
    assert senior["mls_minutes_prev"] == 1000
    assert senior["mls_minutes_velocity"] == 200
    assert senior["mlsnp_minutes"] == 0
    assert senior["mlsnp_minutes_prev"] is None
    assert senior["mlsnp_minutes_velocity"] is None

    reserve = _row(features.filter(pl.col("season") == 2023), "reserve")
    assert reserve["mlsnp_minutes"] == 700
    assert reserve["mlsnp_minutes_prev"] is None
    assert reserve["mlsnp_minutes_velocity"] is None

    early = _row(features.filter(pl.col("season") == 2022), "senior")
    assert early["mlsnp_minutes"] is None
    assert early["mlsnp_minutes_velocity"] is None


def _born(age: int, season: int = 2024) -> date:
    return date(season - age, 1, 1)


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
