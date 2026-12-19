"""In-memory checks for the ex-post grade window and leak-free surplus. No Postgres."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from grades.dataset import ROW_KEYS, build_grade_frame, split_grades
from grades.train import fit_year, surplus_scales, with_designation_bucket
from resolve.entity_matcher import REVIEW_ACCEPTED, REVIEW_QUARANTINED, SOURCE_TM

AS_OF = date(2026, 12, 19)


def test_free_undisclosed_unresolved_and_outbound_rows_stay_out():
    tables = _one_closed()
    extras = [
        _transfer(
            tm_player_id="free",
            player_id="free",
            fee_eur=None,
            fee_kind="free",
        ),
        _transfer(
            tm_player_id="hidden",
            player_id="hidden",
            fee_eur=None,
            fee_kind="undisclosed",
        ),
        _transfer(tm_player_id="open", player_id=None),
        _transfer(
            tm_player_id="held",
            player_id="held",
        ),
        _transfer(
            tm_player_id="sold",
            player_id="sold",
            from_tm_club_id="1",
            to_tm_club_id="99",
            from_competition_id="mls",
            to_competition_id=None,
        ),
    ]
    tables["transfers"] = pl.concat(
        [tables["transfers"], pl.DataFrame(extras)],
        how="diagonal_relaxed",
    )
    tables["players"] = pl.concat(
        [
            tables["players"],
            pl.DataFrame(
                [
                    _player(player_id="free"),
                    _player(player_id="hidden"),
                    _player(player_id="held"),
                    _player(player_id="sold"),
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    tables["source_ids"] = pl.concat(
        [
            tables["source_ids"],
            pl.DataFrame(
                [
                    _source(player_id="free", tm_player_id="free"),
                    _source(player_id="hidden", tm_player_id="hidden"),
                    _source(
                        player_id="held",
                        tm_player_id="held",
                        review_status=REVIEW_QUARANTINED,
                    ),
                    _source(player_id="sold", tm_player_id="sold"),
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    grades = _grades(tables)
    ids = set(grades.get_column("tm_player_id").to_list())
    assert ids == {"10"}
    assert grades.filter(pl.col("direction") == "out").is_empty()


def test_an_open_eighteen_month_window_stays_out():
    tables = _one_closed()
    tables["transfers"] = pl.DataFrame([_transfer(transfer_date=date(2025, 7, 1))])
    tables["stats"] = pl.concat(
        [
            tables["stats"],
            pl.DataFrame([_stat(season=2026, goals_added=1.0)]),
        ],
        how="diagonal_relaxed",
    )
    assert _grades(tables).is_empty()


def test_a_salary_release_after_the_window_does_not_change_cost():
    tables = _one_closed()
    tables["salaries"] = pl.DataFrame(
        [
            _salary(mlspa_release="2024-09-13", guaranteed_compensation=200_000.0),
            _salary(
                season=2025,
                mlspa_release="2025-05-23",
                guaranteed_compensation=250_000.0,
            ),
            _salary(
                season=2025,
                mlspa_release="2026-04-16",
                guaranteed_compensation=9_000_000.0,
            ),
        ]
    )
    row = _grades(tables).row(0, named=True)
    assert row["guaranteed_compensation"] == pytest.approx(450_000.0)


def test_a_pre_2024_designation_stays_unknown():
    tables = _one_closed()
    tables["transfers"] = pl.DataFrame([_transfer(transfer_date=date(2022, 7, 1))])
    tables["stats"] = pl.DataFrame(
        [
            _stat(season=2022, goals_added=1.2),
            _stat(season=2023, goals_added=0.8),
        ]
    )
    tables["salaries"] = pl.DataFrame(
        [
            _salary(
                season=2022,
                mlspa_release="2022-09-02",
                roster_designation="dp",
                guaranteed_compensation=300_000.0,
            )
        ]
    )
    tables["market_values"] = pl.DataFrame(
        [_value(as_of_date=date(2023, 10, 1), tm_market_value_eur=1_800_000)]
    )
    row = _grades(tables).row(0, named=True)
    assert row["roster_designation"] == "dp"
    assert row["designation_known"] is False


def test_year_t_outcomes_do_not_change_training_keys_or_z_score_scales(tmp_path):
    grades = _history_grades()
    train, validation = split_grades(grades, 2024)
    fitted = fit_year(train, validation, season=2024, tracking_uri=tmp_path.as_uri())
    changed = grades.with_columns(
        pl.when(pl.col("season") == 2024)
        .then(pl.col("actual_gplus") + 5.0)
        .otherwise(pl.col("actual_gplus"))
        .alias("actual_gplus"),
        pl.when(pl.col("season") == 2024)
        .then(pl.col("resale_delta_eur") + 2_000_000.0)
        .otherwise(pl.col("resale_delta_eur"))
        .alias("resale_delta_eur"),
    )
    train_after, validation_after = split_grades(changed, 2024)
    refit = fit_year(
        train_after,
        validation_after,
        season=2024,
        tracking_uri=tmp_path.as_uri(),
    )
    assert train.select(list(ROW_KEYS)).equals(train_after.select(list(ROW_KEYS)))
    assert fitted["scales"] == refit["scales"]
    assert train.filter(pl.col("season") >= 2024).is_empty()
    assert validation.get_column("season").unique().to_list() == [2024]


def test_a_market_value_before_month_twelve_does_not_become_the_resale_value():
    tables = _one_closed()
    tables["market_values"] = pl.DataFrame(
        [
            _value(as_of_date=date(2025, 1, 1), tm_market_value_eur=9_000_000),
            _value(as_of_date=date(2025, 8, 1), tm_market_value_eur=2_200_000),
            _value(as_of_date=date(2026, 3, 1), tm_market_value_eur=8_000_000),
        ]
    )
    row = _grades(tables).row(0, named=True)
    assert row["resale_value_eur"] == pytest.approx(2_200_000)
    assert row["resale_delta_eur"] == pytest.approx(700_000)


def test_actual_gplus_uses_only_buying_club_mls_regular_season_totals():
    tables = _one_closed()
    tables["stats"] = pl.DataFrame(
        [
            _stat(season=2024, goals_added=1.5),
            _stat(season=2025, goals_added=2.0),
            _stat(season=2024, team_id="team-other", asa_team_id="asa-other", goals_added=9.0),
            _stat(season=2024, competition_id="mlsnp", goals_added=8.0),
            _stat(season=2024, stage_name="Playoffs", goals_added=7.0),
            _stat(season=2026, goals_added=6.0),
        ]
    )
    row = _grades(tables).row(0, named=True)
    assert row["actual_gplus"] == pytest.approx(3.5)


def test_intra_mls_paid_arrivals_are_graded():
    tables = _one_closed()
    tables["transfers"] = pl.DataFrame(
        [
            _transfer(
                from_tm_club_id="2",
                from_competition_id="mls",
                to_competition_id="mls",
            )
        ]
    )
    row = _grades(tables).row(0, named=True)
    assert row["direction"] == "intra"


def test_a_paid_sale_inside_the_window_overrides_market_value():
    tables = _one_closed()
    tables["transfers"] = pl.concat(
        [
            tables["transfers"],
            pl.DataFrame(
                [
                    _transfer(
                        transfer_date=date(2025, 8, 15),
                        from_tm_club_id="1",
                        to_tm_club_id="77",
                        from_competition_id="mls",
                        to_competition_id=None,
                        fee_eur=4_000_000,
                    )
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    row = _grades(tables).row(0, named=True)
    assert row["resale_value_eur"] == pytest.approx(4_000_000)


def test_a_later_sale_after_the_buying_spell_ended_does_not_become_resale():
    tables = _one_closed()
    tables["transfers"] = pl.concat(
        [
            tables["transfers"],
            pl.DataFrame(
                [
                    _transfer(
                        transfer_date=date(2025, 1, 10),
                        from_tm_club_id="1",
                        to_tm_club_id="88",
                        from_competition_id="mls",
                        to_competition_id=None,
                        fee_eur=None,
                        fee_kind="free",
                    ),
                    _transfer(
                        transfer_date=date(2025, 6, 30),
                        from_tm_club_id="88",
                        to_tm_club_id="1",
                        from_competition_id=None,
                        to_competition_id="mls",
                        fee_eur=None,
                        fee_kind="free",
                    ),
                    _transfer(
                        transfer_date=date(2025, 8, 15),
                        from_tm_club_id="1",
                        to_tm_club_id="77",
                        from_competition_id="mls",
                        to_competition_id=None,
                        fee_eur=4_000_000,
                    ),
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    row = _grades(tables).row(0, named=True)
    assert row["resale_value_eur"] == pytest.approx(1_800_000)
    assert row["resale_delta_eur"] == pytest.approx(300_000)


def _grades(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return build_grade_frame(
        tables["transfers"],
        tables["players"],
        tables["source_ids"],
        tables["teams"],
        tables["stats"],
        tables["salaries"],
        tables["market_values"],
        as_of=AS_OF,
    )


def _history_grades() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for year, gplus, delta in (
        (2021, 1.0, 100_000.0),
        (2022, 1.5, 200_000.0),
        (2023, 2.0, 300_000.0),
        (2024, 0.5, -100_000.0),
    ):
        for index in range(8):
            rows.append(
                {
                    "tm_player_id": f"{year}-{index}",
                    "transfer_date": date(year, 7, 1),
                    "from_tm_club_id": "99",
                    "to_tm_club_id": "1",
                    "player_id": f"{year}-{index}",
                    "competition_id": "mls",
                    "season": year,
                    "direction": "in",
                    "fee_eur": 1_000_000.0 + index * 10_000,
                    "age_years": 24.0,
                    "position": "CM",
                    "guaranteed_compensation": 250_000.0 + index * 1_000,
                    "roster_designation": "tam" if year >= 2024 else None,
                    "designation_known": year >= 2024,
                    "actual_gplus": gplus + index * 0.05,
                    "resale_value_eur": 1_000_000.0 + delta,
                    "resale_delta_eur": delta + index * 1_000,
                    "resale_missing": False,
                }
            )
    return with_designation_bucket(pl.DataFrame(rows)).drop("designation_bucket")


def _one_closed() -> dict[str, pl.DataFrame]:
    return {
        "transfers": pl.DataFrame([_transfer()]),
        "players": pl.DataFrame([_player()]),
        "source_ids": pl.DataFrame([_source()]),
        "teams": pl.DataFrame(
            [
                _team(),
                _team(team_id="team-other", asa_team_id="asa-other", tm_club_id="2"),
            ]
        ),
        "stats": pl.DataFrame(
            [
                _stat(season=2024, goals_added=1.5),
                _stat(season=2025, goals_added=2.0),
            ]
        ),
        "salaries": pl.DataFrame(
            [
                _salary(mlspa_release="2024-09-13", roster_designation="u22_initiative"),
                _salary(season=2025, mlspa_release="2025-05-23", guaranteed_compensation=220_000.0),
            ]
        ),
        "market_values": pl.DataFrame([_value()]),
    }


def _transfer(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tm_player_id": "10",
        "player_id": "p10",
        "transfer_date": date(2024, 7, 1),
        "from_tm_club_id": "99",
        "to_tm_club_id": "1",
        "from_competition_id": None,
        "to_competition_id": "mls",
        "competition_id": "mls",
        "fee_eur": 1_500_000,
        "fee_kind": "fee",
    }
    row.update(overrides)
    return row


def _player(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "player_id": "p10",
        "birth_date": date(2000, 1, 15),
        "primary_position": "CM",
    }
    row.update(overrides)
    return row


def _source(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source": SOURCE_TM,
        "source_player_id": "10",
        "player_id": "p10",
        "review_status": REVIEW_ACCEPTED,
    }
    if "tm_player_id" in overrides:
        row["source_player_id"] = overrides.pop("tm_player_id")
    row.update(overrides)
    return row


def _team(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "team_id": "team-1",
        "asa_team_id": "asa-1",
        "tm_club_id": "1",
    }
    row.update(overrides)
    return row


def _stat(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "player_id": "p10",
        "team_id": "team-1",
        "asa_team_id": "asa-1",
        "competition_id": "mls",
        "season": 2024,
        "stage_name": "Regular Season",
        "entity": "player",
        "general_position": "CM",
        "minutes": 1800,
        "goals_added": 1.5,
    }
    row.update(overrides)
    return row


def _salary(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "player_id": "p10",
        "asa_team_id": "asa-1",
        "team_id": "team-1",
        "season": 2024,
        "mlspa_release": "2024-09-13",
        "guaranteed_compensation": 200_000.0,
        "roster_designation": None,
    }
    row.update(overrides)
    return row


def _value(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tm_player_id": "10",
        "as_of_date": date(2025, 9, 1),
        "tm_market_value_eur": 1_800_000,
    }
    row.update(overrides)
    return row


def test_training_scales_ignore_validation_rows():
    grades = _history_grades()
    train, validation = split_grades(grades, 2024)
    train_ready = with_designation_bucket(train).with_columns(
        (pl.col("actual_gplus") - 1.0).alias("production_surplus")
    )
    scales = surplus_scales(train_ready)
    leaked = pl.concat(
        [
            train_ready,
            with_designation_bucket(validation).with_columns(
                pl.lit(99.0).alias("production_surplus")
            ),
        ]
    )
    assert surplus_scales(train_ready) == scales
    assert surplus_scales(leaked) != scales
