"""In-memory checks for transfer scoring, letter cuts, and SHAP. No Postgres."""

from __future__ import annotations

import json
import math
from datetime import date

import polars as pl
import pytest

from fees.dataset import ROW_KEYS, build_free_arrival_frame, build_labeled_frame
from grades.dataset import split_grades
from grades.train import (
    fit_expected,
    predict_expected,
    score_surplus,
    with_designation_bucket,
)
from resolve.entity_matcher import REVIEW_ACCEPTED, REVIEW_QUARANTINED, SOURCE_TM
from transfer_scores.dataset import letter_cuts
from transfer_scores.score import fee_training_rows, score_transfers, score_year

AS_OF = date(2026, 12, 19)


def test_free_arrivals_are_scored_and_stay_out_of_the_fee_training_label():
    paid, free, grades = _score_frames()
    scored = score_transfers(paid, free, grades)
    free_row = scored.filter(pl.col("tm_player_id") == "free-in").row(0, named=True)
    train = fee_training_rows(paid, 2024)
    assert free_row["fee_kind"] == "free"
    assert free_row["pred_fee_eur"] is not None
    assert train.filter(pl.col("fee_kind") == "free").is_empty()
    assert "free-in" not in set(train.get_column("tm_player_id").to_list())


def test_undisclosed_fees_and_free_outbound_moves_stay_out():
    tables = _history_tables()
    tables["transfers"] = pl.concat(
        [
            tables["transfers"],
            pl.DataFrame(
                [
                    _transfer(
                        tm_player_id="hidden",
                        player_id="hidden",
                        fee_eur=None,
                        fee_kind="undisclosed",
                    ),
                    _transfer(
                        tm_player_id="free-out",
                        player_id="free-out",
                        transfer_date=date(2024, 8, 1),
                        from_tm_club_id="1",
                        to_tm_club_id="99",
                        from_competition_id="mls",
                        to_competition_id=None,
                        fee_eur=None,
                        fee_kind="free",
                    ),
                    _transfer(
                        tm_player_id="held",
                        player_id="held",
                        fee_eur=1_200_000,
                    ),
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    tables["players"] = pl.concat(
        [
            tables["players"],
            pl.DataFrame(
                [
                    _player(player_id="hidden"),
                    _player(player_id="free-out"),
                    _player(player_id="held"),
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
                    _source(player_id="hidden", tm_player_id="hidden"),
                    _source(player_id="free-out", tm_player_id="free-out"),
                    _source(
                        player_id="held",
                        tm_player_id="held",
                        review_status=REVIEW_QUARANTINED,
                    ),
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    paid = _paid(tables)
    free = _free(tables)
    ids = set(paid.get_column("tm_player_id").to_list()) | set(free.get_column("tm_player_id").to_list())
    assert "hidden" not in ids
    assert "free-out" not in ids
    assert "held" not in ids
    scored = score_transfers(paid, free, _grade_history())
    scored_ids = set(scored.get_column("tm_player_id").to_list())
    assert "hidden" not in scored_ids
    assert "free-out" not in scored_ids
    assert "held" not in scored_ids


def test_a_fee_fit_for_year_t_uses_only_paid_years_before_t():
    paid, free, grades = _score_frames()
    train = fee_training_rows(paid, 2024)
    scored = score_year(paid, free, grades, 2024)
    assert train.filter(pl.col("season") >= 2024).is_empty()
    assert set(train.get_column("season").unique().to_list()) <= {2021, 2022, 2023}
    assert scored.filter(pl.col("season") != 2024).is_empty()
    changed = paid.with_columns(
        pl.when(pl.col("season") == 2024)
        .then(pl.col("fee_eur") + 5_000_000)
        .otherwise(pl.col("fee_eur"))
        .alias("fee_eur")
    )
    assert fee_training_rows(changed, 2024).select(list(ROW_KEYS)).equals(train.select(list(ROW_KEYS)))


def test_letter_cuts_ignore_year_t_composites():
    grades = _grade_history()
    train, validation = split_grades(grades, 2024)
    train_ready = with_designation_bucket(train)
    model = fit_expected(train_ready)
    train_scored = score_surplus(
        train_ready,
        predict_expected(model, train_ready),
        scale_from=None,
    )
    cuts = letter_cuts(train_scored.get_column("composite_surplus"))
    changed = grades.with_columns(
        pl.when(pl.col("season") == 2024)
        .then(pl.col("actual_gplus") + 8.0)
        .otherwise(pl.col("actual_gplus"))
        .alias("actual_gplus")
    )
    train_after, _validation_after = split_grades(changed, 2024)
    train_ready_after = with_designation_bucket(train_after)
    model_after = fit_expected(train_ready_after)
    train_scored_after = score_surplus(
        train_ready_after,
        predict_expected(model_after, train_ready_after),
        scale_from=None,
    )
    assert letter_cuts(train_scored_after.get_column("composite_surplus")) == cuts
    assert validation.get_column("season").unique().to_list() == [2024]


def test_open_outbound_and_free_rows_keep_a_null_grade():
    paid, free, grades = _score_frames()
    scored = score_transfers(paid, free, grades)
    opened = scored.filter(pl.col("tm_player_id") == "open-paid").row(0, named=True)
    outbound = scored.filter(pl.col("tm_player_id") == "paid-out").row(0, named=True)
    free_row = scored.filter(pl.col("tm_player_id") == "free-in").row(0, named=True)
    closed = scored.filter(pl.col("tm_player_id") == "2024-0").row(0, named=True)
    assert opened["ex_post_grade"] is None
    assert opened["composite_surplus"] is None
    assert outbound["ex_post_grade"] is None
    assert free_row["ex_post_grade"] is None
    assert closed["ex_post_grade"] in {"A+", "A", "B", "C", "D", "F"}
    assert closed["composite_surplus"] is not None


def test_a_free_row_stores_fee_avoided_equal_to_the_predicted_fee():
    paid, free, grades = _score_frames()
    row = score_transfers(paid, free, grades).filter(pl.col("tm_player_id") == "free-in").row(
        0, named=True
    )
    assert row["fee_eur"] is None
    assert row["fee_avoided_eur"] == row["pred_fee_eur"]
    assert row["ex_ante_surplus_eur"] == row["pred_fee_eur"]


def test_fee_shap_lists_every_input_and_is_json():
    paid, free, grades = _score_frames()
    row = score_transfers(paid, free, grades).filter(pl.col("tm_player_id") == "2024-0").row(
        0, named=True
    )
    payload = json.loads(row["shap_explanation"])
    encoded = json.dumps(payload, allow_nan=False)
    fee = json.loads(encoded)["fee"]
    assert fee["model"] == "fee"
    names = {item["name"] for item in fee["features"]}
    assert names == {
        "age_years",
        "goals_added_per_90",
        "minutes",
        "shrunk",
        "tm_market_value_eur",
        "contract_months_remaining",
        "position",
        "direction",
    }
    weights = [abs(item["shap"] or 0.0) for item in fee["features"]]
    assert weights == sorted(weights, reverse=True)
    contract = next(item for item in fee["features"] if item["name"] == "contract_months_remaining")
    assert contract["value"] is None
    reconstructed = math.expm1(fee["base_value"] + sum(item["shap"] or 0.0 for item in fee["features"]))
    assert reconstructed == pytest.approx(max(row["pred_fee_eur"], 0.0), rel=1e-6, abs=1e-4)


def _score_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    tables = _history_tables()
    return _paid(tables), _free(tables), _grade_history()


def _paid(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return build_labeled_frame(
        tables["transfers"],
        tables["players"],
        tables["source_ids"],
        tables["features"],
        tables["market_values"],
        as_of=AS_OF,
    )


def _free(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return build_free_arrival_frame(
        tables["transfers"],
        tables["players"],
        tables["source_ids"],
        tables["features"],
        tables["market_values"],
        as_of=AS_OF,
    )


def _history_tables() -> dict[str, pl.DataFrame]:
    transfers: list[dict[str, object]] = []
    players: list[dict[str, object]] = []
    source_ids: list[dict[str, object]] = []
    features: list[dict[str, object]] = []
    values: list[dict[str, object]] = []
    for year in (2021, 2022, 2023, 2024):
        for index in range(6):
            player_id = f"{year}-{index}"
            transfers.append(
                _transfer(
                    tm_player_id=player_id,
                    player_id=player_id,
                    transfer_date=date(year, 7, 1),
                    fee_eur=800_000 + index * 50_000 + year,
                )
            )
            players.append(_player(player_id=player_id))
            source_ids.append(_source(player_id=player_id, tm_player_id=player_id))
            features.append(_feature(player_id=player_id, season=year))
            values.append(_value(tm_player_id=player_id, as_of_date=date(year, 6, 1)))
        transfers.append(
            _transfer(
                tm_player_id=f"out-{year}",
                player_id=f"out-{year}",
                transfer_date=date(year, 8, 1),
                from_tm_club_id="1",
                to_tm_club_id="99",
                from_competition_id="mls",
                to_competition_id=None,
                fee_eur=1_500_000,
            )
        )
        players.append(_player(player_id=f"out-{year}"))
        source_ids.append(_source(player_id=f"out-{year}", tm_player_id=f"out-{year}"))
        features.append(_feature(player_id=f"out-{year}", season=year))
        values.append(_value(tm_player_id=f"out-{year}", as_of_date=date(year, 6, 1)))
    transfers.extend(
        [
            _transfer(
                tm_player_id="free-in",
                player_id="free-in",
                transfer_date=date(2024, 7, 15),
                fee_eur=None,
                fee_kind="free",
            ),
            _transfer(
                tm_player_id="paid-out",
                player_id="paid-out",
                transfer_date=date(2024, 8, 1),
                from_tm_club_id="1",
                to_tm_club_id="99",
                from_competition_id="mls",
                to_competition_id=None,
                fee_eur=2_000_000,
            ),
            _transfer(
                tm_player_id="open-paid",
                player_id="open-paid",
                transfer_date=date(2025, 7, 1),
                fee_eur=1_100_000,
            ),
        ]
    )
    for player_id, year in (("free-in", 2024), ("paid-out", 2024), ("open-paid", 2025)):
        players.append(_player(player_id=player_id))
        source_ids.append(_source(player_id=player_id, tm_player_id=player_id))
        features.append(_feature(player_id=player_id, season=year))
        values.append(_value(tm_player_id=player_id, as_of_date=date(year, 6, 1)))
    return {
        "transfers": pl.DataFrame(transfers),
        "players": pl.DataFrame(players),
        "source_ids": pl.DataFrame(source_ids),
        "features": pl.DataFrame(features),
        "market_values": pl.DataFrame(values),
    }


def _grade_history() -> pl.DataFrame:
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
    return pl.DataFrame(rows)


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
        "contract_months_remaining": 24,
        "contract_source": "snapshot_current",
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


def _feature(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "player_id": "p10",
        "competition_id": "mls",
        "entity": "player",
        "season": 2024,
        "general_position": "CM",
        "minutes": 1800,
        "goals_added_per_90": 0.12,
        "shrunk": False,
    }
    row.update(overrides)
    return row


def _value(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tm_player_id": "10",
        "as_of_date": date(2023, 6, 1),
        "tm_market_value_eur": 1_200_000,
    }
    row.update(overrides)
    return row
