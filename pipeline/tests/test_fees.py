"""In-memory checks for the ex-ante fee split and leak-free features. No Postgres."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import mean_absolute_error

from fees.dataset import LABEL_COLUMN, ROW_KEYS, build_labeled_frame, split_labeled
from fees.train import fit_year
from resolve.entity_matcher import REVIEW_ACCEPTED, REVIEW_QUARANTINED, SOURCE_TM

AS_OF = date(2026, 12, 18)


def test_training_fees_stay_before_t_and_validation_is_year_t():
    labeled = _labeled(_history())
    train, validation = split_labeled(labeled, 2024)
    assert train.filter(pl.col("season") >= 2024).is_empty()
    assert validation.filter(pl.col("season") != 2024).is_empty()
    assert validation.height == 2
    assert set(train.get_column("season").unique().to_list()) <= {2021, 2022, 2023}


def test_a_later_transfer_year_does_not_change_training_keys():
    tables = _history()
    before, _ = split_labeled(_labeled(tables), 2024)
    later = _transfer(
        tm_player_id="later",
        player_id="later",
        transfer_date=date(2025, 3, 1),
        fee_eur=2_000_000,
    )
    leaked = {
        **tables,
        "transfers": pl.concat([tables["transfers"], pl.DataFrame([later])], how="diagonal_relaxed"),
        "players": pl.concat(
            [tables["players"], pl.DataFrame([_player(player_id="later")])],
            how="diagonal_relaxed",
        ),
        "source_ids": pl.concat(
            [tables["source_ids"], pl.DataFrame([_source(player_id="later", tm_player_id="later")])],
            how="diagonal_relaxed",
        ),
    }
    after, _ = split_labeled(_labeled(leaked), 2024)
    assert before.select(list(ROW_KEYS)).equals(after.select(list(ROW_KEYS)))


def test_a_valuation_on_or_after_transfer_date_does_not_enter_the_feature():
    tables = _one_paid()
    tables["market_values"] = pl.DataFrame(
        [
            _value(as_of_date=date(2023, 6, 1), tm_market_value_eur=1_000_000),
            _value(as_of_date=date(2024, 7, 1), tm_market_value_eur=9_000_000),
            _value(as_of_date=date(2024, 8, 1), tm_market_value_eur=12_000_000),
        ]
    )
    row = _labeled(tables).row(0, named=True)
    assert row["tm_market_value_eur"] == 1_000_000


def test_a_current_profile_contract_stores_null_months():
    tables = _one_paid()
    tables["transfers"] = pl.DataFrame(
        [
            _transfer(
                contract_months_remaining=51,
                contract_source="snapshot_current",
            )
        ]
    )
    row = _labeled(tables).row(0, named=True)
    assert row["contract_months_remaining"] is None

    tables["transfers"] = pl.DataFrame(
        [_transfer(contract_months_remaining=18, contract_source="selling_club")]
    )
    kept = _labeled(tables).row(0, named=True)
    assert kept["contract_months_remaining"] == 18


def test_free_and_undisclosed_rows_stay_out_of_the_labeled_frame():
    tables = _history()
    extras = [
        _transfer(
            tm_player_id="free",
            player_id="free",
            transfer_date=date(2023, 1, 15),
            fee_eur=None,
            fee_kind="free",
        ),
        _transfer(
            tm_player_id="hidden",
            player_id="hidden",
            transfer_date=date(2023, 2, 15),
            fee_eur=None,
            fee_kind="undisclosed",
        ),
        _transfer(
            tm_player_id="open",
            player_id=None,
            transfer_date=date(2023, 3, 15),
            fee_eur=500_000,
        ),
        _transfer(
            tm_player_id="held",
            player_id="held",
            transfer_date=date(2023, 4, 15),
            fee_eur=750_000,
        ),
    ]
    tables["transfers"] = pl.concat(
        [tables["transfers"], pl.DataFrame(extras)],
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
                ]
            ),
        ],
        how="diagonal_relaxed",
    )
    labeled = _labeled(tables)
    ids = set(labeled.get_column("tm_player_id").to_list())
    assert "free" not in ids
    assert "hidden" not in ids
    assert "open" not in ids
    assert "held" not in ids
    assert labeled.filter(pl.col("fee_kind") != "fee").is_empty()


def test_mls_features_win_when_both_competitions_exist():
    tables = _one_paid()
    tables["features"] = pl.DataFrame(
        [
            _feature(competition_id="mlsnp", goals_added_per_90=0.01, general_position="ST"),
            _feature(competition_id="mls", goals_added_per_90=0.22, general_position="CM"),
        ]
    )
    row = _labeled(tables).row(0, named=True)
    assert row["goals_added_per_90"] == pytest.approx(0.22)
    assert row["position"] == "CM"


def test_inbound_row_keeps_null_goals_added():
    tables = _one_paid()
    tables["features"] = pl.DataFrame(schema=_feature_schema())
    row = _labeled(tables).row(0, named=True)
    assert row["direction"] == "in"
    assert row["goals_added_per_90"] is None
    assert row["age_years"] == 24


def test_validation_mae_is_scored_on_year_t_only(tmp_path):
    labeled = _fit_frame()
    train, validation = split_labeled(labeled, 2024)
    fitted = fit_year(train, validation, season=2024, tracking_uri=tmp_path.as_uri())
    expected = mean_absolute_error(fitted["val_fee"], fitted["val_pred"])
    train_mae = mean_absolute_error(fitted["train_fee"], fitted["train_pred"])
    assert fitted["mae_eur"] == pytest.approx(expected)
    assert fitted["mae_eur"] != pytest.approx(train_mae)
    assert validation.get_column("season").unique().to_list() == [2024]
    assert train.filter(pl.col("season") >= 2024).is_empty()
    assert labeled.filter(pl.col(LABEL_COLUMN).is_null()).is_empty()


def _labeled(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return build_labeled_frame(
        tables["transfers"],
        tables["players"],
        tables["source_ids"],
        tables["features"],
        tables["market_values"],
        as_of=AS_OF,
    )


def _history() -> dict[str, pl.DataFrame]:
    transfers = []
    players = []
    source_ids = []
    features = []
    values = []
    for year, fee in ((2021, 800_000), (2022, 900_000), (2023, 1_000_000), (2024, 1_200_000)):
        for suffix, bump in (("a", 0), ("b", 100_000)):
            player_id = f"{year}-{suffix}"
            transfers.append(
                _transfer(
                    tm_player_id=player_id,
                    player_id=player_id,
                    transfer_date=date(year, 7, 15),
                    fee_eur=fee + bump,
                )
            )
            players.append(_player(player_id=player_id, birth_date=date(year - 24, 1, 1)))
            source_ids.append(_source(player_id=player_id, tm_player_id=player_id))
            features.append(_feature(player_id=player_id, season=year))
            values.append(
                _value(
                    tm_player_id=player_id,
                    as_of_date=date(year, 1, 1),
                    tm_market_value_eur=fee,
                )
            )
    return {
        "transfers": pl.DataFrame(transfers),
        "players": pl.DataFrame(players),
        "source_ids": pl.DataFrame(source_ids),
        "features": pl.DataFrame(features),
        "market_values": pl.DataFrame(values),
    }


def _one_paid() -> dict[str, pl.DataFrame]:
    return {
        "transfers": pl.DataFrame([_transfer()]),
        "players": pl.DataFrame([_player()]),
        "source_ids": pl.DataFrame([_source()]),
        "features": pl.DataFrame([_feature()]),
        "market_values": pl.DataFrame([_value()]),
    }


def _fit_frame() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for year, fee in ((2021, 500_000), (2022, 700_000), (2023, 900_000), (2024, 3_000_000)):
        for index in range(20):
            rows.append(
                {
                    "tm_player_id": f"{year}-{index}",
                    "transfer_date": date(year, 6, 1),
                    "from_tm_club_id": "1",
                    "to_tm_club_id": "2",
                    "player_id": f"{year}-{index}",
                    "competition_id": "mls",
                    "season": year,
                    "fee_eur": fee + index * 1_000,
                    "fee_kind": "fee",
                    "label_log_fee": float(np.log1p(fee + index * 1_000)),
                    "age_years": 24.0,
                    "goals_added_per_90": 0.1,
                    "minutes": 900.0,
                    "shrunk": 0.0,
                    "tm_market_value_eur": float(fee),
                    "contract_months_remaining": None,
                    "position": "CM",
                    "direction": "in" if index % 2 == 0 else "out",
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
        "contract_months_remaining": 51,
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
        "minutes": 900,
        "goals_added_per_90": 0.15,
        "shrunk": False,
    }
    row.update(overrides)
    return row


def _value(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tm_player_id": "10",
        "as_of_date": date(2024, 1, 1),
        "tm_market_value_eur": 2_000_000,
    }
    row.update(overrides)
    return row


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
