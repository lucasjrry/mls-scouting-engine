"""Scrape transfer days replace a 1 July stand-in and keep real dates."""

from __future__ import annotations

from datetime import date

import polars as pl

from resolve.inputs import combine_transfer_facts, drop_july1_transfer_proxies


def test_july1_scrape_proxy_collapses_to_the_real_date():
    frame = _rows(
        [
            _move("10", date(2026, 7, 1), "scrape_current", fee=None),
            _move("10", date(2026, 12, 15), "scrape_current", fee=231400),
        ]
    )
    kept, dropped = drop_july1_transfer_proxies(frame)
    assert kept["transfer_date"].to_list() == [date(2026, 12, 15)]
    assert kept["fee_eur"].to_list() == [231400]
    assert dropped["transfer_date"].to_list() == [date(2026, 7, 1)]
    assert dropped["tm_player_id"].to_list() == ["10"]


def test_snapshot_july1_stays_beside_a_different_date():
    frame = _rows(
        [
            _move("10", date(2026, 7, 1), "snapshot_current", fee=500000),
            _move("10", date(2026, 12, 15), "scrape_current", fee=231400),
        ]
    )
    kept, dropped = drop_july1_transfer_proxies(frame)
    assert sorted(kept["transfer_date"].to_list()) == [date(2026, 7, 1), date(2026, 12, 15)]
    assert dropped.is_empty()


def test_july1_fee_moves_onto_the_undated_real_row():
    frame = _rows(
        [
            _move("10", date(2026, 7, 1), "scrape_current", fee=85_000),
            _move("10", date(2026, 9, 2), "scrape_current", fee=None, kind="undisclosed"),
        ]
    )
    kept, dropped = drop_july1_transfer_proxies(frame)
    assert kept["transfer_date"].to_list() == [date(2026, 9, 2)]
    assert kept["fee_eur"].to_list() == [85_000]
    assert kept["fee_kind"].to_list() == ["fee"]
    assert dropped["transfer_date"].to_list() == [date(2026, 7, 1)]


def test_existing_fee_on_the_real_date_stays():
    frame = _rows(
        [
            _move("10", date(2026, 7, 1), "scrape_current", fee=85_000),
            _move("10", date(2026, 9, 2), "snapshot_current", fee=1_200_000),
        ]
    )
    kept, _dropped = drop_july1_transfer_proxies(frame)
    real = kept.filter(pl.col("transfer_date") == date(2026, 9, 2))
    assert real["fee_eur"].to_list() == [1_200_000]


def test_profile_row_does_not_replace_an_existing_transfer_key():
    snapshot = _rows(
        [
            {
                **_move("889425", date(2025, 9, 8), "snapshot_current", fee=0, kind="free"),
                "contract_expiration_date": date(2026, 12, 31),
                "contract_months_remaining": 15,
            }
        ]
    )
    profile = _rows(
        [
            {
                **_move(
                    "889425",
                    date(2025, 9, 8),
                    "profile_current",
                    fee=None,
                    kind="undisclosed",
                ),
                "contract_expiration_date": None,
                "contract_months_remaining": None,
            },
            _move("889425", date(2026, 7, 15), "profile_current", fee=None, kind="undisclosed"),
        ]
    )
    kept, dropped = combine_transfer_facts(snapshot, profile)
    historical = kept.filter(pl.col("transfer_date") == date(2025, 9, 8)).row(0, named=True)
    assert historical["fee_kind"] == "free"
    assert historical["contract_expiration_date"] == date(2026, 12, 31)
    assert historical["contract_months_remaining"] == 15
    assert historical["contract_source"] == "snapshot_current"
    assert date(2026, 7, 15) in kept["transfer_date"].to_list()
    assert dropped.is_empty()


def test_two_real_dates_both_stay():
    frame = _rows(
        [
            _move("10", date(2026, 3, 14), "snapshot_current", fee=0),
            _move("10", date(2026, 3, 31), "snapshot_current", fee=0),
        ]
    )
    kept, dropped = drop_july1_transfer_proxies(frame)
    assert sorted(kept["transfer_date"].to_list()) == [date(2026, 3, 14), date(2026, 3, 31)]
    assert dropped.is_empty()


def _move(
    player_id: str,
    when: date,
    source: str,
    *,
    fee: int | None,
    kind: str | None = None,
) -> dict[str, object]:
    return {
        "tm_player_id": player_id,
        "transfer_date": when,
        "from_tm_club_id": "813",
        "to_tm_club_id": "82686",
        "contract_source": source,
        "fee_eur": fee,
        "fee_kind": kind if kind is not None else ("fee" if fee else None),
        "competition_id": "mls",
    }


def _rows(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns(pl.col("transfer_date").cast(pl.Date))
