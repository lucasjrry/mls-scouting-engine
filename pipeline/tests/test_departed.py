"""In-memory checks for the departed MLS forecast flag. No Postgres."""

from __future__ import annotations

from datetime import date

import polars as pl

from potential.departed import (
    MARK_DEPARTED_SQL,
    RESET_DEPARTED_SQL,
    migration_path,
    with_departed_flag,
)


def test_foreign_open_spell_marks_only_the_forward_mls_forecast():
    marked = with_departed_flag(_predictions(), _spells(), _realized())
    gozo_2027 = _row(marked, "gozo", "mls", 2027)
    gozo_2026 = _row(marked, "gozo", "mls", 2026)
    gozo_mlsnp = _row(marked, "gozo", "mlsnp", 2027)
    baker = _row(marked, "baker", "mls", 2027)
    missing = _row(marked, "asa_only", "mls", 2027)
    closed = _row(marked, "without_club", "mls", 2027)

    assert gozo_2027["departed"] is True
    assert gozo_2026["departed"] is False
    assert gozo_mlsnp["departed"] is False
    assert baker["departed"] is False
    assert missing["departed"] is False
    assert closed["departed"] is False
    assert gozo_2027["pred_g_plus_p50"] == 0.18


def test_an_mlsnp_open_spell_marks_the_forward_mls_forecast():
    spells = pl.DataFrame(
        {
            "player_id": ["defiance"],
            "competition_id": ["mlsnp"],
            "end_date": [None],
        },
        schema={
            "player_id": pl.Utf8,
            "competition_id": pl.Utf8,
            "end_date": pl.Date,
        },
    )
    predictions = pl.DataFrame(
        {
            "player_id": ["defiance", "defiance"],
            "competition_id": ["mls", "mls"],
            "prediction_season": [2027, 2026],
            "pred_g_plus_p50": [0.12, 0.15],
        }
    )
    marked = with_departed_flag(predictions, spells, _realized())
    assert _row(marked, "defiance", "mls", 2027)["departed"] is True
    assert _row(marked, "defiance", "mls", 2026)["departed"] is False


def test_a_closed_foreign_spell_does_not_mark_an_open_mls_stay():
    spells = pl.DataFrame(
        {
            "player_id": ["baker", "baker"],
            "competition_id": [None, "mls"],
            "end_date": [date(2026, 7, 15), None],
        },
        schema={
            "player_id": pl.Utf8,
            "competition_id": pl.Utf8,
            "end_date": pl.Date,
        },
    )
    marked = with_departed_flag(_predictions(), spells, _realized())
    assert _row(marked, "baker", "mls", 2027)["departed"] is False
    assert _row(marked, "gozo", "mls", 2027)["departed"] is False


def test_a_null_player_id_spell_does_not_mark_a_forecast():
    spells = pl.DataFrame(
        {
            "player_id": [None],
            "competition_id": [None],
            "end_date": [None],
        },
        schema={
            "player_id": pl.Utf8,
            "competition_id": pl.Utf8,
            "end_date": pl.Date,
        },
    )
    marked = with_departed_flag(_predictions(), spells, _realized())
    assert marked.get_column("departed").to_list() == [False] * marked.height


def test_migration_adds_departed_and_sql_reads_the_open_spell():
    migration = migration_path().read_text(encoding="utf-8")
    assert "ADD COLUMN IF NOT EXISTS departed boolean NOT NULL DEFAULT false" in migration
    assert "departed = false" in RESET_DEPARTED_SQL
    assert "pred.competition_id = 'mls'" in MARK_DEPARTED_SQL
    assert "spell.end_date IS NULL" in MARK_DEPARTED_SQL
    assert "spell.competition_id IS DISTINCT FROM 'mls'" in MARK_DEPARTED_SQL
    assert "stats.season = pred.prediction_season" in MARK_DEPARTED_SQL


def _predictions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": ["gozo", "gozo", "gozo", "baker", "asa_only", "without_club"],
            "competition_id": ["mls", "mls", "mlsnp", "mls", "mls", "mls"],
            "prediction_season": [2027, 2026, 2027, 2027, 2027, 2027],
            "pred_g_plus_p50": [0.18, 0.22, 0.16, 0.11, 0.09, 0.14],
        }
    )


def _spells() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": ["gozo", "baker", None],
            "competition_id": [None, "mls", None],
            "end_date": [None, None, None],
        },
        schema={
            "player_id": pl.Utf8,
            "competition_id": pl.Utf8,
            "end_date": pl.Date,
        },
    )


def _realized() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "competition_id": ["mls", "mlsnp"],
            "season": [2026, 2026],
        }
    )


def _row(
    frame: pl.DataFrame,
    player_id: str,
    competition_id: str,
    prediction_season: int,
) -> dict[str, object]:
    matched = frame.filter(
        (pl.col("player_id") == player_id)
        & (pl.col("competition_id") == competition_id)
        & (pl.col("prediction_season") == prediction_season)
    )
    assert matched.height == 1
    return matched.row(0, named=True)
