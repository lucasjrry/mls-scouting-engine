"""Mark a forward MLS forecast departed when the open spell is outside MLS.

A forecast is forward when that competition has no season-stats rows for the
prediction season. The completed season row stays. MLS NEXT Pro forecast rows
stay. A missing open spell stays unmarked. An open spell whose competition is
not MLS, including MLS NEXT Pro and a null competition, is outside MLS.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from sqlalchemy import text
from sqlalchemy.engine import Connection

from resolve.entity_matcher import repo_root

MLS = "mls"

RESET_DEPARTED_SQL = """
UPDATE ml.pred_player_potential
SET departed = false
WHERE departed
"""

MARK_DEPARTED_SQL = """
UPDATE ml.pred_player_potential AS pred
SET departed = true
WHERE pred.competition_id = 'mls'
  AND NOT EXISTS (
      SELECT 1
      FROM facts.fact_player_season_stats AS stats
      WHERE stats.competition_id = pred.competition_id
        AND stats.season = pred.prediction_season
  )
  AND EXISTS (
      SELECT 1
      FROM facts.fact_club_spells AS spell
      WHERE spell.player_id = pred.player_id
        AND spell.end_date IS NULL
        AND spell.competition_id IS DISTINCT FROM 'mls'
  )
"""

COUNT_DEPARTED_SQL = """
SELECT count(*) FROM ml.pred_player_potential WHERE departed
"""

TABLE_EXISTS_SQL = "SELECT to_regclass('ml.pred_player_potential')"


def migration_path() -> Path:
    return repo_root() / "infra" / "migrations" / "007_pred_departed.sql"


def with_departed_flag(
    predictions: pl.DataFrame,
    open_spells: pl.DataFrame,
    realized_seasons: pl.DataFrame,
) -> pl.DataFrame:
    """Set `departed` on forward MLS rows whose open spell is not MLS."""
    if predictions.is_empty():
        return predictions.with_columns(pl.lit(False).alias("departed"))

    realized = _realized_keys(realized_seasons)
    spells = _open_spell_keys(open_spells)
    marked = predictions.join(realized, on=["competition_id", "prediction_season"], how="left")
    marked = marked.join(spells, on="player_id", how="left")
    departed = (
        (pl.col("competition_id") == MLS)
        & pl.col("_realized").is_null()
        & pl.col("_open_spell").is_not_null()
        & (pl.col("_spell_competition_id").is_null() | (pl.col("_spell_competition_id") != MLS))
    )
    return marked.with_columns(departed.fill_null(False).alias("departed")).drop(
        ["_realized", "_open_spell", "_spell_competition_id"]
    )


def mark_departed_forecasts(conn: Connection) -> int:
    """Apply the departed column and refresh the flag from current spells.

    A warehouse with no prediction table is left unchanged. The scoring job
    creates that table.
    """
    exists = conn.execute(text(TABLE_EXISTS_SQL)).scalar()
    if exists is None:
        return 0
    for statement in _migration_statements(migration_path().read_text(encoding="utf-8")):
        conn.execute(text(statement))
    conn.execute(text(RESET_DEPARTED_SQL))
    conn.execute(text(MARK_DEPARTED_SQL))
    count = conn.execute(text(COUNT_DEPARTED_SQL)).scalar()
    return int(count or 0)


def _realized_keys(realized_seasons: pl.DataFrame) -> pl.DataFrame:
    if realized_seasons.is_empty():
        return pl.DataFrame(
            schema={
                "competition_id": pl.Utf8,
                "prediction_season": pl.Int64,
                "_realized": pl.Boolean,
            }
        )
    season_col = "season" if "season" in realized_seasons.columns else "prediction_season"
    return (
        realized_seasons.select(
            pl.col("competition_id").cast(pl.Utf8),
            pl.col(season_col).cast(pl.Int64).alias("prediction_season"),
        )
        .drop_nulls()
        .unique()
        .with_columns(pl.lit(True).alias("_realized"))
    )


def _open_spell_keys(open_spells: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "player_id": pl.Utf8,
            "_open_spell": pl.Boolean,
            "_spell_competition_id": pl.Utf8,
        }
    )
    if open_spells.is_empty() or "player_id" not in open_spells.columns:
        return empty
    frame = open_spells
    if "end_date" in frame.columns:
        frame = frame.filter(pl.col("end_date").is_null())
    frame = frame.filter(pl.col("player_id").is_not_null())
    if frame.is_empty():
        return empty
    competition = (
        pl.col("competition_id").cast(pl.Utf8)
        if "competition_id" in frame.columns
        else pl.lit(None).cast(pl.Utf8)
    )
    return frame.select(
        pl.col("player_id").cast(pl.Utf8),
        pl.lit(True).alias("_open_spell"),
        competition.alias("_spell_competition_id"),
    ).unique(subset=["player_id"], keep="first")


def _migration_statements(sql: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if not current and (not stripped or stripped.startswith("--")):
            continue
        current.append(line)
        if stripped.endswith(";"):
            statement = "\n".join(current).strip()
            if statement.endswith(";"):
                statement = statement[:-1].strip()
            if statement:
                statements.append(statement)
            current = []
    if any(line.strip() for line in current):
        raise ValueError("Migration has a statement that does not end with ';'")
    return statements
