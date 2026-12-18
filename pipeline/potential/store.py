"""Write horizon-1 birth-class scores to ml.pred_player_potential."""

from __future__ import annotations

import json
import math
from typing import Any

import polars as pl
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.schema import Column, MetaData, Table
from sqlalchemy.sql.sqltypes import Double, Integer, Text

from load.postgres_loader import resolve_database_url, sql_statements
from potential.departed import mark_departed_forecasts
from potential.score import score_features
from potential.train import read_features
from resolve.entity_matcher import repo_root

CHUNK_SIZE = 1000
PREDICTION_KEY = ("player_id", "competition_id", "prediction_season")

metadata = MetaData()
pred_player_potential = Table(
    "pred_player_potential",
    metadata,
    Column("player_id", Text, primary_key=True),
    Column("competition_id", Text, primary_key=True),
    Column("prediction_season", Integer, primary_key=True),
    Column("birth_year", Integer),
    Column("pred_g_plus_p10", Double),
    Column("pred_g_plus_p50", Double),
    Column("pred_g_plus_p90", Double),
    Column("upside_score", Double),
    Column("shap_explanation", JSONB),
    schema="ml",
)


def migration_paths():
    root = repo_root() / "infra" / "migrations"
    return [
        root / "004_pred_player_potential.sql",
        root / "006_pred_birth_year.sql",
        root / "007_pred_departed.sql",
    ]


def apply_prediction_ddl(engine: Engine) -> None:
    """Create the prediction table. Existing rows stay until the upsert replaces them."""
    statements: list[str] = []
    for path in migration_paths():
        statements.extend(sql_statements(path.read_text(encoding="utf-8")))
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


def load_predictions(database_url: str | None = None) -> int:
    """Read features, refit horizon 1, and upsert the prediction table."""
    engine = create_engine(resolve_database_url(database_url))
    try:
        apply_prediction_ddl(engine)
        scored = score_features(read_features(database_url))
        with engine.begin() as conn:
            count = _upsert_predictions(conn, scored)
            mark_departed_forecasts(conn)
            return count
    finally:
        engine.dispose()


def _upsert_predictions(conn: Connection, scored: pl.DataFrame) -> int:
    if scored.is_empty():
        return 0
    rows = _records(scored)
    update_cols = [
        column.name for column in pred_player_potential.columns if column.name not in PREDICTION_KEY
    ]
    for start in range(0, len(rows), CHUNK_SIZE):
        batch = rows[start : start + CHUNK_SIZE]
        stmt = pg_insert(pred_player_potential).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=list(PREDICTION_KEY),
            set_={name: stmt.excluded[name] for name in update_cols},
        )
        conn.execute(stmt)
    _delete_stale(conn, rows)
    return len(rows)


def _delete_stale(conn: Connection, rows: list[dict[str, Any]]) -> None:
    conn.execute(
        text(
            """
            CREATE TEMP TABLE load_prediction_keys (
                player_id text NOT NULL,
                competition_id text NOT NULL,
                prediction_season integer NOT NULL,
                PRIMARY KEY (player_id, competition_id, prediction_season)
            ) ON COMMIT DROP
            """
        )
    )
    conn.execute(
        text(
            """
            INSERT INTO load_prediction_keys (player_id, competition_id, prediction_season)
            VALUES (:player_id, :competition_id, :prediction_season)
            """
        ),
        [{name: row[name] for name in PREDICTION_KEY} for row in rows],
    )
    conn.execute(
        text(
            """
            DELETE FROM ml.pred_player_potential AS pred
            WHERE NOT EXISTS (
                SELECT 1
                FROM load_prediction_keys AS incoming
                WHERE incoming.player_id = pred.player_id
                    AND incoming.competition_id = pred.competition_id
                    AND incoming.prediction_season = pred.prediction_season
            )
            """
        )
    )


def _records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    columns = [column.name for column in pred_player_potential.columns]
    rows = frame.select(columns).to_dicts()
    for row in rows:
        for key, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                row[key] = None
        explanation = row.get("shap_explanation")
        if isinstance(explanation, str):
            row["shap_explanation"] = json.loads(explanation)
    return rows
