"""Write walk-forward transfer scores to ml.pred_transfer_grades."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from typing import Any

import polars as pl
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.schema import Column, MetaData, Table
from sqlalchemy.sql.sqltypes import Date, Double, Integer, Text

from fees.dataset import (
    FEATURE_READ_COLUMNS,
    MARKET_VALUE_COLUMNS,
    PLAYER_COLUMNS,
    SOURCE_ID_COLUMNS,
    TRANSFER_COLUMNS,
    build_free_arrival_frame,
    build_labeled_frame,
)
from grades.dataset import (
    MARKET_VALUE_COLUMNS as GRADE_VALUE_COLUMNS,
)
from grades.dataset import (
    PLAYER_COLUMNS as GRADE_PLAYER_COLUMNS,
)
from grades.dataset import (
    SALARY_COLUMNS,
    STAT_COLUMNS,
    TEAM_COLUMNS,
    build_grade_frame,
)
from grades.dataset import (
    SOURCE_ID_COLUMNS as GRADE_SOURCE_COLUMNS,
)
from grades.dataset import (
    TRANSFER_COLUMNS as GRADE_TRANSFER_COLUMNS,
)
from load.postgres_loader import resolve_database_url, sql_statements
from resolve.entity_matcher import repo_root
from transfer_scores.score import score_transfers

CHUNK_SIZE = 1000
PREDICTION_KEY = ("tm_player_id", "transfer_date", "from_tm_club_id", "to_tm_club_id")

metadata = MetaData()
pred_transfer_grades = Table(
    "pred_transfer_grades",
    metadata,
    Column("tm_player_id", Text, primary_key=True),
    Column("transfer_date", Date, primary_key=True),
    Column("from_tm_club_id", Text, primary_key=True),
    Column("to_tm_club_id", Text, primary_key=True),
    Column("player_id", Text),
    Column("competition_id", Text),
    Column("season", Integer),
    Column("direction", Text),
    Column("fee_kind", Text),
    Column("fee_eur", Double),
    Column("pred_fee_eur", Double),
    Column("ex_ante_surplus_eur", Double),
    Column("fee_avoided_eur", Double),
    Column("composite_surplus", Double),
    Column("ex_post_grade", Text),
    Column("shap_explanation", JSONB),
    schema="ml",
)


def migration_paths():
    root = repo_root() / "infra" / "migrations"
    return [root / "008_pred_transfer_grades.sql"]


def apply_prediction_ddl(engine: Engine) -> None:
    """Create the transfer-score table. Existing rows stay until the upsert replaces them."""
    statements: list[str] = []
    for path in migration_paths():
        statements.extend(sql_statements(path.read_text(encoding="utf-8")))
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


def load_transfer_scores(database_url: str | None = None, *, as_of: date | None = None) -> int:
    """Read warehouse tables, score transfers, and upsert the prediction table."""
    engine = create_engine(resolve_database_url(database_url))
    try:
        apply_prediction_ddl(engine)
        cutoff = as_of or datetime.now(UTC).date()
        paid, free, grades = read_score_frames(engine, as_of=cutoff)
        scored = score_transfers(paid, free, grades)
        with engine.begin() as conn:
            return _upsert_scores(conn, scored)
    finally:
        engine.dispose()


def read_score_frames(
    engine: Engine,
    *,
    as_of: date,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    transfers = _read_table(engine, "facts.fact_transfers", TRANSFER_COLUMNS, _transfer_schema())
    players = _read_table(engine, "core.dim_players", PLAYER_COLUMNS, _player_schema())
    source_ids = _read_table(engine, "core.player_source_ids", SOURCE_ID_COLUMNS, _source_schema())
    features = _read_table(
        engine,
        "ml.feat_player_season",
        FEATURE_READ_COLUMNS,
        _feature_schema(),
    )
    market_values = _read_table(
        engine,
        "facts.fact_market_values",
        MARKET_VALUE_COLUMNS,
        _value_schema(),
    )
    paid = build_labeled_frame(
        transfers,
        players,
        source_ids,
        features,
        market_values,
        as_of=as_of,
    )
    free = build_free_arrival_frame(
        transfers,
        players,
        source_ids,
        features,
        market_values,
        as_of=as_of,
    )
    grades = build_grade_frame(
        transfers.select(list(GRADE_TRANSFER_COLUMNS)),
        players.select(list(GRADE_PLAYER_COLUMNS)),
        source_ids.select(list(GRADE_SOURCE_COLUMNS)),
        _read_table(engine, "core.dim_teams", TEAM_COLUMNS, _team_schema()),
        _read_table(engine, "facts.fact_player_season_stats", STAT_COLUMNS, _stat_schema()),
        _read_table(engine, "facts.fact_player_salaries", SALARY_COLUMNS, _salary_schema()),
        market_values.select(list(GRADE_VALUE_COLUMNS)),
        as_of=as_of,
    )
    return paid, free, grades


def _upsert_scores(conn: Connection, scored: pl.DataFrame) -> int:
    if scored.is_empty():
        return 0
    rows = _records(scored)
    update_cols = [
        column.name for column in pred_transfer_grades.columns if column.name not in PREDICTION_KEY
    ]
    for start in range(0, len(rows), CHUNK_SIZE):
        batch = rows[start : start + CHUNK_SIZE]
        stmt = pg_insert(pred_transfer_grades).values(batch)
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
            CREATE TEMP TABLE load_transfer_score_keys (
                tm_player_id text NOT NULL,
                transfer_date date NOT NULL,
                from_tm_club_id text NOT NULL,
                to_tm_club_id text NOT NULL,
                PRIMARY KEY (tm_player_id, transfer_date, from_tm_club_id, to_tm_club_id)
            ) ON COMMIT DROP
            """
        )
    )
    conn.execute(
        text(
            """
            INSERT INTO load_transfer_score_keys (
                tm_player_id, transfer_date, from_tm_club_id, to_tm_club_id
            )
            VALUES (:tm_player_id, :transfer_date, :from_tm_club_id, :to_tm_club_id)
            """
        ),
        [{name: row[name] for name in PREDICTION_KEY} for row in rows],
    )
    conn.execute(
        text(
            """
            DELETE FROM ml.pred_transfer_grades AS pred
            WHERE NOT EXISTS (
                SELECT 1
                FROM load_transfer_score_keys AS incoming
                WHERE incoming.tm_player_id = pred.tm_player_id
                    AND incoming.transfer_date = pred.transfer_date
                    AND incoming.from_tm_club_id = pred.from_tm_club_id
                    AND incoming.to_tm_club_id = pred.to_tm_club_id
            )
            """
        )
    )


def _records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    columns = [column.name for column in pred_transfer_grades.columns]
    rows = frame.select(columns).to_dicts()
    for row in rows:
        for key, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                row[key] = None
        explanation = row.get("shap_explanation")
        if isinstance(explanation, str):
            row["shap_explanation"] = json.loads(explanation)
    return rows


def _read_table(
    engine: Engine,
    table: str,
    columns: tuple[str, ...],
    schema: dict[str, pl.DataType],
) -> pl.DataFrame:
    query = f"SELECT {', '.join(columns)} FROM {table}"
    with engine.connect() as conn:
        rows = conn.execute(text(query)).mappings().all()
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame([dict(row) for row in rows], schema=schema)


def _transfer_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "player_id": pl.Utf8,
        "transfer_date": pl.Date,
        "from_tm_club_id": pl.Utf8,
        "to_tm_club_id": pl.Utf8,
        "from_competition_id": pl.Utf8,
        "to_competition_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "fee_eur": pl.Int64,
        "fee_kind": pl.Utf8,
        "contract_months_remaining": pl.Int64,
        "contract_source": pl.Utf8,
    }


def _player_schema() -> dict[str, pl.DataType]:
    return {"player_id": pl.Utf8, "birth_date": pl.Date, "primary_position": pl.Utf8}


def _source_schema() -> dict[str, pl.DataType]:
    return {
        "source": pl.Utf8,
        "source_player_id": pl.Utf8,
        "player_id": pl.Utf8,
        "review_status": pl.Utf8,
    }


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


def _value_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "as_of_date": pl.Date,
        "tm_market_value_eur": pl.Int64,
    }


def _team_schema() -> dict[str, pl.DataType]:
    return {"team_id": pl.Utf8, "asa_team_id": pl.Utf8, "tm_club_id": pl.Utf8}


def _stat_schema() -> dict[str, pl.DataType]:
    return {
        "player_id": pl.Utf8,
        "team_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "season": pl.Int64,
        "stage_name": pl.Utf8,
        "entity": pl.Utf8,
        "general_position": pl.Utf8,
        "minutes": pl.Int64,
        "goals_added": pl.Float64,
    }


def _salary_schema() -> dict[str, pl.DataType]:
    return {
        "player_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "team_id": pl.Utf8,
        "season": pl.Int64,
        "mlspa_release": pl.Utf8,
        "guaranteed_compensation": pl.Float64,
        "roster_designation": pl.Utf8,
    }
