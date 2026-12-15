"""Write season-ahead features to ml.feat_player_season."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import polars as pl
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.schema import Column, MetaData, Table
from sqlalchemy.sql.sqltypes import Boolean, Double, Integer, Text

from features.rates import RATE_METRICS, build_features
from load.postgres_loader import resolve_database_url, sql_statements
from resolve.entity_matcher import repo_root

CHUNK_SIZE = 1000
FEATURE_KEY = ("player_id", "competition_id", "entity", "season")

metadata = MetaData()
feat_player_season = Table(
    "feat_player_season",
    metadata,
    Column("player_id", Text, primary_key=True),
    Column("competition_id", Text, primary_key=True),
    Column("entity", Text, primary_key=True),
    Column("season", Integer, primary_key=True),
    Column("feature_season", Integer),
    Column("general_position", Text),
    Column("minutes", Integer),
    *[
        column
        for metric in RATE_METRICS
        for column in (
            Column(f"{metric}_per_90_raw", Double),
            Column(f"{metric}_per_90", Double),
        )
    ],
    Column("prior_goals_added_per_90", Double),
    Column("shrunk", Boolean),
    Column("age_years", Integer),
    Column("birth_year", Integer),
    Column("age_curve_per_90", Double),
    Column("age_curve_delta", Double),
    Column("mls_minutes", Integer),
    Column("mls_minutes_prev", Integer),
    Column("mls_minutes_velocity", Integer),
    Column("mlsnp_minutes", Integer),
    Column("mlsnp_minutes_prev", Integer),
    Column("mlsnp_minutes_velocity", Integer),
    schema="ml",
)


def migration_paths() -> list[Path]:
    root = repo_root() / "infra" / "migrations"
    return [
        root / "002_feat_player_season.sql",
        root / "003_feat_trajectory.sql",
        root / "005_birth_year.sql",
    ]


def apply_feature_ddl(engine: Engine) -> None:
    """Create the feature table and add trajectory columns. Existing rows stay."""
    statements: list[str] = []
    for path in migration_paths():
        statements.extend(sql_statements(path.read_text(encoding="utf-8")))
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


def load_features(database_url: str | None = None) -> int:
    """Read season stats, build features, and upsert them."""
    engine = create_engine(resolve_database_url(database_url))
    try:
        apply_feature_ddl(engine)
        stats = read_season_stats(engine)
        features = build_features(stats)
        with engine.begin() as conn:
            count = _upsert_features(conn, features)
        return count
    finally:
        engine.dispose()


def read_season_stats(engine: Engine) -> pl.DataFrame:
    """Regular-season rows that already carry a canonical player id."""
    names = [
        "player_id",
        "competition_id",
        "entity",
        "season",
        "stage_name",
        "general_position",
        "minutes",
        *RATE_METRICS,
        "birth_date",
    ]
    selected = [
        f"s.{name} AS {name}" if name != "birth_date" else "p.birth_date AS birth_date"
        for name in names
    ]
    query = f"""
        SELECT {", ".join(selected)}
        FROM facts.fact_player_season_stats AS s
        LEFT JOIN core.dim_players AS p ON p.player_id = s.player_id
        WHERE s.player_id IS NOT NULL
            AND s.stage_name = 'Regular Season'
    """
    with engine.connect() as conn:
        result = conn.execute(text(query))
        rows = result.mappings().all()
    if not rows:
        return pl.DataFrame(schema={name: pl.Utf8 for name in names})
    return pl.DataFrame([dict(row) for row in rows])


def _upsert_features(conn: Connection, features: pl.DataFrame) -> int:
    if features.is_empty():
        return 0
    rows = _records(features)
    update_cols = [
        column.name for column in feat_player_season.columns if column.name not in FEATURE_KEY
    ]
    for start in range(0, len(rows), CHUNK_SIZE):
        batch = rows[start : start + CHUNK_SIZE]
        stmt = pg_insert(feat_player_season).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=list(FEATURE_KEY),
            set_={name: stmt.excluded[name] for name in update_cols},
        )
        conn.execute(stmt)
    _delete_stale(conn, rows)
    return len(rows)


def _delete_stale(conn: Connection, rows: list[dict[str, Any]]) -> None:
    conn.execute(
        text(
            """
            CREATE TEMP TABLE load_feature_keys (
                player_id text NOT NULL,
                competition_id text NOT NULL,
                entity text NOT NULL,
                season integer NOT NULL,
                PRIMARY KEY (player_id, competition_id, entity, season)
            ) ON COMMIT DROP
            """
        )
    )
    conn.execute(
        text(
            """
            INSERT INTO load_feature_keys (player_id, competition_id, entity, season)
            VALUES (:player_id, :competition_id, :entity, :season)
            """
        ),
        [
            {name: row[name] for name in FEATURE_KEY}
            for row in rows
        ],
    )
    conn.execute(
        text(
            """
            DELETE FROM ml.feat_player_season AS feat
            WHERE NOT EXISTS (
                SELECT 1
                FROM load_feature_keys AS incoming
                WHERE incoming.player_id = feat.player_id
                    AND incoming.competition_id = feat.competition_id
                    AND incoming.entity = feat.entity
                    AND incoming.season = feat.season
            )
            """
        )
    )


def _records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    columns = [column.name for column in feat_player_season.columns]
    selected = frame.select(columns)
    floats = [
        name
        for name, dtype in selected.schema.items()
        if dtype in (pl.Float32, pl.Float64)
    ]
    if floats:
        selected = selected.with_columns(
            [
                pl.when(pl.col(name).is_nan()).then(None).otherwise(pl.col(name)).alias(name)
                for name in floats
            ]
        )
    rows = selected.to_dicts()
    for row in rows:
        for key, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                row[key] = None
    return rows
