"""Apply warehouse DDL and upsert core and facts.

Re-running replaces rows on their natural key. DuckDB Transfermarkt partitions
are the facts source. Scrape transfer days are unioned onto that frame, and a
1 July scrape stand-in is deleted when a real date replaced it. Club spells are
rebuilt from fact_transfers after that delete. A transfer dated after the UTC
load day stays in the log and does not close the open spell. Scrape squads and
profile player rows are used to resolve new player ids. The latest squad-page
valuation panel and profile scrapes also write current market value and
`facts.fact_player_profile`. After spells are
rebuilt and stale players are removed, a forward MLS forecast is marked
departed when the open spell is outside MLS.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

import polars as pl
from sqlalchemy import (
    BigInteger,
    Column,
    Date,
    DateTime,
    Double,
    Integer,
    MetaData,
    Numeric,
    Table,
    Text,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import OperationalError

from ingest.normalize import GOALS_ADDED_ACTION_COLUMNS
from potential.departed import mark_departed_forecasts
from resolve.entity_matcher import repo_root, write_audit
from resolve.inputs import WarehouseInputs, load_inputs
from spells.build import build_club_spells

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1000

COMPETITIONS_KEY = ("competition_id",)
TEAMS_KEY = ("team_id",)
PLAYERS_KEY = ("player_id",)
SOURCE_IDS_KEY = ("source", "source_player_id")
SEASON_STATS_KEY = (
    "competition_id",
    "asa_player_id",
    "asa_team_id",
    "season",
    "stage_name",
    "entity",
)
SALARIES_KEY = (
    "competition_id",
    "asa_player_id",
    "asa_team_id",
    "season",
    "mlspa_release",
)
TRANSFERS_KEY = (
    "tm_player_id",
    "transfer_date",
    "from_tm_club_id",
    "to_tm_club_id",
)
MARKET_VALUES_KEY = ("tm_player_id", "as_of_date", "tm_club_id")
PLAYER_PROFILE_KEY = ("tm_player_id", "as_of_date")
CLUB_SPELLS_KEY = ("tm_player_id", "tm_club_id", "start_date")

XPASS_RATE_COLUMNS = (
    "xpass",
    "pass_completion_percentage",
    "passes_completed_over_expected",
    "passes_completed_over_expected_p100",
    "avg_distance_yds",
    "avg_vertical_distance_yds",
    "share_team_touches",
)

SEASON_JOIN_KEYS = (
    "competition_id",
    "asa_player_id",
    "asa_team_id",
    "season",
    "stage_name",
)

COMPETITION_SEED = (
    {
        "competition_id": "mls",
        "name": "Major League Soccer",
        "tm_competition_id": "MLS1",
        "league_strength_factor": 1.0,
    },
    {
        "competition_id": "mlsnp",
        "name": "MLS NEXT Pro",
        "tm_competition_id": "MNP3",
        "league_strength_factor": None,
    },
)

_METADATA = MetaData()
_TZ = DateTime(timezone=True)

dim_competitions = Table(
    "dim_competitions",
    _METADATA,
    Column("competition_id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("tm_competition_id", Text),
    Column("league_strength_factor", Numeric(8, 4)),
    schema="core",
)
dim_teams = Table(
    "dim_teams",
    _METADATA,
    Column("team_id", Text, primary_key=True),
    Column("competition_id", Text, nullable=False),
    Column("team_name", Text, nullable=False),
    Column("team_short_name", Text),
    Column("team_abbreviation", Text),
    Column("asa_team_id", Text),
    Column("tm_club_id", Text),
    Column("tm_club_name", Text),
    schema="core",
)
dim_players = Table(
    "dim_players",
    _METADATA,
    Column("player_id", Text, primary_key=True),
    Column("display_name", Text, nullable=False),
    Column("birth_date", Date),
    Column("primary_position", Text),
    Column("broad_position", Text),
    Column("nationality", Text),
    Column("height_ft", Double),
    Column("height_in", Double),
    Column("weight_lb", Double),
    Column("link_status", Text, nullable=False),
    schema="core",
)
player_source_ids = Table(
    "player_source_ids",
    _METADATA,
    Column("source", Text, primary_key=True),
    Column("source_player_id", Text, primary_key=True),
    Column("player_id", Text, nullable=False),
    Column("match_method", Text, nullable=False),
    Column("match_score", Double),
    Column("review_status", Text, nullable=False),
    schema="core",
)
fact_player_season_stats = Table(
    "fact_player_season_stats",
    _METADATA,
    Column("competition_id", Text, primary_key=True),
    Column("asa_player_id", Text, primary_key=True),
    Column("asa_team_id", Text, primary_key=True),
    Column("season", Integer, primary_key=True),
    Column("stage_name", Text, primary_key=True),
    Column("entity", Text, primary_key=True),
    Column("player_id", Text),
    Column("team_id", Text),
    Column("general_position", Text),
    Column("minutes", Integer),
    Column("goals_added", Double),
    *[Column(name, Double) for name in GOALS_ADDED_ACTION_COLUMNS],
    *[Column(name, Double) for name in XPASS_RATE_COLUMNS],
    Column("attempted_passes", Integer),
    Column("count_games", Integer),
    Column("pulled_at", _TZ),
    schema="facts",
)
fact_player_salaries = Table(
    "fact_player_salaries",
    _METADATA,
    Column("competition_id", Text, primary_key=True),
    Column("asa_player_id", Text, primary_key=True),
    Column("asa_team_id", Text, primary_key=True),
    Column("season", Integer, primary_key=True),
    Column("mlspa_release", Text, primary_key=True),
    Column("player_id", Text),
    Column("team_id", Text),
    Column("position", Text),
    Column("base_salary", Double),
    Column("guaranteed_compensation", Double),
    Column("roster_designation", Text),
    Column("pulled_at", _TZ),
    schema="facts",
)
fact_transfers = Table(
    "fact_transfers",
    _METADATA,
    Column("tm_player_id", Text, primary_key=True),
    Column("transfer_date", Date, primary_key=True),
    Column("from_tm_club_id", Text, primary_key=True),
    Column("to_tm_club_id", Text, primary_key=True),
    Column("player_id", Text),
    Column("transfer_season", Text),
    Column("from_club_name", Text),
    Column("to_club_name", Text),
    Column("from_competition_id", Text),
    Column("to_competition_id", Text),
    Column("competition_id", Text, nullable=False),
    Column("fee_eur", BigInteger),
    Column("fee_kind", Text, nullable=False),
    Column("tm_market_value_eur", BigInteger),
    Column("contract_expiration_date", Date),
    Column("contract_months_remaining", Integer),
    Column("contract_source", Text),
    Column("pulled_at", _TZ),
    schema="facts",
)
fact_market_values = Table(
    "fact_market_values",
    _METADATA,
    Column("tm_player_id", Text, primary_key=True),
    Column("as_of_date", Date, primary_key=True),
    Column("tm_club_id", Text, primary_key=True),
    Column("player_id", Text),
    Column("tm_market_value_eur", BigInteger),
    Column("club_name", Text),
    Column("competition_id", Text),
    Column("pulled_at", _TZ),
    schema="facts",
)
fact_club_spells = Table(
    "fact_club_spells",
    _METADATA,
    Column("tm_player_id", Text, primary_key=True),
    Column("tm_club_id", Text, primary_key=True),
    Column("start_date", Date, primary_key=True),
    Column("player_id", Text),
    Column("club_name", Text),
    Column("tm_competition_id", Text),
    Column("competition_id", Text),
    Column("end_date", Date),
    schema="facts",
)
fact_player_profile = Table(
    "fact_player_profile",
    _METADATA,
    Column("tm_player_id", Text, primary_key=True),
    Column("as_of_date", Date, primary_key=True),
    Column("player_id", Text),
    Column("tm_club_id", Text),
    Column("club_name", Text),
    Column("competition_id", Text),
    Column("tm_market_value_eur", BigInteger),
    Column("contract_expiration_date", Date),
    Column("contract_months_remaining", Integer),
    Column("pulled_at", _TZ),
    schema="facts",
)

_PULLED_AT = pl.Datetime(time_unit="us", time_zone="UTC")

_SEASON_STATS_SCHEMA: dict[str, pl.DataType] = {
    "competition_id": pl.Utf8,
    "asa_player_id": pl.Utf8,
    "asa_team_id": pl.Utf8,
    "season": pl.Int64,
    "stage_name": pl.Utf8,
    "entity": pl.Utf8,
    "general_position": pl.Utf8,
    "minutes": pl.Int64,
    "goals_added": pl.Float64,
    **{name: pl.Float64 for name in GOALS_ADDED_ACTION_COLUMNS},
    **{name: pl.Float64 for name in XPASS_RATE_COLUMNS},
    "attempted_passes": pl.Int64,
    "count_games": pl.Int64,
    "pulled_at": _PULLED_AT,
}

_TEAM_SCHEMA: dict[str, pl.DataType] = {
    "team_id": pl.Utf8,
    "competition_id": pl.Utf8,
    "team_name": pl.Utf8,
    "team_short_name": pl.Utf8,
    "team_abbreviation": pl.Utf8,
    "asa_team_id": pl.Utf8,
    "tm_club_id": pl.Utf8,
    "tm_club_name": pl.Utf8,
}


def migration_path() -> Path:
    return repo_root() / "infra" / "migrations" / "001_init_tables.sql"


def sql_statements(sql: str) -> list[str]:
    """Split a migration script into statements. Comments sit between them."""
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


def build_season_stats(goals_added: pl.DataFrame, xpass: pl.DataFrame) -> pl.DataFrame:
    """Outer-join goals-added and xPass. Missing xPass rates stay null."""
    goal_names = [
        name
        for name in _SEASON_STATS_SCHEMA
        if name not in XPASS_RATE_COLUMNS and name not in {"attempted_passes", "count_games"}
    ]
    goals = _align_frame(
        goals_added,
        {name: _SEASON_STATS_SCHEMA[name] for name in goal_names},
    )
    xpass_schema = {
        name: _SEASON_STATS_SCHEMA[name]
        for name in (
            *SEASON_JOIN_KEYS,
            "general_position",
            "minutes",
            *XPASS_RATE_COLUMNS,
            "attempted_passes",
            "count_games",
            "pulled_at",
        )
    }
    passes = _align_frame(xpass, xpass_schema)
    if goals.is_empty() and passes.is_empty():
        return pl.DataFrame(schema=_SEASON_STATS_SCHEMA)

    goals = goals.unique(subset=[*SEASON_JOIN_KEYS, "entity"], keep="last")
    passes = passes.unique(subset=list(SEASON_JOIN_KEYS), keep="last")
    joined = goals.join(passes, on=list(SEASON_JOIN_KEYS), how="full", coalesce=True, suffix="_x")
    return (
        joined.with_columns(
            pl.coalesce(["general_position", "general_position_x"]).alias("general_position"),
            pl.coalesce(["minutes", "minutes_x"]).cast(pl.Int64, strict=False).alias("minutes"),
            pl.coalesce(["pulled_at", "pulled_at_x"]).alias("pulled_at"),
            pl.col("entity").fill_null("player"),
            pl.col("stage_name").fill_null(""),
        )
        .select(list(_SEASON_STATS_SCHEMA))
        .filter(
            pl.col("competition_id").is_not_null()
            & pl.col("asa_player_id").is_not_null()
            & pl.col("asa_team_id").is_not_null()
            & pl.col("season").is_not_null()
        )
    )


def build_teams(
    asa_teams: pl.DataFrame,
    tm_clubs: pl.DataFrame,
    crosswalk: dict[str, str | None],
) -> pl.DataFrame:
    """One row per ASA team, plus Transfermarkt clubs the crosswalk did not use."""
    tm_names: dict[str, str | None] = {}
    tm_competition: dict[str, str | None] = {}
    if not tm_clubs.is_empty() and "tm_club_id" in tm_clubs.columns:
        for row in tm_clubs.iter_rows(named=True):
            tm_club_id = _text(row.get("tm_club_id"))
            if tm_club_id is None:
                continue
            tm_names[tm_club_id] = _text(row.get("club_name"))
            tm_competition[tm_club_id] = _text(row.get("competition_id"))

    rows: list[dict[str, Any]] = []
    seen_tm: set[str] = set()
    seen_asa: set[str] = set()
    if not asa_teams.is_empty() and "asa_team_id" in asa_teams.columns:
        for row in asa_teams.iter_rows(named=True):
            asa_team_id = _text(row.get("asa_team_id"))
            competition_id = _text(row.get("competition_id"))
            if asa_team_id is None or competition_id is None or asa_team_id in seen_asa:
                continue
            seen_asa.add(asa_team_id)
            tm_club_id = crosswalk.get(asa_team_id)
            if tm_club_id:
                seen_tm.add(tm_club_id)
            rows.append(
                {
                    "team_id": f"asa_{asa_team_id}",
                    "competition_id": competition_id,
                    "team_name": _text(row.get("team_name"))
                    or tm_names.get(tm_club_id or "")
                    or asa_team_id,
                    "team_short_name": _text(row.get("team_short_name")),
                    "team_abbreviation": _text(row.get("team_abbreviation")),
                    "asa_team_id": asa_team_id,
                    "tm_club_id": tm_club_id,
                    "tm_club_name": tm_names.get(tm_club_id) if tm_club_id else None,
                }
            )

    for tm_club_id, club_name in tm_names.items():
        if tm_club_id in seen_tm:
            continue
        competition_id = tm_competition.get(tm_club_id)
        if competition_id is None:
            logger.warning("Skipping TM club %s with no competition_id", tm_club_id)
            continue
        rows.append(
            {
                "team_id": f"tm_{tm_club_id}",
                "competition_id": competition_id,
                "team_name": club_name or tm_club_id,
                "team_short_name": None,
                "team_abbreviation": None,
                "asa_team_id": None,
                "tm_club_id": tm_club_id,
                "tm_club_name": club_name,
            }
        )
    if not rows:
        return pl.DataFrame(schema=_TEAM_SCHEMA)
    return pl.DataFrame(rows, schema=_TEAM_SCHEMA).unique(subset=["team_id"], keep="last")


def competition_rows(teams: pl.DataFrame) -> list[dict[str, Any]]:
    """Seed MLS and MLS NEXT Pro, plus any competition id the teams mention."""
    rows = {row["competition_id"]: dict(row) for row in COMPETITION_SEED}
    if not teams.is_empty() and "competition_id" in teams.columns:
        for competition_id in teams["competition_id"].drop_nulls().unique().to_list():
            if competition_id not in rows:
                rows[competition_id] = {
                    "competition_id": competition_id,
                    "name": competition_id,
                    "tm_competition_id": None,
                    "league_strength_factor": None,
                }
    return list(rows.values())


def resolve_database_url(explicit: str | None = None) -> str:
    """Use the argument, then DATABASE_URL, then the repo `.env` file."""
    if explicit:
        return explicit
    from_env = os.environ.get("DATABASE_URL")
    if from_env:
        return from_env
    env_path = repo_root() / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            if key.strip() == "DATABASE_URL":
                return value.strip().strip('"').strip("'")
    raise RuntimeError("DATABASE_URL is not set. Add it to the environment or .env.")


def load_warehouse(database_url: str, inputs: WarehouseInputs) -> dict[str, int]:
    """Create tables if needed and upsert this run's core and facts rows.

    Club spells are replaced from the transfer rows that remain after the
    1 July proxy delete.
    """
    teams = build_teams(inputs.asa_teams, inputs.tm_clubs, inputs.crosswalk)
    players = inputs.resolution.players
    source_ids = inputs.resolution.source_ids
    if teams.is_empty() or players.is_empty():
        raise ValueError("Refusing to load an empty team or player set")

    season_stats = _with_asa_ids(build_season_stats(inputs.goals_added, inputs.xpass), source_ids, teams)
    salaries = _with_asa_ids(_prepare_salaries(inputs.salaries), source_ids, teams)
    transfers = _with_tm_player(
        _prepare_keyed(
            inputs.transfers,
            _transfer_schema(),
            TRANSFERS_KEY,
            defaults={"fee_kind": "undisclosed"},
            required=(*TRANSFERS_KEY, "competition_id"),
        ),
        source_ids,
    )
    market_values = _with_tm_player(
        _prepare_keyed(inputs.valuations, _market_value_schema(), MARKET_VALUES_KEY),
        source_ids,
    )
    profiles = _with_tm_player(
        _prepare_keyed(
            _profile_rows(inputs.profiles),
            _player_profile_schema(),
            PLAYER_PROFILE_KEY,
        ),
        source_ids,
    )

    engine = create_engine(database_url)
    try:
        apply_ddl(engine)
        with engine.begin() as conn:
            _prepare_team_keys(conn, teams["team_id"].to_list())
            counts = {
                "competitions": _upsert(conn, dim_competitions, competition_rows(teams), COMPETITIONS_KEY),
                "teams": _upsert(conn, dim_teams, _frame_records(teams, list(_TEAM_SCHEMA)), TEAMS_KEY),
                "players": _upsert(
                    conn, dim_players, _frame_records(players, list(players.columns)), PLAYERS_KEY
                ),
                "source_ids": _upsert(
                    conn,
                    player_source_ids,
                    _frame_records(source_ids, list(source_ids.columns)),
                    SOURCE_IDS_KEY,
                ),
                "season_stats": _upsert(
                    conn,
                    fact_player_season_stats,
                    _frame_records(season_stats, list(fact_player_season_stats.columns.keys())),
                    SEASON_STATS_KEY,
                ),
                "salaries": _upsert(
                    conn,
                    fact_player_salaries,
                    _frame_records(salaries, list(fact_player_salaries.columns.keys())),
                    SALARIES_KEY,
                ),
                "transfers": _upsert(
                    conn,
                    fact_transfers,
                    _frame_records(transfers, list(fact_transfers.columns.keys())),
                    TRANSFERS_KEY,
                ),
                "replaced_transfer_proxies": _delete_replaced_transfer_proxies(
                    conn,
                    inputs.replaced_transfer_proxies,
                ),
                "club_spells": _replace_club_spells(
                    conn,
                    build_club_spells(_read_fact_transfers(conn)),
                ),
                "market_values": _upsert(
                    conn,
                    fact_market_values,
                    _frame_records(market_values, list(fact_market_values.columns.keys())),
                    MARKET_VALUES_KEY,
                ),
                "player_profiles": _upsert(
                    conn,
                    fact_player_profile,
                    _frame_records(profiles, list(fact_player_profile.columns.keys())),
                    PLAYER_PROFILE_KEY,
                ),
            }
            _delete_stale(
                conn,
                team_ids=teams["team_id"].to_list(),
                player_ids=players["player_id"].to_list(),
                source_keys=list(
                    source_ids.select("source", "source_player_id").iter_rows(named=False)
                ),
            )
            counts["departed_forecasts"] = mark_departed_forecasts(conn)
    finally:
        engine.dispose()
    logger.info("Loaded warehouse %s", counts)
    return counts


def apply_ddl(engine: Engine) -> None:
    """Run `001_init_tables.sql`. Existing tables are left in place."""
    statements = sql_statements(migration_path().read_text(encoding="utf-8"))
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m load",
        description="Resolve players and upsert core and facts into Postgres.",
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--asa-root", type=Path, default=None)
    parser.add_argument("--tm-root", type=Path, default=None)
    parser.add_argument("--scrape-root", type=Path, default=None)
    parser.add_argument("--roster-root", type=Path, default=None)
    parser.add_argument("--audit-path", type=Path, default=None)
    parser.add_argument("--roster-audit-path", type=Path, default=None)
    parser.add_argument(
        "--no-scrape-players",
        action="store_true",
        help="Do not append scrape-only Transfermarkt ids",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    from load.roster_designation import default_roster_audit_path
    from resolve.entity_matcher import default_audit_path

    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        inputs = load_inputs(
            asa_root=args.asa_root,
            tm_root=args.tm_root,
            scrape_root=args.scrape_root,
            include_scrape_players=not args.no_scrape_players,
            roster_root=args.roster_root,
        )
        audit_path = args.audit_path or default_audit_path()
        roster_audit_path = args.roster_audit_path or default_roster_audit_path()
        write_audit(inputs.resolution.audit, audit_path)
        write_audit(inputs.roster_audit, roster_audit_path)
        counts = load_warehouse(resolve_database_url(args.database_url), inputs)
    except (FileNotFoundError, RuntimeError, ValueError, OperationalError) as exc:
        print(str(exc).splitlines()[0], file=sys.stderr)
        return 1
    print(
        "Loaded warehouse "
        + ", ".join(f"{name}={count}" for name, count in counts.items())
        + f"; audit_path={audit_path}; roster_audit_path={roster_audit_path}"
    )
    return 0


def _align_frame(frame: pl.DataFrame, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    if frame.is_empty() and frame.width == 0:
        return pl.DataFrame(schema=schema)
    aligned = frame
    for name, dtype in schema.items():
        if name not in aligned.columns:
            aligned = aligned.with_columns(pl.lit(None).cast(dtype).alias(name))
        else:
            aligned = aligned.with_columns(pl.col(name).cast(dtype, strict=False))
    return aligned.select(list(schema))


def _with_asa_ids(frame: pl.DataFrame, source_ids: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return frame.with_columns(
            pl.lit(None).cast(pl.Utf8).alias("player_id"),
            pl.lit(None).cast(pl.Utf8).alias("team_id"),
        )
    return _attach_team_id(_attach_player_id(frame, source_ids, "asa", "asa_player_id"), teams)


def _with_tm_player(frame: pl.DataFrame, source_ids: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return frame.with_columns(pl.lit(None).cast(pl.Utf8).alias("player_id"))
    return _attach_player_id(frame, source_ids, "transfermarkt", "tm_player_id")


def _attach_player_id(
    frame: pl.DataFrame,
    source_ids: pl.DataFrame,
    source: str,
    key: str,
) -> pl.DataFrame:
    lookup = source_ids.filter(pl.col("source") == source).select(
        pl.col("source_player_id").alias(key),
        "player_id",
    )
    if lookup.is_empty():
        return frame.with_columns(pl.lit(None).cast(pl.Utf8).alias("player_id"))
    return frame.join(lookup, on=key, how="left")


def _attach_team_id(frame: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    lookup = teams.select("asa_team_id", "team_id")
    if lookup.is_empty() or "asa_team_id" not in frame.columns:
        return frame.with_columns(pl.lit(None).cast(pl.Utf8).alias("team_id"))
    return frame.join(lookup, on="asa_team_id", how="left")


def _prepare_salaries(frame: pl.DataFrame) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "competition_id": pl.Utf8,
        "asa_player_id": pl.Utf8,
        "asa_team_id": pl.Utf8,
        "season": pl.Int64,
        "mlspa_release": pl.Utf8,
        "position": pl.Utf8,
        "base_salary": pl.Float64,
        "guaranteed_compensation": pl.Float64,
        "roster_designation": pl.Utf8,
        "pulled_at": _PULLED_AT,
    }
    prepared = _prepare_keyed(frame, schema, SALARIES_KEY, defaults={"mlspa_release": ""})
    if prepared.is_empty():
        return prepared
    return prepared.with_columns(pl.col("mlspa_release").fill_null(""))


def _prepare_keyed(
    frame: pl.DataFrame,
    schema: dict[str, pl.DataType],
    key: tuple[str, ...],
    *,
    defaults: dict[str, str] | None = None,
    required: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    prepared = _align_frame(frame, schema)
    if defaults:
        prepared = prepared.with_columns(
            [pl.col(name).fill_null(value) for name, value in defaults.items()]
        )
    if prepared.is_empty():
        return prepared
    required_cols = required or key
    present = pl.all_horizontal([pl.col(name).is_not_null() for name in required_cols])
    return prepared.filter(present).unique(subset=list(key), keep="last")


def _transfer_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "transfer_date": pl.Date,
        "from_tm_club_id": pl.Utf8,
        "to_tm_club_id": pl.Utf8,
        "transfer_season": pl.Utf8,
        "from_club_name": pl.Utf8,
        "to_club_name": pl.Utf8,
        "from_competition_id": pl.Utf8,
        "to_competition_id": pl.Utf8,
        "competition_id": pl.Utf8,
        "fee_eur": pl.Int64,
        "fee_kind": pl.Utf8,
        "tm_market_value_eur": pl.Int64,
        "contract_expiration_date": pl.Date,
        "contract_months_remaining": pl.Int64,
        "contract_source": pl.Utf8,
        "pulled_at": _PULLED_AT,
    }


def _market_value_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "as_of_date": pl.Date,
        "tm_club_id": pl.Utf8,
        "tm_market_value_eur": pl.Int64,
        "club_name": pl.Utf8,
        "competition_id": pl.Utf8,
        "pulled_at": _PULLED_AT,
    }


def _player_profile_schema() -> dict[str, pl.DataType]:
    return {
        "tm_player_id": pl.Utf8,
        "as_of_date": pl.Date,
        "tm_club_id": pl.Utf8,
        "club_name": pl.Utf8,
        "competition_id": pl.Utf8,
        "tm_market_value_eur": pl.Int64,
        "contract_expiration_date": pl.Date,
        "contract_months_remaining": pl.Int64,
        "pulled_at": _PULLED_AT,
    }


def _profile_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """Profile player rows keyed by scrape day. Missing as_of_date uses pulled_at."""
    if frame.is_empty():
        return frame
    prepared = frame
    if "as_of_date" not in prepared.columns:
        prepared = prepared.with_columns(pl.lit(None).cast(pl.Date).alias("as_of_date"))
    if "pulled_at" in prepared.columns:
        prepared = prepared.with_columns(
            pl.coalesce(
                pl.col("as_of_date").cast(pl.Date, strict=False),
                pl.col("pulled_at").cast(pl.Datetime(time_zone="UTC"), strict=False).dt.date(),
            ).alias("as_of_date")
        )
    return prepared


def _frame_records(frame: pl.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    if frame.is_empty():
        return []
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
    return selected.to_dicts()


def _upsert(conn: Connection, table: Table, rows: list[dict[str, Any]], key: tuple[str, ...]) -> int:
    if not rows:
        return 0
    update_cols = [column.name for column in table.columns if column.name not in key]
    for start in range(0, len(rows), CHUNK_SIZE):
        batch = rows[start : start + CHUNK_SIZE]
        stmt = pg_insert(table).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=list(key),
            set_={name: stmt.excluded[name] for name in update_cols},
        )
        conn.execute(stmt)
    return len(rows)


def _prepare_team_keys(conn: Connection, team_ids: list[str]) -> None:
    """Free unique club ids held by teams this run no longer emits."""
    conn.execute(text("CREATE TEMP TABLE load_team_ids (team_id text PRIMARY KEY) ON COMMIT DROP"))
    _insert_values(conn, "INSERT INTO load_team_ids (team_id) VALUES (:team_id)", "team_id", team_ids)
    conn.execute(
        text(
            """
            UPDATE core.dim_teams AS team
            SET asa_team_id = NULL, tm_club_id = NULL
            WHERE NOT EXISTS (
                SELECT 1 FROM load_team_ids AS incoming
                WHERE incoming.team_id = team.team_id
            )
            """
        )
    )


_TRANSFER_READ_SCHEMA: dict[str, pl.DataType] = {
    "tm_player_id": pl.Utf8,
    "transfer_date": pl.Date,
    "from_tm_club_id": pl.Utf8,
    "to_tm_club_id": pl.Utf8,
    "to_club_name": pl.Utf8,
    "to_competition_id": pl.Utf8,
    "player_id": pl.Utf8,
}


def _read_fact_transfers(conn: Connection) -> pl.DataFrame:
    """Transfer rows visible in this transaction, after the proxy delete."""
    result = conn.execute(
        text(
            """
            SELECT
                tm_player_id,
                transfer_date,
                from_tm_club_id,
                to_tm_club_id,
                to_club_name,
                to_competition_id,
                player_id
            FROM facts.fact_transfers
            """
        )
    )
    rows = [dict(row) for row in result.mappings()]
    if not rows:
        return pl.DataFrame(schema=_TRANSFER_READ_SCHEMA)
    return pl.DataFrame(rows, schema=_TRANSFER_READ_SCHEMA)


def _replace_club_spells(conn: Connection, spells: pl.DataFrame) -> int:
    """Delete every spell and insert this derivation. The table is fully derived."""
    conn.execute(text("DELETE FROM facts.fact_club_spells"))
    if spells.is_empty():
        return 0
    rows = _frame_records(spells, list(fact_club_spells.columns.keys()))
    for start in range(0, len(rows), CHUNK_SIZE):
        conn.execute(pg_insert(fact_club_spells).values(rows[start : start + CHUNK_SIZE]))
    return len(rows)


def _delete_replaced_transfer_proxies(conn: Connection, proxies: pl.DataFrame) -> int:
    """Delete 1 July scrape rows whose player and clubs now have a real date."""
    if proxies.is_empty():
        return 0
    conn.execute(
        text(
            """
            CREATE TEMP TABLE load_replaced_transfers (
                tm_player_id text NOT NULL,
                transfer_date date NOT NULL,
                from_tm_club_id text NOT NULL,
                to_tm_club_id text NOT NULL,
                PRIMARY KEY (
                    tm_player_id, transfer_date, from_tm_club_id, to_tm_club_id
                )
            ) ON COMMIT DROP
            """
        )
    )
    rows = proxies.select(list(TRANSFERS_KEY)).unique().to_dicts()
    conn.execute(
        text(
            """
            INSERT INTO load_replaced_transfers (
                tm_player_id, transfer_date, from_tm_club_id, to_tm_club_id
            ) VALUES (
                :tm_player_id, :transfer_date, :from_tm_club_id, :to_tm_club_id
            )
            """
        ),
        rows,
    )
    result = conn.execute(
        text(
            """
            DELETE FROM facts.fact_transfers AS transfer
            WHERE EXISTS (
                SELECT 1 FROM load_replaced_transfers AS incoming
                WHERE incoming.tm_player_id = transfer.tm_player_id
                  AND incoming.transfer_date = transfer.transfer_date
                  AND incoming.from_tm_club_id = transfer.from_tm_club_id
                  AND incoming.to_tm_club_id = transfer.to_tm_club_id
            )
            """
        )
    )
    deleted = result.rowcount or 0
    logger.info("Deleted %s replaced 1 July transfer proxies", deleted)
    return deleted


def _delete_stale(
    conn: Connection,
    *,
    team_ids: list[str],
    player_ids: list[str],
    source_keys: list[tuple[Any, Any]],
) -> None:
    conn.execute(
        text("CREATE TEMP TABLE load_player_ids (player_id text PRIMARY KEY) ON COMMIT DROP")
    )
    conn.execute(
        text(
            """
            CREATE TEMP TABLE load_source_ids (
                source text NOT NULL,
                source_player_id text NOT NULL,
                PRIMARY KEY (source, source_player_id)
            ) ON COMMIT DROP
            """
        )
    )
    _insert_values(
        conn,
        "INSERT INTO load_player_ids (player_id) VALUES (:player_id)",
        "player_id",
        player_ids,
    )
    if source_keys:
        conn.execute(
            text(
                "INSERT INTO load_source_ids (source, source_player_id) "
                "VALUES (:source, :source_player_id)"
            ),
            [{"source": source, "source_player_id": source_id} for source, source_id in source_keys],
        )
    conn.execute(
        text(
            """
            DELETE FROM core.player_source_ids AS source_row
            WHERE NOT EXISTS (
                SELECT 1 FROM load_source_ids AS incoming
                WHERE incoming.source = source_row.source
                  AND incoming.source_player_id = source_row.source_player_id
            )
            """
        )
    )
    conn.execute(
        text(
            """
            DELETE FROM core.dim_players AS player
            WHERE NOT EXISTS (
                SELECT 1 FROM load_player_ids AS incoming
                WHERE incoming.player_id = player.player_id
            )
            """
        )
    )
    conn.execute(
        text(
            """
            DELETE FROM core.dim_teams AS team
            WHERE NOT EXISTS (
                SELECT 1 FROM load_team_ids AS incoming
                WHERE incoming.team_id = team.team_id
            )
            """
        )
    )


def _insert_values(conn: Connection, statement: str, key: str, values: list[str]) -> None:
    if not values:
        return
    conn.execute(text(statement), [{key: value} for value in values])


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text_value = str(value).strip()
    if not text_value or text_value.lower() in {"none", "null", "nan"}:
        return None
    return text_value


if __name__ == "__main__":
    sys.exit(main())
