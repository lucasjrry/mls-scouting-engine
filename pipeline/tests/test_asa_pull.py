from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from ingest.asa import pull_asa, pull_goals_added_season, pull_salaries_season


class FakeAsaClient:
    def __init__(self, payloads: dict[str, pl.DataFrame]):
        self.payloads = payloads
        self.calls: list[tuple[str, dict]] = []

    def _record(self, name: str, **kwargs) -> pl.DataFrame:
        self.calls.append((name, kwargs))
        return self.payloads.get(name, pl.DataFrame())

    def get_players(self, **kwargs):
        return self._record("get_players", **kwargs)

    def get_teams(self, **kwargs):
        return self._record("get_teams", **kwargs)

    def get_player_goals_added(self, **kwargs):
        return self._record("get_player_goals_added", **kwargs)

    def get_goalkeeper_goals_added(self, **kwargs):
        return self._record("get_goalkeeper_goals_added", **kwargs)

    def get_player_xpass(self, **kwargs):
        return self._record("get_player_xpass", **kwargs)

    def get_player_salaries(self, **kwargs):
        return self._record("get_player_salaries", **kwargs)


def test_pull_goals_added_skips_empty_season(tmp_path: Path):
    client = FakeAsaClient({})
    rows = pull_goals_added_season(
        client,
        competition_id="mlsnp",
        season=2019,
        stage_name="Regular Season",
        raw_root=tmp_path,
        pulled_at=datetime(2026, 11, 30, tzinfo=UTC),
    )
    assert rows == 0
    assert not list(tmp_path.rglob("*.parquet"))


def test_pull_salaries_skipped_for_mlsnp(tmp_path: Path):
    client = FakeAsaClient(
        {
            "get_player_salaries": pl.DataFrame(
                {
                    "player_id": ["x"],
                    "team_id": ["t"],
                    "season_name": [2025],
                    "position": ["M"],
                    "base_salary": [1],
                    "guaranteed_compensation": [1],
                    "mlspa_release": ["2025-05-23"],
                }
            )
        }
    )
    rows = pull_salaries_season(
        client,
        competition_id="mlsnp",
        season=2025,
        raw_root=tmp_path,
        pulled_at=datetime(2026, 11, 30, tzinfo=UTC),
    )
    assert rows == 0
    assert client.calls == []


def test_pull_asa_writes_parquet_for_populated_season(tmp_path: Path):
    outfield = pl.DataFrame(
        [
            {
                "player_id": "p1",
                "team_id": "t1",
                "season_name": "2025",
                "general_position": "CM",
                "minutes_played": 900,
                "data": [
                    {
                        "action_type": "Passing",
                        "goals_added_raw": 1.0,
                        "goals_added_above_avg": 0.0,
                        "count_actions": 10,
                    }
                ],
            }
        ]
    )
    xpass = pl.DataFrame(
        [
            {
                "player_id": "p1",
                "team_id": "t1",
                "season_name": "2025",
                "general_position": "CM",
                "minutes_played": 900,
                "attempted_passes": 100,
                "xpass_completion_percentage": 0.8,
                "count_games": 10,
            }
        ]
    )
    salaries = pl.DataFrame(
        [
            {
                "player_id": "p1",
                "team_id": "t1",
                "season_name": 2025,
                "position": "M",
                "base_salary": 100000,
                "guaranteed_compensation": 120000,
                "mlspa_release": "2025-05-23",
            }
        ]
    )
    client = FakeAsaClient(
        {
            "get_players": pl.DataFrame(
                [{"player_id": "p1", "player_name": "Test", "season_name": ["2025"]}]
            ),
            "get_teams": pl.DataFrame([{"team_id": "t1", "team_name": "Club"}]),
            "get_player_goals_added": outfield,
            "get_goalkeeper_goals_added": pl.DataFrame(),
            "get_player_xpass": xpass,
            "get_player_salaries": salaries,
        }
    )

    counts = pull_asa(
        competitions=["mls"],
        season_start=2025,
        season_end=2025,
        stage="regular",
        raw_root=tmp_path,
        client=client,
    )

    assert counts["goals_added"] == 1
    assert counts["xpass"] == 1
    assert counts["salaries"] == 1
    assert (
        tmp_path
        / "competition_id=mls"
        / "dataset=player_goals_added"
        / "season=2025"
        / "data.parquet"
    ).exists()
    assert (
        tmp_path / "competition_id=mls" / "dataset=salaries" / "season=2025" / "data.parquet"
    ).exists()
