"""Offline tests for ScrapedTransfermarktSource and mode-scoped Parquet writes."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

from ingest.cli import main
from ingest.tm.client import CachedHtmlClient
from ingest.tm.constants import (
    CONTRACT_SOURCE_PROFILE,
    CONTRACT_SOURCE_SCRAPE,
    club_squad_url,
    mls_latest_transfers_url,
    mls_squad_saison_id,
    mls_transfers_url,
    player_profile_url,
    player_transfers_url,
)
from ingest.tm.http_cache import HtmlCache
from ingest.tm.parse_profile import player_ids_from_html
from ingest.tm.pull import pull_transfermarkt
from ingest.tm.scrape import ScrapedTransfermarktSource, default_season

FIXTURES = Path(__file__).parent / "fixtures" / "tm_html"
PULLED_AT = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)
SEASON = 2026


def _write_clubs_yaml(path: Path) -> Path:
    payload = {
        "clubs": [
            {
                "tm_club_id": "69261",
                "slug": "inter-miami-cf",
                "name": "Inter Miami CF",
            },
            {
                "tm_club_id": "51663",
                "slug": "atlanta-united-fc",
                "name": "Atlanta United FC",
            },
        ]
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _fixture_client(tmp_path: Path) -> CachedHtmlClient:
    cache = HtmlCache(tmp_path / "cache", as_of=PULLED_AT.date())
    pages = {
        mls_transfers_url(SEASON): (FIXTURES / "mls_transfers.html").read_text(
            encoding="utf-8"
        ),
        club_squad_url("inter-miami-cf", "69261", SEASON): (
            FIXTURES / "inter_miami_squad.html"
        ).read_text(encoding="utf-8"),
        club_squad_url("atlanta-united-fc", "51663", SEASON): (
            FIXTURES / "atlanta_squad.html"
        ).read_text(encoding="utf-8"),
    }

    def httpx_get(url: str) -> tuple[int, str]:
        if url not in pages:
            raise AssertionError(f"unexpected URL in test: {url}")
        return 200, pages[url]

    return CachedHtmlClient(
        cache,
        transport="httpx",
        sleep_fn=lambda _s: None,
        httpx_get=httpx_get,
        playwright_get=lambda _url: (_ for _ in ()).throw(
            AssertionError("playwright should not run")
        ),
        jitter_seconds=(0.0, 0.0),
    )


def test_default_season_is_mode_aware():
    year = datetime.now(UTC).year
    assert default_season("transfers") == year
    assert default_season("valuations") == mls_squad_saison_id(year)
    assert default_season("valuations") == year - 1
    assert mls_squad_saison_id(2026) == 2025


def test_transfers_mode_source(tmp_path: Path):
    clubs_path = _write_clubs_yaml(tmp_path / "clubs.yaml")
    source = ScrapedTransfermarktSource(
        _fixture_client(tmp_path),
        mode="transfers",
        season=SEASON,
        clubs_path=clubs_path,
        pulled_at=PULLED_AT,
    )
    transfers = source.load_transfers()
    clubs = source.load_clubs()
    assert transfers.height == 3
    assert clubs.height == 2
    assert source.load_players().height == 0
    assert source.load_valuations().height == 0
    assert transfers["contract_source"].unique().to_list() == [CONTRACT_SOURCE_SCRAPE]
    assert set(source.datasets_for_mode()) == {"transfers", "clubs"}


def test_valuations_mode_source(tmp_path: Path):
    clubs_path = _write_clubs_yaml(tmp_path / "clubs.yaml")
    source = ScrapedTransfermarktSource(
        _fixture_client(tmp_path),
        mode="valuations",
        season=SEASON,
        clubs_path=clubs_path,
        pulled_at=PULLED_AT,
    )
    players = source.load_players()
    valuations = source.load_valuations()
    clubs = source.load_clubs()
    assert players.height == 4
    assert valuations.height == 4
    assert clubs.height == 2
    assert source.load_transfers().height == 0
    assert players["contract_source"].unique().to_list() == [CONTRACT_SOURCE_SCRAPE]
    assert valuations["as_of_date"].unique().to_list() == [PULLED_AT.date()]
    messi = players.filter(pl.col("tm_player_id") == "28003").row(0, named=True)
    assert messi["tm_market_value_eur"] == 25_000_000
    assert messi["contract_months_remaining"] == 0  # expires Dec 31 vs as_of Dec 1


def test_valuations_mode_rejects_all_empty_squads(tmp_path: Path):
    clubs_path = _write_clubs_yaml(tmp_path / "clubs.yaml")
    empty = (FIXTURES / "empty_squad.html").read_text(encoding="utf-8")
    cache = HtmlCache(tmp_path / "cache", as_of=PULLED_AT.date())

    def httpx_get(url: str) -> tuple[int, str]:
        assert "/kader/verein/" in url
        return 200, empty

    client = CachedHtmlClient(
        cache,
        transport="httpx",
        sleep_fn=lambda _s: None,
        httpx_get=httpx_get,
        jitter_seconds=(0.0, 0.0),
    )
    source = ScrapedTransfermarktSource(
        client,
        mode="valuations",
        season=2026,
        clubs_path=clubs_path,
        pulled_at=PULLED_AT,
    )
    with pytest.raises(RuntimeError, match="kader page is empty|parsed 0 players"):
        source.load_players()


def test_mode_scoped_parquet_does_not_blank_sibling(tmp_path: Path):
    clubs_path = _write_clubs_yaml(tmp_path / "clubs.yaml")
    raw_root = tmp_path / "raw"
    client = _fixture_client(tmp_path)

    transfers_source = ScrapedTransfermarktSource(
        client,
        mode="transfers",
        season=SEASON,
        clubs_path=clubs_path,
        pulled_at=PULLED_AT,
    )
    pull_transfermarkt(
        transfers_source,
        raw_root=raw_root,
        datasets=transfers_source.datasets_for_mode(),
    )
    assert (raw_root / "dataset=transfers" / "data.parquet").is_file()
    assert not (raw_root / "dataset=players" / "data.parquet").exists()

    # Pretend players parquet already exists from a prior valuations run.
    prior = raw_root / "dataset=players" / "data.parquet"
    prior.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"tm_player_id": ["keep-me"]}).write_parquet(prior)

    pull_transfermarkt(
        transfers_source,
        raw_root=raw_root,
        datasets=transfers_source.datasets_for_mode(),
    )
    kept = pl.read_parquet(prior)
    assert kept["tm_player_id"].to_list() == ["keep-me"]


def test_cli_scrape_transfers_cache_only(tmp_path: Path, monkeypatch):
    clubs_path = _write_clubs_yaml(tmp_path / "clubs.yaml")
    raw_root = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    today = datetime.now(UTC).date()
    cache = HtmlCache(cache_dir, as_of=today)
    cache.put(
        mls_transfers_url(SEASON),
        (FIXTURES / "mls_transfers.html").read_text(encoding="utf-8"),
        status=200,
        transport="httpx",
    )

    real_source = ScrapedTransfermarktSource

    def _source(client, **kwargs):
        kwargs["clubs_path"] = clubs_path
        return real_source(client, **kwargs)

    monkeypatch.setattr("ingest.cli.ScrapedTransfermarktSource", _source)

    code = main(
        [
            "tm",
            "scrape",
            "--mode",
            "transfers",
            "--season",
            str(SEASON),
            "--raw-root",
            str(raw_root),
            "--cache-dir",
            str(cache_dir),
            "--cache-only",
            "-v",
        ]
    )
    assert code == 0
    transfers = pl.read_parquet(raw_root / "dataset=transfers" / "data.parquet")
    assert transfers.height == 3
    clubs = pl.read_parquet(raw_root / "dataset=clubs" / "data.parquet")
    assert clubs.height == 2


def test_cli_scrape_latest_cache_only(tmp_path: Path, monkeypatch):
    clubs_path = _write_clubs_yaml(tmp_path / "clubs.yaml")
    raw_root = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    today = datetime.now(UTC).date()
    cache = HtmlCache(cache_dir, as_of=today)
    latest_html = (FIXTURES / "mls_latest_transfers.html").read_text(encoding="utf-8")
    cache.put(
        mls_latest_transfers_url(),
        latest_html,
        status=200,
        transport="httpx",
    )
    _cache_profile_pages(cache, player_ids_from_html(latest_html))
    prior = raw_root / "dataset=players" / "data.parquet"
    prior.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"tm_player_id": ["keep-me"]}).write_parquet(prior)

    real_source = ScrapedTransfermarktSource

    def _source(client, **kwargs):
        if kwargs.get("mode") == "profile":
            kwargs.pop("clubs_path", None)
        else:
            kwargs["clubs_path"] = clubs_path
        return real_source(client, **kwargs)

    monkeypatch.setattr("ingest.cli.ScrapedTransfermarktSource", _source)

    code = main(
        [
            "tm",
            "scrape",
            "--mode",
            "latest",
            "--raw-root",
            str(raw_root),
            "--cache-dir",
            str(cache_dir),
            "--cache-only",
            "-v",
        ]
    )
    assert code == 0
    transfers = pl.read_parquet(raw_root / "dataset=transfers" / "data.parquet")
    assert transfers.height == 3
    assert transfers.filter(pl.col("tm_player_id") == "9004")["to_competition_id"].to_list() == [
        None
    ]
    assert not (raw_root / "dataset=clubs" / "data.parquet").exists()
    assert not (raw_root / "dataset=valuations" / "data.parquet").exists()
    kept = pl.read_parquet(prior)
    assert kept["tm_player_id"].to_list() == ["keep-me"]
    profile = pl.read_parquet(raw_root / "profile=9001" / "dataset=transfers" / "data.parquet")
    assert profile["contract_source"].unique().to_list() == [CONTRACT_SOURCE_PROFILE]
    latest = pl.read_parquet(raw_root / "dataset=transfers" / "data.parquet")
    assert latest.height == 3


def _cache_profile_pages(cache: HtmlCache, player_ids: list[str]) -> None:
    profile_html = (FIXTURES / "player_889425_profile.html").read_text(encoding="utf-8")
    history_html = (FIXTURES / "player_889425_transfers.html").read_text(encoding="utf-8")
    for player_id in player_ids:
        cache.put(player_profile_url(player_id), profile_html, status=200, transport="httpx")
        cache.put(player_transfers_url(player_id), history_html, status=200, transport="httpx")


def test_cli_scrape_profile_cache_only(tmp_path: Path, monkeypatch):
    raw_root = tmp_path / "profile=889425"
    cache_dir = tmp_path / "cache"
    today = datetime.now(UTC).date()
    cache = HtmlCache(cache_dir, as_of=today)
    _cache_profile_pages(cache, ["889425"])
    day_transfers = tmp_path / "dataset=transfers" / "data.parquet"
    day_transfers.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"tm_player_id": ["keep-latest"]}).write_parquet(day_transfers)

    real_source = ScrapedTransfermarktSource

    def _source(client, **kwargs):
        return real_source(client, **kwargs)

    monkeypatch.setattr("ingest.cli.ScrapedTransfermarktSource", _source)

    code = main(
        [
            "tm",
            "scrape",
            "--mode",
            "profile",
            "--player-id",
            "889425",
            "--raw-root",
            str(raw_root),
            "--cache-dir",
            str(cache_dir),
            "--cache-only",
            "-v",
        ]
    )
    assert code == 0
    transfers = pl.read_parquet(raw_root / "dataset=transfers" / "data.parquet")
    players = pl.read_parquet(raw_root / "dataset=players" / "data.parquet")
    valuations = pl.read_parquet(raw_root / "dataset=valuations" / "data.parquet")
    assert date(2026, 7, 15) in transfers["transfer_date"].to_list()
    assert date(2026, 12, 31) in transfers["transfer_date"].to_list()
    assert players["tm_player_id"].to_list() == ["889425"]
    assert players["contract_source"].to_list() == [CONTRACT_SOURCE_PROFILE]
    assert valuations["tm_club_id"].to_list() == ["626"]
    kept = pl.read_parquet(day_transfers)
    assert kept["tm_player_id"].to_list() == ["keep-latest"]
    assert not (raw_root / "dataset=clubs" / "data.parquet").exists()
