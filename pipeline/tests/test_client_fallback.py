"""Offline tests for httpx → Playwright fallback and cache reuse."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ingest.tm.client import CachedHtmlClient, looks_blocked
from ingest.tm.constants import club_squad_url
from ingest.tm.http_cache import HtmlCache

FIXTURES = Path(__file__).parent / "fixtures" / "tm_html"
URL = "https://www.transfermarkt.com/major-league-soccer/transfers/wettbewerb/MLS1/plus/?saison_id=2026"
KADER_URL = club_squad_url("atlanta-united-fc", "51663", 2026)


def test_looks_blocked_on_challenge_html():
    cf = (FIXTURES / "blocked_challenge.html").read_text(encoding="utf-8")
    aws = (FIXTURES / "aws_waf_challenge.html").read_text(encoding="utf-8")
    good = (FIXTURES / "mls_transfers.html").read_text(encoding="utf-8")

    assert looks_blocked(200, cf)
    assert looks_blocked(202, aws)
    assert looks_blocked(200, aws)
    assert looks_blocked(403, "<html>nope</html>")
    assert looks_blocked(200, "<html>short</html>")
    # Long page without Transfermarkt markers is still treated as a challenge shell.
    assert looks_blocked(200, "<html>" + ("x" * 5_000) + "</html>")
    assert not looks_blocked(200, good)
    # Stale AWS WAF status must not reject a real MLS DOM after the challenge clears.
    assert not looks_blocked(202, good)


def test_cache_hit_skips_transport(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    good = (FIXTURES / "mls_transfers.html").read_text(encoding="utf-8")
    cache.put(URL, good, status=200, transport="httpx")

    def boom(_url: str) -> tuple[int, str]:
        raise AssertionError("network should not be called on cache hit")

    client = CachedHtmlClient(
        cache,
        transport="auto",
        sleep_fn=lambda _s: None,
        httpx_get=boom,
        playwright_get=boom,
        jitter_seconds=(0.0, 0.0),
    )
    assert "John Doe" in client.get(URL)


def test_poisoned_challenge_cache_is_ignored(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    aws = (FIXTURES / "aws_waf_challenge.html").read_text(encoding="utf-8")
    good = (FIXTURES / "mls_transfers.html").read_text(encoding="utf-8")
    cache.put(URL, aws, status=202, transport="httpx")
    calls: list[str] = []

    def httpx_get(url: str) -> tuple[int, str]:
        calls.append(f"httpx:{url}")
        return 200, good

    client = CachedHtmlClient(
        cache,
        transport="httpx",
        sleep_fn=lambda _s: None,
        httpx_get=httpx_get,
        jitter_seconds=(0.0, 0.0),
    )
    assert "John Doe" in client.get(URL)
    assert calls == [f"httpx:{URL}"]


def test_auto_falls_back_to_playwright_and_caches(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    aws = (FIXTURES / "aws_waf_challenge.html").read_text(encoding="utf-8")
    good = (FIXTURES / "mls_transfers.html").read_text(encoding="utf-8")
    calls: list[str] = []

    def httpx_get(url: str) -> tuple[int, str]:
        calls.append(f"httpx:{url}")
        return 202, aws

    def playwright_get(url: str) -> tuple[int, str]:
        calls.append(f"playwright:{url}")
        return 200, good

    client = CachedHtmlClient(
        cache,
        transport="auto",
        sleep_fn=lambda _s: None,
        httpx_get=httpx_get,
        playwright_get=playwright_get,
        jitter_seconds=(0.0, 0.0),
    )
    html = client.get(URL)
    assert "John Doe" in html
    assert calls == [f"httpx:{URL}", f"playwright:{URL}"]

    hit = cache.get(URL)
    assert hit is not None
    assert hit[1].status == 200
    assert hit[1].transport == "playwright"


def test_blocked_response_is_not_cached(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    aws = (FIXTURES / "aws_waf_challenge.html").read_text(encoding="utf-8")

    client = CachedHtmlClient(
        cache,
        transport="playwright",
        sleep_fn=lambda _s: None,
        playwright_get=lambda _url: (202, aws),
        jitter_seconds=(0.0, 0.0),
    )
    with pytest.raises(RuntimeError, match="blocked playwright"):
        client.get(URL)
    assert cache.get(URL) is None


def test_httpx_only_raises_when_blocked(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    aws = (FIXTURES / "aws_waf_challenge.html").read_text(encoding="utf-8")

    client = CachedHtmlClient(
        cache,
        transport="httpx",
        sleep_fn=lambda _s: None,
        httpx_get=lambda _url: (202, aws),
        jitter_seconds=(0.0, 0.0),
    )
    with pytest.raises(RuntimeError, match="blocked httpx"):
        client.get(URL)


def test_cache_only_raises_on_miss(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    client = CachedHtmlClient(
        cache,
        cache_only=True,
        sleep_fn=lambda _s: None,
        jitter_seconds=(0.0, 0.0),
    )
    with pytest.raises(FileNotFoundError, match="cache miss"):
        client.get(URL)


def test_cache_only_raises_on_poisoned_entry(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    aws = (FIXTURES / "aws_waf_challenge.html").read_text(encoding="utf-8")
    cache.put(URL, aws, status=202, transport="httpx")

    client = CachedHtmlClient(
        cache,
        cache_only=True,
        sleep_fn=lambda _s: None,
        jitter_seconds=(0.0, 0.0),
    )
    with pytest.raises(FileNotFoundError, match="cache miss"):
        client.get(URL)


def test_empty_kader_html_is_not_cached(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    empty = (FIXTURES / "empty_squad.html").read_text(encoding="utf-8")

    client = CachedHtmlClient(
        cache,
        transport="playwright",
        sleep_fn=lambda _s: None,
        playwright_get=lambda _url: (200, empty),
        jitter_seconds=(0.0, 0.0),
    )
    with pytest.raises(RuntimeError, match="kader page is empty"):
        client.get(KADER_URL)
    assert cache.get(KADER_URL) is None


def test_empty_kader_cache_entry_is_ignored(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    empty = (FIXTURES / "empty_squad.html").read_text(encoding="utf-8")
    good = (FIXTURES / "atlanta_squad.html").read_text(encoding="utf-8")
    cache.put(KADER_URL, empty, status=200, transport="playwright")
    calls: list[str] = []

    def playwright_get(url: str) -> tuple[int, str]:
        calls.append(url)
        return 200, good

    client = CachedHtmlClient(
        cache,
        transport="playwright",
        sleep_fn=lambda _s: None,
        playwright_get=playwright_get,
        jitter_seconds=(0.0, 0.0),
    )
    html = client.get(KADER_URL)
    assert "Striker One" in html
    assert calls == [KADER_URL]


def test_playwright_session_reused_across_gets(tmp_path: Path, monkeypatch):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    good = (FIXTURES / "mls_transfers.html").read_text(encoding="utf-8")
    created: list[object] = []

    class FakeSession:
        def __init__(self, **_kwargs: object) -> None:
            created.append(self)
            self.fetches: list[str] = []
            self.closed = False

        def fetch(self, url: str) -> tuple[int, str]:
            self.fetches.append(url)
            return 200, good

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("ingest.tm.client.PlaywrightSession", FakeSession)

    url_a = f"{URL}&club=a"
    url_b = f"{URL}&club=b"
    client = CachedHtmlClient(
        cache,
        transport="playwright",
        use_cache=False,
        sleep_fn=lambda _s: None,
        jitter_seconds=(0.0, 0.0),
    )
    assert "John Doe" in client.get(url_a)
    assert "John Doe" in client.get(url_b)
    assert len(created) == 1
    assert created[0].fetches == [url_a, url_b]  # type: ignore[attr-defined]
    client.close()
    assert created[0].closed is True  # type: ignore[attr-defined]

