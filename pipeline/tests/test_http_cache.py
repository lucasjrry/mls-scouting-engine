"""Tests for the date-keyed Transfermarkt HTML cache."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from ingest.tm.http_cache import HtmlCache, url_hash


def test_url_hash_is_stable():
    assert url_hash("https://example.com/a") == url_hash("https://example.com/a")
    assert url_hash("https://example.com/a") != url_hash("https://example.com/b")


def test_html_cache_round_trip(tmp_path: Path):
    cache = HtmlCache(tmp_path, as_of=date(2026, 12, 1))
    url = "https://www.transfermarkt.com/example"
    assert cache.get(url) is None

    meta = cache.put(url, "<html>ok</html>", status=200, transport="httpx")
    assert meta.transport == "httpx"
    assert meta.content_hash

    hit = cache.get(url)
    assert hit is not None
    html, loaded = hit
    assert html == "<html>ok</html>"
    assert loaded.url == url
    assert (tmp_path / "2026-12-01" / f"{url_hash(url)}.html").is_file()
    assert (tmp_path / "2026-12-01" / f"{url_hash(url)}.meta.json").is_file()
