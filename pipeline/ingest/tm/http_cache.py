"""Date-keyed raw HTML cache for Transfermarkt responses."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

Transport = Literal["httpx", "playwright", "cache"]


@dataclass(frozen=True)
class CacheMeta:
    url: str
    status: int
    transport: Transport
    fetched_at: str
    content_hash: str


def url_hash(url: str) -> str:
    """Stable short key for a canonical Transfermarkt URL."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


class HtmlCache:
    """Store HTML under ``cache_dir/YYYY-MM-DD/<url_hash>.html`` with sidecar meta."""

    def __init__(self, cache_dir: Path, *, as_of: date | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.as_of = as_of or datetime.now(UTC).date()

    def day_dir(self) -> Path:
        return self.cache_dir / self.as_of.isoformat()

    def _paths(self, url: str) -> tuple[Path, Path]:
        key = url_hash(url)
        folder = self.day_dir()
        return folder / f"{key}.html", folder / f"{key}.meta.json"

    def get(self, url: str) -> tuple[str, CacheMeta] | None:
        html_path, meta_path = self._paths(url)
        if not html_path.is_file() or not meta_path.is_file():
            return None
        html = html_path.read_text(encoding="utf-8")
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = CacheMeta(
            url=str(raw["url"]),
            status=int(raw["status"]),
            transport=raw["transport"],
            fetched_at=str(raw["fetched_at"]),
            content_hash=str(raw["content_hash"]),
        )
        logger.info("HTML cache hit for %s (%s)", url, html_path.name)
        return html, meta

    def put(
        self,
        url: str,
        html: str,
        *,
        status: int,
        transport: Transport,
        fetched_at: datetime | None = None,
    ) -> CacheMeta:
        html_path, meta_path = self._paths(url)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        fetched = fetched_at or datetime.now(UTC)
        content_hash = hashlib.sha256(html.encode("utf-8")).hexdigest()[:16]
        meta = CacheMeta(
            url=url,
            status=status,
            transport=transport,
            fetched_at=fetched.isoformat(),
            content_hash=content_hash,
        )
        html_path.write_text(html, encoding="utf-8")
        meta_path.write_text(json.dumps(asdict(meta), indent=2) + "\n", encoding="utf-8")
        logger.info("Cached HTML for %s via %s -> %s", url, transport, html_path.name)
        return meta
