"""Polite Transfermarkt HTML client: Playwright session, optional httpx, disk cache."""

from __future__ import annotations

import logging
import os
import random
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Self

import httpx

from ingest.tm.constants import is_kader_url, is_player_transfers_url
from ingest.tm.http_cache import HtmlCache, Transport
from ingest.tm.parse_profile import html_has_transfer_history_rows
from ingest.tm.parse_squad import html_is_empty_squad

logger = logging.getLogger(__name__)

TransportMode = Literal["auto", "httpx", "playwright"]

# Wait until squad/transfer DOM is present, or Yii reports an empty grid.
CONTENT_READY_SELECTOR = (
    "table.items, a[href*='/profil/spieler/'], "
    ".grid-view span.empty, span.empty"
)

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,image/apng,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Sec-Ch-Ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"macOS"',
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}

# Cloudflare / generic challenge shells.
BLOCK_MARKERS: tuple[str, ...] = (
    "cf-browser-verification",
    "cf-challenge",
    "just a moment",
    "attention required",
    "enable javascript and cookies",
    "checking your browser",
    "access denied",
    "request unsuccessful",
)

# AWS WAF interstitial used by Transfermarkt (often HTTP 202).
AWS_WAF_MARKERS: tuple[str, ...] = (
    "awswaf",
    "awswafintegration",
    "gokuprops",
    "challenge.js",
    "challenge-container",
    "token.awswaf.com",
    "javascript is disabled",
)

# Weak markers can appear inside challenge copy ("accessing transfermarkt.com").
WEAK_CONTENT_MARKERS: tuple[str, ...] = (
    "transfermarkt",
)

# Strong markers mean the real league DOM is present.
STRONG_CONTENT_MARKERS: tuple[str, ...] = (
    "table.items",
    'class="items"',
    "wettbewerb",
    "profil/spieler",
)

CONTENT_MARKERS: tuple[str, ...] = WEAK_CONTENT_MARKERS + STRONG_CONTENT_MARKERS

CONSENT_BUTTON_NAMES: tuple[str, ...] = (
    "Accept & continue",
    "Accept and continue",
    "Accept all",
    "ACCEPT ALL",
    "Agree",
    "I agree",
    "OK",
)


def html_has_challenge(html: str) -> bool:
    lowered = html.lower()
    return any(marker in lowered for marker in BLOCK_MARKERS + AWS_WAF_MARKERS)


def html_has_tm_content(html: str) -> bool:
    lowered = html.lower()
    return any(marker in lowered for marker in CONTENT_MARKERS)


def html_has_strong_tm_content(html: str) -> bool:
    lowered = html.lower()
    return any(marker in lowered for marker in STRONG_CONTENT_MARKERS)


def looks_blocked(status: int, html: str) -> bool:
    """Return True when the response is empty, challenged, or not real TM HTML.

    Important: after AWS WAF clears, Playwright may still report the original
    navigation status as 202 even though the DOM is the real league page.
    Strong content markers (squad/transfer tables) win over that stale status.
    """
    if not html or not html.strip():
        return True

    challenge = html_has_challenge(html)
    strong = html_has_strong_tm_content(html)

    # Real MLS DOM — accept even if the first navigation status was 202.
    if strong:
        return False
    if challenge:
        return True
    if status in {401, 403, 429, 503, 202}:
        return True
    return not html_has_tm_content(html)


def _empty_squad_error(url: str) -> RuntimeError:
    return RuntimeError(
        f"Transfermarkt kader page is empty for {url} "
        "(Yii grid shows 'No information'). "
        "MLS squad dropdown labels are saison_id+1 "
        "(UI 2026 → --season 2025). "
        "Empty squad HTML is not cached."
    )


def default_raw_cache_dir() -> Path:
    """Repo-root data/raw/tm/html_cache."""
    return Path(__file__).resolve().parents[3] / "data" / "raw" / "tm" / "html_cache"


def default_playwright_state_path() -> Path:
    """Persisted cookies / localStorage after a successful WAF + consent solve."""
    return (
        Path(__file__).resolve().parents[3]
        / "data"
        / "raw"
        / "tm"
        / "playwright_state.json"
    )


class PlaywrightSession:
    """Long-lived Chromium session reused across Transfermarkt navigations."""

    def __init__(
        self,
        *,
        headed: bool,
        state_path: Path,
        timeout_ms: int,
    ) -> None:
        self.headed = headed
        self.state_path = state_path
        self.timeout_ms = timeout_ms
        self._playwright: object | None = None
        self._browser: object | None = None
        self._context: object | None = None
        self._page: object | None = None

    def fetch(self, url: str) -> tuple[int, str]:
        """Navigate once; on hard failure recreate the browser and retry once."""
        try:
            return self._navigate(url)
        except Exception as exc:  # noqa: BLE001 - recover sticky session failures
            logger.warning(
                "Playwright navigation failed for %s (%s); recreating browser session",
                url,
                exc,
            )
            self.close()
            return self._navigate(url)

    def close(self) -> None:
        page = self._page
        context = self._context
        browser = self._browser
        playwright = self._playwright
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None

        for label, obj, method in (
            ("page", page, "close"),
            ("context", context, "close"),
            ("browser", browser, "close"),
            ("playwright", playwright, "stop"),
        ):
            if obj is None:
                continue
            try:
                getattr(obj, method)()
            except Exception as exc:  # noqa: BLE001 - best-effort teardown
                logger.debug("Playwright %s.%s failed: %s", label, method, exc)

    def _ensure_started(self) -> None:
        if self._page is not None:
            return

        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = _launch_browser(self._playwright, headed=self.headed)
        context_kwargs: dict[str, object] = {
            "user_agent": DEFAULT_HEADERS["User-Agent"],
            "locale": "en-US",
            "viewport": {"width": 1280, "height": 720},
            "extra_http_headers": {
                "Accept-Language": DEFAULT_HEADERS["Accept-Language"],
            },
            "permissions": [],
        }
        if self.state_path.is_file():
            context_kwargs["storage_state"] = str(self.state_path)
            logger.info("Reusing Playwright storage state from %s", self.state_path)

        self._context = self._browser.new_context(**context_kwargs)  # type: ignore[union-attr]
        self._context.add_init_script(  # type: ignore[union-attr]
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
        )
        try:
            self._context.grant_permissions(  # type: ignore[union-attr]
                [],
                origin="https://www.transfermarkt.com",
            )
        except Exception as exc:  # noqa: BLE001 - older Playwright builds differ
            logger.debug("Could not clear site permissions: %s", exc)
        self._page = self._context.new_page()  # type: ignore[union-attr]
        logger.info("Playwright session ready (headed=%s)", self.headed)

    def _navigate(self, url: str) -> tuple[int, str]:
        self._ensure_started()
        page = self._page
        context = self._context
        assert page is not None
        assert context is not None

        response = page.goto(  # type: ignore[attr-defined]
            url,
            wait_until="domcontentloaded",
            timeout=self.timeout_ms,
        )
        status = response.status if response is not None else 0

        _dismiss_cookie_consent(page)
        html = page.content()  # type: ignore[attr-defined]

        if looks_blocked(status, html):
            logger.info(
                "Playwright still blocked for %s; waiting up to %.0fs "
                "(WAF + cookie consent)",
                url,
                self.timeout_ms / 1000,
            )
            status, html = _wait_out_challenge(
                page,
                status=status,
                timeout_ms=self.timeout_ms,
            )
        else:
            # Shell pages can paint before Yii fills table.items — wait for
            # squad/transfer content (or an explicit empty-grid marker).
            status, html = _wait_for_content(
                page,
                status=200,
                timeout_ms=min(self.timeout_ms, 30_000),
            )

        if is_player_transfers_url(url) and not looks_blocked(status, html):
            html = _flatten_transfer_history(page, timeout_ms=min(self.timeout_ms, 30_000))

        if not looks_blocked(status, html):
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            context.storage_state(path=str(self.state_path))  # type: ignore[attr-defined]
            logger.info("Saved Playwright storage state to %s", self.state_path)
            status = 200

        return status, html


class CachedHtmlClient:
    """Fetch Transfermarkt HTML with local cache, jitter, and optional Playwright."""

    def __init__(
        self,
        cache: HtmlCache,
        *,
        transport: TransportMode = "playwright",
        use_cache: bool = True,
        cache_only: bool = False,
        jitter_seconds: tuple[float, float] = (3.0, 6.0),
        timeout_seconds: float = 90.0,
        headed: bool = False,
        state_path: Path | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        httpx_get: Callable[[str], tuple[int, str]] | None = None,
        playwright_get: Callable[[str], tuple[int, str]] | None = None,
    ) -> None:
        self.cache = cache
        self.transport = transport
        self.use_cache = use_cache
        self.cache_only = cache_only
        self.jitter_seconds = jitter_seconds
        self.timeout_seconds = timeout_seconds
        self.headed = headed or os.environ.get("TM_PLAYWRIGHT_HEADED", "").strip() in {
            "1",
            "true",
            "yes",
        }
        self.state_path = state_path or default_playwright_state_path()
        self._sleep = sleep_fn
        self._httpx_get = httpx_get
        self._playwright_get = playwright_get
        self._last_network_at: float | None = None
        self._session: PlaywrightSession | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Tear down a warm Playwright browser if one was opened."""
        if self._session is not None:
            self._session.close()
            self._session = None

    def get(self, url: str) -> str:
        if self.use_cache:
            hit = self.cache.get(url)
            if hit is not None:
                html, meta = hit
                if looks_blocked(meta.status, html):
                    logger.warning(
                        "Ignoring poisoned cache entry for %s (status=%s); refetching",
                        url,
                        meta.status,
                    )
                elif is_kader_url(url) and html_is_empty_squad(html):
                    logger.warning(
                        "Ignoring empty squad cache entry for %s; refetching",
                        url,
                    )
                elif is_player_transfers_url(url) and not html_has_transfer_history_rows(html):
                    logger.warning(
                        "Ignoring transfer-history cache without rendered rows for %s; refetching",
                        url,
                    )
                else:
                    return html

        if self.cache_only:
            raise FileNotFoundError(
                f"HTML cache miss for {url} under {self.cache.day_dir()} "
                "(--cache-only is set)"
            )

        self._respect_jitter()
        status, html, used = self._fetch(url)

        if looks_blocked(status, html):
            raise RuntimeError(
                f"Transfermarkt blocked {used} for {url} (status={status}). "
                "Got a bot-challenge or incomplete page, not league HTML. "
                "Retry with: --transport playwright --headed --no-cache "
                "(or set TM_PLAYWRIGHT_HEADED=1). Challenge pages are not cached."
            )

        if is_kader_url(url) and html_is_empty_squad(html):
            raise _empty_squad_error(url)

        if is_player_transfers_url(url) and not html_has_transfer_history_rows(html):
            raise RuntimeError(
                f"Transfermarkt transfer history did not render rows for {url}. "
                "The page layout may have changed; refusing to cache an empty history."
            )

        self.cache.put(url, html, status=status, transport=used)
        return html

    def _fetch(self, url: str) -> tuple[int, str, Transport]:
        if self.transport == "playwright":
            return self._fetch_playwright(url)
        if self.transport == "httpx":
            return self._fetch_httpx(url)

        status, html, used = self._fetch_httpx(url)
        if looks_blocked(status, html):
            logger.warning(
                "httpx blocked for %s (status=%s); falling back to Playwright",
                url,
                status,
            )
            status, html, used = self._fetch_playwright(url)
        return status, html, used

    def _respect_jitter(self) -> None:
        low, high = self.jitter_seconds
        if high <= 0:
            return
        delay = random.uniform(low, high)
        if self._last_network_at is not None:
            elapsed = time.monotonic() - self._last_network_at
            remaining = delay - elapsed
            if remaining > 0:
                logger.info("Sleeping %.1fs before next Transfermarkt request", remaining)
                self._sleep(remaining)
        else:
            pause = random.uniform(0.0, min(1.0, high - low) if high > low else 0.0)
            if pause > 0:
                self._sleep(pause)

    def _fetch_httpx(self, url: str) -> tuple[int, str, Transport]:
        if self._httpx_get is not None:
            status, html = self._httpx_get(url)
        else:
            with httpx.Client(
                headers=DEFAULT_HEADERS,
                follow_redirects=True,
                timeout=self.timeout_seconds,
            ) as client:
                response = client.get(url)
                status = response.status_code
                html = response.text
        self._last_network_at = time.monotonic()
        return status, html, "httpx"

    def _fetch_playwright(self, url: str) -> tuple[int, str, Transport]:
        if self._playwright_get is not None:
            status, html = self._playwright_get(url)
        else:
            session = self._ensure_session()
            status, html = session.fetch(url)
        self._last_network_at = time.monotonic()
        return status, html, "playwright"

    def _ensure_session(self) -> PlaywrightSession:
        if self._session is None:
            self._session = PlaywrightSession(
                headed=self.headed,
                state_path=self.state_path,
                timeout_ms=int(self.timeout_seconds * 1000),
            )
        return self._session


def _launch_browser(playwright: object, *, headed: bool) -> object:
    """Prefer system Chrome when available; fall back to bundled Chromium."""
    launch_kwargs: dict[str, object] = {
        "headless": not headed,
        "args": [
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
            # Headed Chrome otherwise prompts "Allow notifications?" and stalls the scrape.
            "--disable-notifications",
            "--deny-permission-prompts",
        ],
    }
    chromium = playwright.chromium  # type: ignore[attr-defined]
    try:
        browser = chromium.launch(channel="chrome", **launch_kwargs)
        logger.info("Launched Playwright with system Chrome (headed=%s)", headed)
        return browser
    except Exception as exc:  # noqa: BLE001 - channel may be unavailable
        logger.info(
            "System Chrome unavailable (%s); launching bundled Chromium (headed=%s)",
            exc,
            headed,
        )
        return chromium.launch(**launch_kwargs)


def _dismiss_cookie_consent(page: object) -> bool:
    """Click Sourcepoint / CMP Accept buttons, including inside consent iframes."""
    clicked = False

    # Sourcepoint CMP lives in an iframe titled "SP Consent Message".
    frame_selectors = (
        'iframe[title="SP Consent Message"]',
        'iframe[id^="sp_message_iframe_"]',
        'iframe[src*="sp-prod.net"]',
        'iframe[src*="sourcepoint"]',
    )
    for frame_selector in frame_selectors:
        try:
            frame = page.frame_locator(frame_selector)  # type: ignore[attr-defined]
            if _click_consent_in_scope(frame):
                logger.info("Accepted cookie consent via iframe %s", frame_selector)
                clicked = True
                page.wait_for_timeout(500)  # type: ignore[attr-defined]
                break
        except Exception as exc:  # noqa: BLE001 - consent UI is best-effort
            logger.debug("Consent iframe %s not ready: %s", frame_selector, exc)

    if not clicked and _click_consent_in_scope(page):
        logger.info("Accepted cookie consent on top-level page")
        clicked = True
        try:
            page.wait_for_timeout(500)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Post-consent wait skipped: %s", exc)

    return clicked


def _click_consent_in_scope(scope: object) -> bool:
    """Try known Accept labels/titles inside a page or frame locator."""
    for name in CONSENT_BUTTON_NAMES:
        locators = (
            f'button[aria-label="{name}"]',
            f'button[title="{name}"]',
            f'button:has-text("{name}")',
        )
        for selector in locators:
            try:
                button = scope.locator(selector)  # type: ignore[attr-defined]
                if button.count() == 0:
                    continue
                button.first.click(timeout=2_000)
                return True
            except Exception as exc:  # noqa: BLE001 - try next selector
                logger.debug("Consent selector %s missed: %s", selector, exc)

        try:
            button = scope.get_by_role(  # type: ignore[attr-defined]
                "button",
                name=re.compile(re.escape(name), re.IGNORECASE),
            )
            if button.count() == 0:
                continue
            button.first.click(timeout=2_000)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("Consent role %s missed: %s", name, exc)
    return False


def _wait_for_content(
    page: object,
    *,
    status: int,
    timeout_ms: int,
) -> tuple[int, str]:
    """Wait for league tables/player links, or an explicit empty kader grid."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    _dismiss_cookie_consent(page)
    try:
        page.wait_for_selector(  # type: ignore[attr-defined]
            CONTENT_READY_SELECTOR,
            timeout=max(timeout_ms, 5_000),
        )
    except PlaywrightTimeout:
        logger.warning("Timed out waiting for Transfermarkt content selectors")
    try:
        page.wait_for_load_state("networkidle", timeout=5_000)  # type: ignore[attr-defined]
    except PlaywrightTimeout:
        pass
    html = page.content()  # type: ignore[attr-defined]
    if not looks_blocked(status, html) or html_is_empty_squad(html):
        return 200, html
    return status, html


_FLATTEN_SHADOW_JS = """() => {
  const walk = (root) => {
    root.querySelectorAll('*').forEach((el) => {
      if (!el.shadowRoot) return;
      walk(el.shadowRoot);
      if (el.querySelector(':scope > [data-shadow-flat]')) return;
      const wrap = document.createElement('div');
      wrap.setAttribute('data-shadow-flat', '1');
      wrap.innerHTML = el.shadowRoot.innerHTML;
      el.appendChild(wrap);
    });
  };
  walk(document);
}"""


def _flatten_transfer_history(page: object, *, timeout_ms: int) -> str:
    """Wait for the history component, then copy its shadow DOM into the HTML."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    ready = """() => {
      const el = document.querySelector('tm-player-transfer-history');
      const root = el && el.shadowRoot;
      if (!root) return false;
      const html = root.innerHTML || '';
      return html.includes('/verein/') && html.includes('transfer_id/');
    }"""
    try:
        page.wait_for_function(ready, timeout=max(timeout_ms, 5_000))  # type: ignore[attr-defined]
    except PlaywrightTimeout:
        logger.warning("Timed out waiting for Transfermarkt transfer-history rows; retrying")
        try:
            page.wait_for_function(ready, timeout=max(timeout_ms, 5_000))  # type: ignore[attr-defined]
        except PlaywrightTimeout:
            logger.warning("Transfermarkt transfer-history rows still missing after retry")
    page.evaluate(_FLATTEN_SHADOW_JS)  # type: ignore[attr-defined]
    return page.content()  # type: ignore[attr-defined]


def _wait_out_challenge(page: object, *, status: int, timeout_ms: int) -> tuple[int, str]:
    """Poll until TM content appears (dismissing consent along the way)."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    deadline = time.monotonic() + max(timeout_ms / 1000.0, 20.0)
    last_status = status
    last_html = page.content()  # type: ignore[attr-defined]

    while time.monotonic() < deadline:
        _dismiss_cookie_consent(page)

        try:
            page.wait_for_selector(  # type: ignore[attr-defined]
                CONTENT_READY_SELECTOR,
                timeout=5_000,
            )
            last_html = page.content()  # type: ignore[attr-defined]
            if not looks_blocked(last_status, last_html) or html_is_empty_squad(
                last_html
            ):
                return 200, last_html
        except PlaywrightTimeout:
            pass

        try:
            page.wait_for_load_state("networkidle", timeout=5_000)  # type: ignore[attr-defined]
        except PlaywrightTimeout:
            pass

        last_html = page.content()  # type: ignore[attr-defined]
        if not looks_blocked(last_status, last_html) or html_is_empty_squad(last_html):
            return 200, last_html

        page.wait_for_timeout(2_000)  # type: ignore[attr-defined]
        last_html = page.content()  # type: ignore[attr-defined]
        if not looks_blocked(last_status, last_html) or html_is_empty_squad(last_html):
            return 200, last_html

    return last_status, last_html
