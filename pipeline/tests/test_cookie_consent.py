"""Offline Playwright tests for Transfermarkt Sourcepoint cookie consent."""

from __future__ import annotations

import pytest

from ingest.tm.client import _dismiss_cookie_consent


@pytest.fixture(scope="module")
def playwright_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            browser.close()
        return True
    except Exception:  # noqa: BLE001 - browser may be missing in CI sandboxes
        return False


def test_dismiss_sourcepoint_accept_and_continue(playwright_available: bool):
    if not playwright_available:
        pytest.skip("Playwright Chromium is not available in this environment")

    from playwright.sync_api import sync_playwright

    html = """
    <!DOCTYPE html>
    <html><body>
      <h1>MLS</h1>
      <table class="items"><tr><td>
        <a href="/john/profil/spieler/1">John</a>
      </td></tr></table>
      <iframe title="SP Consent Message"
        srcdoc="<button title='Accept &amp; continue' aria-label='Accept &amp; continue'>Accept &amp; continue</button>
                <script>
                  document.querySelector('button').addEventListener('click', () => {
                    document.body.dataset.accepted = '1';
                  });
                </script>">
      </iframe>
    </body></html>
    """

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_content(html)
        assert _dismiss_cookie_consent(page) is True
        frame = page.frame_locator('iframe[title="SP Consent Message"]')
        assert frame.locator("body").get_attribute("data-accepted") == "1"
        browser.close()


def test_dismiss_top_level_accept_all(playwright_available: bool):
    if not playwright_available:
        pytest.skip("Playwright Chromium is not available in this environment")

    from playwright.sync_api import sync_playwright

    html = """
    <!DOCTYPE html>
    <html><body>
      <button title="ACCEPT ALL">ACCEPT ALL</button>
      <script>
        document.querySelector('button').addEventListener('click', () => {
          document.title = 'accepted';
        });
      </script>
    </body></html>
    """

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_content(html)
        assert _dismiss_cookie_consent(page) is True
        assert page.title() == "accepted"
        browser.close()
