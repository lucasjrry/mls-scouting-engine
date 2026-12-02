"""Storage interface for Transfermarkt extracts.

DuckDBTransfermarktSource implements this for the July 2026 snapshot.
ScrapedTransfermarktSource implements the same four methods via
BeautifulSoup parsers and a warm Playwright session (httpx optional).
Callers write Parquet from the frames and do not import DuckDB, httpx,
or Playwright.
"""

from __future__ import annotations

from typing import Protocol

import polars as pl


class TransfermarktSource(Protocol):
    def load_players(self) -> pl.DataFrame:
        """One row per Transfermarkt player in the MLS universe."""

    def load_clubs(self) -> pl.DataFrame:
        """MLS and MLS NEXT Pro clubs."""

    def load_transfers(self) -> pl.DataFrame:
        """Moves into or out of those clubs, with fee and contract months."""

    def load_valuations(self) -> pl.DataFrame:
        """Market-value history for players in the MLS universe."""
