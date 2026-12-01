"""Shared Transfermarkt ids and the July 2026 snapshot cutoff."""

from __future__ import annotations

from datetime import date

# dcaribou/transfermarkt-datasets is paused at this date.
SNAPSHOT_AS_OF = date(2026, 7, 6)

# Transfermarkt competition codes. Warehouse ids match the ASA pull.
TM_TO_COMPETITION: dict[str, str] = {
    "MLS1": "mls",
    "MNP3": "mlsnp",
}
TM_COMPETITION_IDS: tuple[str, ...] = tuple(TM_TO_COMPETITION)
MLS_APPEARANCE_COMPETITION = "MLS1"

# players.contract_expiration_date is the profile at the snapshot, not history.
CONTRACT_SOURCE = "snapshot_current"

REQUIRED_TABLES: frozenset[str] = frozenset(
    {"players", "clubs", "transfers", "player_valuations", "appearances"}
)
