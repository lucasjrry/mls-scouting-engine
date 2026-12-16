"""Coverage report for a normalized Transfermarkt extract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

import polars as pl

FEE_KINDS = ("fee", "free", "undisclosed")
COMPETITIONS = ("mls", "mlsnp")


@dataclass(frozen=True)
class TmAudit:
    players: int
    clubs: int
    transfers: int
    valuations: int
    clubs_by_competition: dict[str, int]
    fee_kind_counts: dict[str, int]
    undisclosed_share: float | None
    transfers_with_contract_months: int
    valuation_min: date | None
    valuation_max: date | None
    max_transfer_date: date | None
    players_missing_birth_date: int
    players_missing_contract_expiration: int


def _counts(frame: pl.DataFrame, column: str, keys: tuple[str, ...]) -> dict[str, int]:
    counts = dict.fromkeys(keys, 0)
    if frame.is_empty():
        return counts
    grouped = frame.group_by(column).agg(pl.len().alias("n"))
    for row in grouped.iter_rows(named=True):
        key = row[column]
        if key in counts:
            counts[str(key)] = int(row["n"])
    return counts


def _bound(frame: pl.DataFrame, column: str, how: str) -> date | None:
    if frame.is_empty():
        return None
    value = frame.select(getattr(pl.col(column), how)()).item()
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def audit_frames(frames: Mapping[str, pl.DataFrame]) -> TmAudit:
    """Summarize normalized players, clubs, transfers, and valuations."""
    players = frames["players"]
    clubs = frames["clubs"]
    transfers = frames["transfers"]
    valuations = frames["valuations"]
    fee_kind_counts = _counts(transfers, "fee_kind", FEE_KINDS)
    transfer_count = transfers.height
    undisclosed_share = (
        fee_kind_counts["undisclosed"] / transfer_count if transfer_count else None
    )
    months = 0
    if not transfers.is_empty():
        months = transfers.filter(pl.col("contract_months_remaining").is_not_null()).height
    missing_birth = 0
    missing_contract = 0
    if not players.is_empty():
        missing_birth = players.filter(pl.col("date_of_birth").is_null()).height
        missing_contract = players.filter(pl.col("contract_expiration_date").is_null()).height
    return TmAudit(
        players=players.height,
        clubs=clubs.height,
        transfers=transfer_count,
        valuations=valuations.height,
        clubs_by_competition=_counts(clubs, "competition_id", COMPETITIONS),
        fee_kind_counts=fee_kind_counts,
        undisclosed_share=undisclosed_share,
        transfers_with_contract_months=months,
        valuation_min=_bound(valuations, "as_of_date", "min"),
        valuation_max=_bound(valuations, "as_of_date", "max"),
        max_transfer_date=_bound(transfers, "transfer_date", "max"),
        players_missing_birth_date=missing_birth,
        players_missing_contract_expiration=missing_contract,
    )


def format_audit(report: TmAudit) -> str:
    """Plain-text coverage report. Warns when MLS NEXT Pro clubs are absent."""
    share = "n/a" if report.undisclosed_share is None else f"{report.undisclosed_share:.3f}"
    lines = [
        "Transfermarkt coverage",
        f"players={report.players}",
        f"clubs={report.clubs}",
        f"transfers={report.transfers}",
        f"valuations={report.valuations}",
        f"clubs_mls={report.clubs_by_competition['mls']}",
        f"clubs_mlsnp={report.clubs_by_competition['mlsnp']}",
        f"fee_fee={report.fee_kind_counts['fee']}",
        f"fee_free={report.fee_kind_counts['free']}",
        f"fee_undisclosed={report.fee_kind_counts['undisclosed']}",
        f"undisclosed_share={share}",
        f"transfers_with_contract_months={report.transfers_with_contract_months}",
        f"valuation_min={report.valuation_min}",
        f"valuation_max={report.valuation_max}",
        f"max_transfer_date={report.max_transfer_date}",
        f"players_missing_birth_date={report.players_missing_birth_date}",
        f"players_missing_contract_expiration={report.players_missing_contract_expiration}",
    ]
    if report.clubs > 0 and report.clubs_by_competition["mlsnp"] == 0:
        lines.append(
            "WARNING: mlsnp club count is 0. "
            "MNP3 is not in the July 2026 Transfermarkt snapshot; "
            "S1-03 covers MLS NEXT Pro."
        )
    return "\n".join(lines)
