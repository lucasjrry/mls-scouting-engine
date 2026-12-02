"""Parse Transfermarkt fee and market-value display strings into euro ints."""

from __future__ import annotations

import re
from typing import Literal

FeeKindHint = Literal["fee", "free", "undisclosed"]

_AMOUNT_RE = re.compile(
    r"(?P<num>\d+(?:[.,]\d+)?)\s*(?P<suffix>[kmb]|bn)?",
    re.IGNORECASE,
)

_FREE_TOKENS = (
    "free",
    "ablösefrei",
    "abloesefrei",
    "without fee",
    "gratis",
)

_UNDISCLOSED_TOKENS = (
    "?",
    "-",
    "–",
    "—",
    "undisclosed",
    "unknown",
    "n/a",
    "k. a.",
    "k.a.",
)


def parse_euro_amount(raw: str | None) -> int | None:
    """Parse a TM amount like ``€1.50m``, ``€500k``, ``1,00 Mio. €`` into euros.

    Returns None when the cell is empty, a dash, a question mark, or otherwise
    undisclosed. Free transfers are represented as 0 so ``normalize_fee`` can
    map them to fee_kind=free.
    """
    if raw is None:
        return None
    text = _clean(raw)
    if not text:
        return None
    lowered = text.lower()
    if any(token in lowered for token in _FREE_TOKENS):
        return 0
    if lowered in _UNDISCLOSED_TOKENS or any(
        lowered == token for token in _UNDISCLOSED_TOKENS
    ):
        return None
    if lowered in {"-", "–", "—", "?", "undisclosed"}:
        return None

    # Strip currency and wording; keep digits, separators, and k/m/bn suffix.
    compact = (
        lowered.replace("€", "")
        .replace("eur", "")
        .replace("euro", "")
        .replace("euros", "")
        .replace("mio.", "m")
        .replace("mio", "m")
        .replace("mill.", "m")
        .replace("million", "m")
        .replace("th.", "k")
        .replace("thousand", "k")
        .replace(" ", "")
    )
    match = _AMOUNT_RE.search(compact)
    if match is None:
        return None

    num_text = match.group("num").replace(",", ".")
    try:
        value = float(num_text)
    except ValueError:
        return None

    suffix = (match.group("suffix") or "").lower()
    multiplier = 1
    if suffix in {"k"}:
        multiplier = 1_000
    elif suffix in {"m"}:
        multiplier = 1_000_000
    elif suffix in {"b", "bn"}:
        multiplier = 1_000_000_000

    return round(value * multiplier)


def classify_fee_text(raw: str | None) -> tuple[int | None, FeeKindHint]:
    """Return (transfer_fee, hint) using snapshot semantics."""
    amount = parse_euro_amount(raw)
    if amount is None:
        return None, "undisclosed"
    if amount == 0:
        return 0, "free"
    return amount, "fee"


def _clean(raw: str) -> str:
    return " ".join(raw.replace("\xa0", " ").split()).strip()
