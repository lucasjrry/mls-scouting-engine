"""Unit tests for Transfermarkt fee / market-value string parsing."""

from __future__ import annotations

from ingest.tm.parse_fees import classify_fee_text, parse_euro_amount


def test_parse_euro_amount_multipliers():
    assert parse_euro_amount("€2.00m") == 2_000_000
    assert parse_euro_amount("€500k") == 500_000
    assert parse_euro_amount("1,50 Mio. €") == 1_500_000
    assert parse_euro_amount("€1.2bn") == 1_200_000_000


def test_parse_euro_amount_free_and_undisclosed():
    assert parse_euro_amount("free transfer") == 0
    assert parse_euro_amount("ablösefrei") == 0
    assert parse_euro_amount("?") is None
    assert parse_euro_amount("-") is None
    assert parse_euro_amount("") is None
    assert parse_euro_amount(None) is None


def test_classify_fee_text():
    assert classify_fee_text("€2.00m") == (2_000_000, "fee")
    assert classify_fee_text("free transfer") == (0, "free")
    assert classify_fee_text("?") == (None, "undisclosed")
