"""Exact name and birth-date recovery outside the MLS transfer filter."""

from datetime import date

from resolve.snapshot_recover import ids_to_recover


def test_ids_to_recover_keeps_one_exact_hit_and_skips_collisions():
    index = {
        ("brad guzan", date(1984, 9, 9)): ["39471"],
        ("jake davis", date(2002, 1, 3)): ["658053", "999"],
        ("already loaded", date(2000, 1, 1)): ["10"],
    }
    keys = [
        ("brad guzan", date(1984, 9, 9)),
        ("jake davis", date(2002, 1, 3)),
        ("already loaded", date(2000, 1, 1)),
        ("missing", date(1990, 1, 1)),
    ]
    assert ids_to_recover(keys, index, {"10"}) == ["39471"]
