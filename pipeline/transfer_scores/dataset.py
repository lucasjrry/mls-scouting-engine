"""Score population and leak-free letter cuts for transfer grades."""

from __future__ import annotations

import polars as pl

from fees.dataset import ROW_KEYS, SEASON_COLUMN

PAID_DIRECTIONS: tuple[str, ...] = ("in", "out", "intra")
LETTER_QUANTILES: tuple[tuple[str, float], ...] = (
    ("A+", 0.90),
    ("A", 0.75),
    ("B", 0.50),
    ("C", 0.25),
    ("D", 0.10),
)
SCORE_COLUMNS: tuple[str, ...] = (
    *ROW_KEYS,
    "player_id",
    "competition_id",
    SEASON_COLUMN,
    "direction",
    "fee_kind",
    "fee_eur",
    "pred_fee_eur",
    "ex_ante_surplus_eur",
    "fee_avoided_eur",
    "composite_surplus",
    "ex_post_grade",
    "shap_explanation",
)


def paid_score_rows(labeled: pl.DataFrame) -> pl.DataFrame:
    """Accepted paid MLS-touching rows that can receive a predicted fee."""
    if labeled.is_empty():
        return labeled
    return labeled.filter(pl.col("direction").is_in(list(PAID_DIRECTIONS)))


def score_seasons(paid: pl.DataFrame, free: pl.DataFrame) -> list[int]:
    """Years that have earlier paid training rows and at least one row to score."""
    population = _population_seasons(paid, free)
    if not population or paid.is_empty():
        return []
    kept: list[int] = []
    for season in population:
        train = paid.filter(pl.col(SEASON_COLUMN) < season)
        year_rows = _year_rows(paid, free, season)
        if not train.is_empty() and not year_rows.is_empty():
            kept.append(season)
    return kept


def letter_cuts(train_composites: pl.Series) -> dict[str, float]:
    """Percentile cuts from closed composites in years before T."""
    values = train_composites.drop_nulls()
    if values.is_empty():
        raise ValueError("letter cuts need training composites")
    return {letter: float(values.quantile(quantile)) for letter, quantile in LETTER_QUANTILES}


def letter_grade(composite: float | None, cuts: dict[str, float]) -> str | None:
    """Map a composite onto A+ through F. A tie takes the higher letter."""
    if composite is None:
        return None
    for letter, _quantile in LETTER_QUANTILES:
        if composite >= cuts[letter]:
            return letter
    return "F"


def _population_seasons(paid: pl.DataFrame, free: pl.DataFrame) -> list[int]:
    seasons: set[int] = set()
    for frame in (paid, free):
        if frame.is_empty() or SEASON_COLUMN not in frame.columns:
            continue
        seasons.update(int(value) for value in frame.get_column(SEASON_COLUMN).drop_nulls().to_list())
    return sorted(seasons)


def _year_rows(paid: pl.DataFrame, free: pl.DataFrame, season: int) -> pl.DataFrame:
    frames = [
        frame.filter(pl.col(SEASON_COLUMN) == season)
        for frame in (paid, free)
        if not frame.is_empty()
    ]
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")
