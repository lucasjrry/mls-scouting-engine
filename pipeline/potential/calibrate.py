"""Shift and order the three independent quantile fits.

The shift is the alpha-quantile of ``label - raw prediction`` on the latest
training season. Season T is not in that sample. A holdout under 30 rows, or a
single training season, keeps a zero shift. Each row is then sorted so
P10 <= P50 <= P90.
"""

from __future__ import annotations

import numpy as np

from potential.dataset import QUANTILES

MIN_CALIBRATION_ROWS = 30


def residual_shifts(
    labels: np.ndarray,
    predicted: dict[float, np.ndarray],
) -> dict[float, float]:
    """One additive shift per quantile. Short holdouts stay at zero."""
    labels = np.asarray(labels, dtype=np.float64)
    if labels.size < MIN_CALIBRATION_ROWS:
        return {alpha: 0.0 for alpha in QUANTILES}
    shifts: dict[float, float] = {}
    for alpha in QUANTILES:
        residual = labels - np.asarray(predicted[alpha], dtype=np.float64)
        shifts[alpha] = float(np.quantile(residual, alpha))
    return shifts


def apply_calibration(
    predicted: dict[float, np.ndarray],
    shifts: dict[float, float],
) -> dict[float, np.ndarray]:
    """Add the shifts, then sort each row into P10, P50, P90 order."""
    shifted = [
        np.asarray(predicted[alpha], dtype=np.float64) + shifts[alpha] for alpha in QUANTILES
    ]
    ordered = np.sort(np.column_stack(shifted), axis=1)
    return {alpha: ordered[:, index] for index, alpha in enumerate(QUANTILES)}


def quantile_coverage(labels: np.ndarray, predicted: np.ndarray) -> float:
    """Share of labels at or below the prediction."""
    labels = np.asarray(labels, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if labels.size == 0:
        return 0.0
    return float(np.mean(labels <= predicted))
