"""Metrics that describe how a strategy trades and how invested it is.

The shared conventions are in conventions.py. The tests are in tests/metrics/.
"""

import math

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.metrics._checks import (
    contains_nan,
    require_dimensions,
    require_positive_periods,
)


def turnover(traded: NDArray[np.float64], periods_per_year: int = 252) -> float:
    """Annualised turnover: how much of the portfolio is traded per year.

    Input
        `traded` is a 1-D array with one value per period: the fraction of the
        portfolio's value that was traded in that period, as reported by the
        backtester: purchases plus sales. 0.0 means no trade; 1.0 means trades
        worth the whole portfolio (investing all the cash); replacing every
        holding by another is 2.0. Values are assumed to be >= 0.

    Definition
        turnover = mean(traded) * periods_per_year
    which is the same as the total traded divided by the number of years.

    Worked example
        traded = [1.0, 0.0, 0.0, 0.5], periods_per_year = 4   (one year)
        mean = 1.5 / 4 = 0.375
        turnover = 0.375 * 4 = 1.5   (the portfolio was traded 1.5 times over)

    Undefined (returns NaN)
        n == 0.
    """
    require_dimensions(traded, 1, "traded")
    require_positive_periods(periods_per_year)
    if contains_nan(traded):
        return math.nan
    if traded.size == 0:
        return math.nan

    return float(np.mean(traded)) * periods_per_year


def exposure(held_weights: NDArray[np.float64]) -> float:
    """Average gross exposure: the fraction of the portfolio that is invested,
    averaged over time. 1.0 means always fully invested, 0.0 means always in cash.

    Input
        `held_weights` is a 2-D array of shape (T, N): one row per period, one
        column per asset. Element [t, i] is the fraction of the portfolio's
        value held in asset i at the close of period t. Cash is whatever is
        left over and has no column.

    Definition
        gross_t  = |w[t, 0]| + |w[t, 1]| + ... + |w[t, N-1]|    one number per period
        exposure = mean of gross_t over the T periods

    "Gross" means absolute values are summed, so a short position would add to
    the exposure instead of cancelling a long one. This project is long-only,
    so the weights are never negative, but the definition does not rely on it.

    Worked example
        held_weights = [[0.50, 0.50],     gross 1.0
                        [1.00, 0.00],     gross 1.0
                        [0.00, 0.00],     gross 0.0   (all cash)
                        [0.25, 0.25]]     gross 0.5
        exposure = (1.0 + 1.0 + 0.0 + 0.5) / 4 = 0.625

    Invalid (raises ValueError)
        An array that is not 2-D.

    Undefined (returns NaN)
        T == 0 (no periods).
    """
    require_dimensions(held_weights, 2, "held_weights")
    if contains_nan(held_weights):
        return math.nan
    n_periods = held_weights.shape[0]  # shape is (T, N); element 0 is T
    if n_periods == 0:
        return math.nan

    # axis=1 sums along each row (across the assets), giving one number per period.
    gross_per_period = np.sum(np.abs(held_weights), axis=1)
    return float(np.mean(gross_per_period))
