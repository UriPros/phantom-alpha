"""Tests for turnover(): how much of the portfolio is traded per year.

Run only this file:   uv run pytest tests/metrics/test_2_turnover.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import turnover


def test_never_trading_is_zero() -> None:
    traded = np.zeros(4)
    assert turnover(traded, periods_per_year=4) == pytest.approx(0.0, abs=1e-12)


def test_one_year_of_trades() -> None:
    # The worked example from the docstring: four periods are one year.
    traded = np.array([1.0, 0.0, 0.0, 0.5])
    # mean = (1.0 + 0.0 + 0.0 + 0.5) / 4 = 0.375;  0.375 * 4 = 1.5
    assert turnover(traded, periods_per_year=4) == pytest.approx(1.5)


def test_same_trades_over_two_years_is_half_the_turnover() -> None:
    traded = np.array([1.0, 0.0, 0.0, 0.5])
    # With 2 periods per year the same four periods last two years.
    # mean = 0.375;  0.375 * 2 = 0.75   (1.5 traded in total / 2 years)
    assert turnover(traded, periods_per_year=2) == pytest.approx(0.75)


def test_default_is_252_periods_per_year() -> None:
    traded = np.full(252, 0.01)  # an array of 252 elements, all 0.01
    # Trading 1% of the portfolio every day for a year: 0.01 * 252 = 2.52
    assert turnover(traded) == pytest.approx(2.52)


def test_no_periods_is_nan() -> None:
    assert math.isnan(turnover(np.array([])))
