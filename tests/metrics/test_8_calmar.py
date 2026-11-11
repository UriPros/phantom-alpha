"""Tests for calmar(): compound annual growth divided by maximum drawdown.

Run only this file:   uv run pytest tests/metrics/test_8_calmar.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import cagr, calmar, max_drawdown


def test_growth_equal_to_the_drawdown_gives_one() -> None:
    # The worked example from the docstring: two half-years.
    returns = np.array([-0.20, 0.50])
    # wealth: 1 -> 0.80 -> 1.20
    # cagr = 1.20 - 1 = 0.20 (exactly one year);  max drawdown = 1 - 0.80 = 0.20
    # 0.20 / 0.20 = 1.0
    assert calmar(returns, periods_per_year=2) == pytest.approx(1.0)


def test_a_smaller_drawdown_gives_a_higher_calmar() -> None:
    returns = np.array([-0.10, 0.50])
    # wealth: 1 -> 0.90 -> 1.35;  cagr = 0.35;  max drawdown = 0.10
    # 0.35 / 0.10 = 3.5
    assert calmar(returns, periods_per_year=2) == pytest.approx(3.5)


def test_a_losing_strategy_has_a_negative_calmar() -> None:
    returns = np.array([-0.20, 0.00])
    # wealth: 1 -> 0.80 -> 0.80;  cagr = -0.20;  max drawdown = 0.20
    # -0.20 / 0.20 = -1.0
    assert calmar(returns, periods_per_year=2) == pytest.approx(-1.0)


def test_only_the_growth_is_annualised() -> None:
    returns = np.array([-0.20, 0.50])
    # With 1 period per year the same two periods last two years.
    # cagr = 1.20 ** (1 / 2) - 1 (about 0.0954);  max drawdown is still 0.20
    assert calmar(returns, periods_per_year=1) == pytest.approx((1.20**0.5 - 1) / 0.20)


def test_matches_cagr_divided_by_max_drawdown() -> None:
    returns = np.array([0.02, -0.01, 0.03, -0.04, 0.01, 0.02, -0.02, 0.05])
    expected = cagr(returns, periods_per_year=4) / max_drawdown(returns)
    assert calmar(returns, periods_per_year=4) == pytest.approx(expected)


def test_no_drawdown_is_nan() -> None:
    # Wealth only rises: the maximum drawdown is 0 and there is nothing to divide by.
    assert math.isnan(calmar(np.array([0.01, 0.02])))


def test_no_periods_is_nan() -> None:
    assert math.isnan(calmar(np.array([])))
