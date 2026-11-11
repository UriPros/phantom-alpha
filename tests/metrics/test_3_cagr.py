"""Tests for cagr(): the compound annual growth rate.

Run only this file:   uv run pytest tests/metrics/test_3_cagr.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import cagr


def test_exactly_one_year() -> None:
    # The worked example from the docstring: two half-years.
    returns = np.array([0.10, 0.10])
    # growth = 1.10 * 1.10 = 1.21;  years = 2 / 2 = 1;  cagr = 1.21 - 1 = 0.21
    assert cagr(returns, periods_per_year=2) == pytest.approx(0.21)


def test_two_years_takes_the_square_root_of_the_growth() -> None:
    returns = np.array([0.44, 0.00])
    # growth = 1.44 * 1.00 = 1.44;  years = 2 / 1 = 2
    # cagr = 1.44 ** (1 / 2) - 1 = 1.2 - 1 = 0.2     (not 0.44 / 2 = 0.22)
    assert cagr(returns, periods_per_year=1) == pytest.approx(0.2)


def test_returns_compound_they_do_not_add() -> None:
    returns = np.array([1.00, -0.50])  # +100%, then -50%
    # growth = 2.0 * 0.5 = 1.0: back where it started, so cagr = 0.
    # (The average return is +25%, which is the classic wrong answer.)
    assert cagr(returns, periods_per_year=1) == pytest.approx(0.0, abs=1e-12)


def test_half_a_year_is_scaled_up_to_a_full_year() -> None:
    returns = np.array([0.10])
    # growth = 1.10;  years = 1 / 2 = 0.5
    # cagr = 1.10 ** (1 / 0.5) - 1 = 1.10 ** 2 - 1 = 0.21
    assert cagr(returns, periods_per_year=2) == pytest.approx(0.21)


def test_a_loss_gives_a_negative_cagr() -> None:
    returns = np.array([-0.19, 0.00])
    # growth = 0.81;  years = 2;  cagr = 0.81 ** 0.5 - 1 = 0.9 - 1 = -0.1
    assert cagr(returns, periods_per_year=1) == pytest.approx(-0.1)


def test_flat_returns_give_zero() -> None:
    assert cagr(np.zeros(10)) == pytest.approx(0.0, abs=1e-12)


def test_losing_everything_is_minus_one() -> None:
    returns = np.array([0.10, -1.00])
    # growth = 1.10 * 0.0 = 0;  cagr = 0 ** 0.5 - 1 = -1
    assert cagr(returns, periods_per_year=1) == pytest.approx(-1.0)


def test_negative_growth_is_nan() -> None:
    returns = np.array([-1.50, 0.10])  # a return below -1 breaks the input assumption
    # growth = -0.5 * 1.10 = -0.55. A negative number has no real square root,
    # so the result is NaN rather than a complex number or an exception.
    assert math.isnan(cagr(returns, periods_per_year=1))


def test_default_is_252_periods_per_year() -> None:
    returns = np.full(504, 0.001)  # 504 days = 2 years of +0.1% per day
    # growth = 1.001 ** 504;  years = 504 / 252 = 2
    # cagr = (1.001 ** 504) ** (1 / 2) - 1 = 1.001 ** 252 - 1   (about 0.2864)
    assert cagr(returns) == pytest.approx(1.001**252 - 1)


def test_no_periods_is_nan() -> None:
    assert math.isnan(cagr(np.array([])))
