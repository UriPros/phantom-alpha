"""Tests for sharpe(): average excess return per unit of volatility, annualised.

Run only this file:   uv run pytest tests/metrics/test_5_sharpe.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import sharpe


def test_mean_divided_by_standard_deviation() -> None:
    returns = np.array([0.00, 0.02, 0.04])
    # mean = 0.02;  sample std = 0.02 (worked out in test_4_volatility.py)
    # 0.02 / 0.02 = 1.0;  periods_per_year = 1, so nothing to annualise.
    assert sharpe(returns, periods_per_year=1) == pytest.approx(1.0)


def test_annualisation_multiplies_by_the_square_root() -> None:
    returns = np.array([0.00, 0.02, 0.04])
    # 1.0 * sqrt(4) = 2.0
    assert sharpe(returns, periods_per_year=4) == pytest.approx(2.0)


def test_risk_free_rate_is_subtracted_from_every_period() -> None:
    # The worked example from the docstring.
    returns = np.array([0.00, 0.02, 0.04])
    # excess = [-0.01, 0.01, 0.03];  mean = 0.01;  std is still 0.02
    # 0.01 / 0.02 * sqrt(4) = 1.0
    assert sharpe(returns, risk_free_per_period=0.01, periods_per_year=4) == pytest.approx(1.0)


def test_losing_on_average_gives_a_negative_sharpe() -> None:
    returns = np.array([0.00, -0.02, -0.04])
    # mean = -0.02;  std = 0.02;  -1.0 * sqrt(4) = -2.0
    assert sharpe(returns, periods_per_year=4) == pytest.approx(-2.0)


def test_zero_average_return_gives_zero() -> None:
    returns = np.array([-0.01, 0.00, 0.01])
    # mean = 0, std = 0.01 (not zero), so the ratio is 0, not NaN.
    assert sharpe(returns, periods_per_year=4) == pytest.approx(0.0, abs=1e-12)


def test_leverage_does_not_change_the_sharpe() -> None:
    returns = np.array([0.00, 0.02, 0.04])
    # Tripling every return triples both the mean and the std: the ratio stays.
    assert sharpe(3 * returns, periods_per_year=4) == pytest.approx(2.0)


def test_default_is_252_periods_per_year_and_zero_risk_free() -> None:
    returns = np.array([0.00, 0.02, 0.04])
    # 1.0 * sqrt(252)   (about 15.87)
    assert sharpe(returns) == pytest.approx(math.sqrt(252))


def test_all_cash_is_nan() -> None:
    # A portfolio that returns exactly 0 every day has no variance to divide by.
    assert math.isnan(sharpe(np.zeros(5)))


def test_constant_returns_are_nan_despite_floating_point() -> None:
    returns = np.array([0.1, 0.1, 0.1])
    # In exact arithmetic the std is 0. In floating point numpy computes about
    # 1.7e-17, because the mean of these three numbers is not exactly 0.1.
    # Dividing by that would give a Sharpe around 1e16. The rule in
    # conventions.py (std <= ZERO_TOLERANCE counts as zero) makes this NaN.
    assert math.isnan(sharpe(returns))


def test_a_single_return_is_nan() -> None:
    assert math.isnan(sharpe(np.array([0.01])))


def test_no_periods_is_nan() -> None:
    assert math.isnan(sharpe(np.array([])))
