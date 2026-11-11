"""Tests for volatility(): the annualised sample standard deviation of returns.

Run only this file:   uv run pytest tests/metrics/test_4_volatility.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import volatility


def test_standard_deviation_of_three_returns() -> None:
    returns = np.array([0.00, 0.02, 0.04])
    # mean = 0.02;  deviations = -0.02, 0, +0.02;  squares = 0.0004, 0, 0.0004
    # sum of squares = 0.0008;  divide by n - 1 = 2  -> 0.0004;  sqrt -> 0.02
    # periods_per_year = 1, so nothing to annualise.
    assert volatility(returns, periods_per_year=1) == pytest.approx(0.02)


def test_annualisation_multiplies_by_the_square_root() -> None:
    # The worked example from the docstring.
    returns = np.array([0.00, 0.02, 0.04])
    # 0.02 * sqrt(4) = 0.04     (not 0.02 * 4 = 0.08)
    assert volatility(returns, periods_per_year=4) == pytest.approx(0.04)


def test_sample_standard_deviation_divides_by_n_minus_one() -> None:
    returns = np.array([0.01, 0.03])
    # mean = 0.02;  squares = 0.0001 + 0.0001 = 0.0002
    # divide by n - 1 = 1 -> 0.0002;  sqrt -> 0.01 * sqrt(2) = 0.0141421...
    # (Dividing by n = 2 would give exactly 0.01.)
    assert volatility(returns, periods_per_year=1) == pytest.approx(0.01 * math.sqrt(2))


def test_adding_a_constant_to_every_return_changes_nothing() -> None:
    returns = np.array([0.10, 0.12, 0.14])  # the first example, shifted up by 0.10
    # Volatility measures spread around the mean, so the shift cancels: still 0.02.
    assert volatility(returns, periods_per_year=1) == pytest.approx(0.02)


def test_constant_returns_have_zero_volatility() -> None:
    returns = np.full(5, 0.01)
    assert volatility(returns) == pytest.approx(0.0, abs=1e-12)


def test_default_is_252_periods_per_year() -> None:
    returns = np.array([0.00, 0.02, 0.04])
    # 0.02 * sqrt(252)   (about 0.3175)
    assert volatility(returns) == pytest.approx(0.02 * math.sqrt(252))


def test_a_single_return_is_nan() -> None:
    # One observation has no spread: n - 1 = 0.
    assert math.isnan(volatility(np.array([0.01])))


def test_no_periods_is_nan() -> None:
    assert math.isnan(volatility(np.array([])))
