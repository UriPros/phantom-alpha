"""Tests for sortino(): average excess return per unit of downside risk, annualised.

Run only this file:   uv run pytest tests/metrics/test_7_sortino.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import sortino


def test_only_returns_below_the_target_count_as_risk() -> None:
    returns = np.array([0.03, -0.02, 0.01, 0.02])
    # mean = 0.04 / 4 = 0.01
    # shortfalls below 0: [0, -0.02, 0, 0];  squares sum to 0.0004
    # downside = sqrt(0.0004 / 4) = sqrt(0.0001) = 0.01     (divide by n = 4)
    # 0.01 / 0.01 = 1.0;  periods_per_year = 1, so nothing to annualise.
    #
    # Wrong denominators give other answers:
    #   dividing by the 1 losing period: downside 0.02   -> 0.5
    #   dividing by n - 1 = 3:           downside 0.0115 -> 0.866
    assert sortino(returns, periods_per_year=1) == pytest.approx(1.0)


def test_annualisation_multiplies_by_the_square_root() -> None:
    # The worked example from the docstring.
    returns = np.array([0.03, -0.02, 0.01, 0.02])
    # 1.0 * sqrt(4) = 2.0
    assert sortino(returns, periods_per_year=4) == pytest.approx(2.0)


def test_target_is_subtracted_from_every_period() -> None:
    returns = np.array([0.05, -0.01, 0.01, 0.03])
    # excess over the target 0.01: [0.04, -0.02, 0.00, 0.02];  mean = 0.01
    # shortfalls: [0, -0.02, 0, 0];  downside = sqrt(0.0004 / 4) = 0.01
    # 0.01 / 0.01 * sqrt(4) = 2.0
    # (With a target of 0 the answer would be 0.02 / 0.005 * 2 = 8.0.)
    assert sortino(returns, target_per_period=0.01, periods_per_year=4) == pytest.approx(2.0)


def test_a_return_exactly_at_the_target_is_not_a_shortfall() -> None:
    returns = np.array([0.02, 0.00, -0.02, 0.04])
    # mean = 0.01.   The 0.00 adds nothing to the downside but still counts in n.
    # downside = sqrt(0.0004 / 4) = 0.01;   0.01 / 0.01 = 1.0
    assert sortino(returns, periods_per_year=1) == pytest.approx(1.0)


def test_losing_on_average_gives_a_negative_sortino() -> None:
    returns = np.array([-0.02, -0.02, -0.02, -0.02])
    # mean = -0.02;  downside = sqrt(4 * 0.0004 / 4) = 0.02;  -0.02 / 0.02 = -1.0
    # (Constant returns are fine here: the downside is measured from the
    # target, not from the mean, so it is not zero.)
    assert sortino(returns, periods_per_year=1) == pytest.approx(-1.0)


def test_default_is_252_periods_per_year_and_zero_target() -> None:
    returns = np.array([0.03, -0.02, 0.01, 0.02])
    # 1.0 * sqrt(252)
    assert sortino(returns) == pytest.approx(math.sqrt(252))


def test_no_return_below_the_target_is_nan() -> None:
    # No downside at all: nothing to divide by.
    assert math.isnan(sortino(np.array([0.01, 0.02, 0.03])))


def test_all_cash_is_nan() -> None:
    assert math.isnan(sortino(np.zeros(5)))


def test_a_single_return_is_nan() -> None:
    assert math.isnan(sortino(np.array([-0.01])))


def test_no_periods_is_nan() -> None:
    assert math.isnan(sortino(np.array([])))
