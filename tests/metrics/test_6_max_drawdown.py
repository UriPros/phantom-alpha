"""Tests for max_drawdown(): the largest peak-to-trough loss, as a positive fraction.

Run only this file:   uv run pytest tests/metrics/test_6_max_drawdown.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import max_drawdown


def test_rise_then_fall() -> None:
    returns = np.array([0.25, -0.20])
    # wealth: 1 -> 1.25 -> 1.00.   Peak 1.25, low 1.00:  1 - 1.00 / 1.25 = 0.20
    assert max_drawdown(returns) == pytest.approx(0.20)


def test_result_is_a_positive_fraction() -> None:
    returns = np.array([0.25, -0.20])
    assert max_drawdown(returns) > 0  # 0.20, not -0.20


def test_loss_on_the_first_day_counts() -> None:
    returns = np.array([-0.10, 0.05])
    # wealth: 1 -> 0.90 -> 0.945.   The starting wealth of 1 is the peak.
    # 1 - 0.90 / 1 = 0.10
    assert max_drawdown(returns) == pytest.approx(0.10)


def test_wealth_that_only_rises_has_no_drawdown() -> None:
    returns = np.array([0.01, 0.00, 0.02, 0.03])
    assert max_drawdown(returns) == pytest.approx(0.0, abs=1e-12)


def test_a_drawdown_builds_up_over_several_days() -> None:
    returns = np.array([-0.10, -0.10])
    # wealth: 1 -> 0.90 -> 0.81.   1 - 0.81 = 0.19
    # (Not 0.10, the worst single day, and not 0.20, the sum of the losses.)
    assert max_drawdown(returns) == pytest.approx(0.19)


def test_the_larger_of_two_drawdowns_is_reported() -> None:
    returns = np.array([-0.10, 0.20, -0.25, 0.10])
    # wealth: 1 -> 0.90 -> 1.08 -> 0.81 -> 0.891
    # first drawdown:  from 1.00 down to 0.90 -> 0.10
    # second drawdown: from the new peak 1.08 down to 0.81 -> 1 - 0.81/1.08 = 0.25
    assert max_drawdown(returns) == pytest.approx(0.25)


def test_the_peak_is_the_highest_wealth_so_far_not_the_latest_high() -> None:
    returns = np.array([0.50, -0.20, 0.10, -0.20])
    # wealth: 1 -> 1.50 -> 1.20 -> 1.32 -> 1.056
    # The peak is still 1.50 at the end (1.32 never exceeded it).
    # 1 - 1.056 / 1.50 = 0.296     (measured from 1.32 it would be only 0.20)
    assert max_drawdown(returns) == pytest.approx(0.296)


def test_recovery_afterwards_does_not_erase_the_drawdown() -> None:
    # The worked example from the docstring.
    returns = np.array([0.10, -0.20, 0.05, -0.10, 0.30])
    # wealth: 1.10, 0.88, 0.924, 0.8316, 1.08108.   Peak 1.10, lowest 0.8316.
    # 1 - 0.8316 / 1.10 = 0.244
    assert max_drawdown(returns) == pytest.approx(0.244)


def test_losing_everything_is_one() -> None:
    returns = np.array([0.50, -1.00])
    # wealth: 1 -> 1.5 -> 0.   1 - 0 / 1.5 = 1.0
    assert max_drawdown(returns) == pytest.approx(1.0)


def test_no_periods_is_nan() -> None:
    assert math.isnan(max_drawdown(np.array([])))
