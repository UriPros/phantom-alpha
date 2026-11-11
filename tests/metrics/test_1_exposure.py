"""Tests for exposure(): the average fraction of the portfolio that is invested.

How to read a test: the lines before `assert` build the input, the comment
shows the arithmetic done by hand, and `assert` states what must be true.
`pytest.approx(x)` means "equal to x up to floating-point rounding"; never
compare floats with a bare `==`.

Run only this file:   uv run pytest tests/metrics/test_1_exposure.py -q
"""

import math

import numpy as np
import pytest

from phantom_alpha.metrics import exposure


def test_fully_invested_every_day_is_one() -> None:
    held_weights = np.array(
        [
            [0.5, 0.5],  # day 0: half in each asset   -> 0.5 + 0.5 = 1.0 invested
            [1.0, 0.0],  # day 1: everything in asset 0 -> 1.0 + 0.0 = 1.0 invested
        ]
    )
    # Average over the two days: (1.0 + 1.0) / 2 = 1.0
    # (The average of all four numbers would be 0.5: sum across assets first.)
    assert exposure(held_weights) == pytest.approx(1.0)


def test_all_cash_is_zero() -> None:
    held_weights = np.zeros((3, 2))  # 3 days, 2 assets, nothing held
    assert exposure(held_weights) == pytest.approx(0.0, abs=1e-12)


def test_average_over_days() -> None:
    # The worked example from the docstring.
    held_weights = np.array(
        [
            [0.50, 0.50],  # invested 1.0
            [1.00, 0.00],  # invested 1.0
            [0.00, 0.00],  # invested 0.0 (all cash)
            [0.25, 0.25],  # invested 0.5
        ]
    )
    # (1.0 + 1.0 + 0.0 + 0.5) / 4 = 0.625
    assert exposure(held_weights) == pytest.approx(0.625)


def test_single_asset() -> None:
    held_weights = np.array([[0.4], [0.8]])  # shape (2, 1): two days, one asset
    # (0.4 + 0.8) / 2 = 0.6
    assert exposure(held_weights) == pytest.approx(0.6)


def test_gross_exposure_uses_absolute_values() -> None:
    # One day, long 0.5 in asset 0 and short 0.5 in asset 1.
    held_weights = np.array([[0.5, -0.5]])
    # Gross: |0.5| + |-0.5| = 1.0.   (The plain sum would be 0.0.)
    assert exposure(held_weights) == pytest.approx(1.0)


def test_no_days_is_nan() -> None:
    held_weights = np.zeros((0, 3))  # zero days, three assets
    # NaN is not equal to anything, not even to itself, so `== nan` never
    # works. math.isnan is the way to test for it.
    assert math.isnan(exposure(held_weights))
