"""The rules every metric follows (src/phantom_alpha/metrics/conventions.py).

These tests are "parametrized": pytest runs the same test once for each entry
of a list, here once per metric function. A failure names the function, for
example  test_nan_in_gives_nan_out[sharpe].

Run the rules for one function only:   uv run pytest tests/metrics -q -k sharpe
"""

import math
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from phantom_alpha.metrics import (
    cagr,
    calmar,
    exposure,
    max_drawdown,
    sharpe,
    sortino,
    turnover,
    volatility,
)

# Callable[[A], R] is the type of "a function taking A and returning R",
# like a function pointer in C or a java.util.function.Function<A, R>.
Metric = Callable[[NDArray[np.float64]], float]

# An ordinary series: gains and losses, a drawdown, non-zero variance. Every
# return-based metric is defined (finite) on it.
ORDINARY = np.array([0.02, -0.01, 0.03, -0.04, 0.01, 0.02, -0.02, 0.05])
# An ordinary series of traded fractions for turnover (never negative).
ORDINARY_TRADED = np.array([0.50, 0.00, 0.10, 0.00, 0.25, 0.00, 0.05, 1.00])

# The seven functions that take a 1-D array, each with an input that suits it.
# exposure takes a 2-D array and has its own tests below.
ONE_D_CASES: list[tuple[Metric, NDArray[np.float64]]] = [
    (turnover, ORDINARY_TRADED),
    (cagr, ORDINARY),
    (volatility, ORDINARY),
    (sharpe, ORDINARY),
    (max_drawdown, ORDINARY),
    (sortino, ORDINARY),
    (calmar, ORDINARY),
]
# The six that annualise.
ANNUALISED_METRICS = [turnover, cagr, volatility, sharpe, sortino, calmar]


# Labels used in test names: each function's own name.
ONE_D_NAMES = [metric.__name__ for metric, _ in ONE_D_CASES]
ANNUALISED_NAMES = [metric.__name__ for metric in ANNUALISED_METRICS]


# --- the result is a finite Python float on ordinary input --------------------


@pytest.mark.parametrize(("metric", "ordinary"), ONE_D_CASES, ids=ONE_D_NAMES)
def test_returns_a_python_float(metric: Metric, ordinary: NDArray[np.float64]) -> None:
    result = metric(ordinary)
    # numpy's float64 is a subclass of float, so both pass this check.
    assert isinstance(result, float)
    assert math.isfinite(result)


def test_exposure_returns_a_python_float() -> None:
    result = exposure(np.array([[0.5, 0.5], [1.0, 0.0]]))
    assert isinstance(result, float)
    assert math.isfinite(result)


# --- rule 2: NaN in, NaN out ---------------------------------------------------


@pytest.mark.parametrize(("metric", "ordinary"), ONE_D_CASES, ids=ONE_D_NAMES)
@pytest.mark.parametrize("position", [0, 3, 7], ids=["first", "middle", "last"])
def test_nan_in_gives_nan_out(metric: Metric, ordinary: NDArray[np.float64], position: int) -> None:
    values = ordinary.copy()  # copy, so the shared array above is not changed
    values[position] = np.nan
    assert math.isnan(metric(values))


def test_exposure_nan_in_gives_nan_out() -> None:
    held_weights = np.array([[0.5, 0.5], [np.nan, 0.0], [0.2, 0.2]])
    assert math.isnan(exposure(held_weights))


# --- rule 1: invalid arguments raise ValueError ---------------------------------


@pytest.mark.parametrize(("metric", "ordinary"), ONE_D_CASES, ids=ONE_D_NAMES)
def test_two_dimensional_input_is_rejected(metric: Metric, ordinary: NDArray[np.float64]) -> None:
    table = ordinary.reshape(4, 2)  # the same 8 numbers as a 4 x 2 table
    # `pytest.raises` passes only if the code inside raises that exception.
    with pytest.raises(ValueError):
        metric(table)


def test_exposure_rejects_one_dimensional_input() -> None:
    with pytest.raises(ValueError):
        exposure(np.array([0.5, 0.5]))


def test_exposure_rejects_three_dimensional_input() -> None:
    with pytest.raises(ValueError):
        exposure(np.zeros((2, 2, 2)))


@pytest.mark.parametrize("metric", ANNUALISED_METRICS, ids=ANNUALISED_NAMES)
@pytest.mark.parametrize("periods_per_year", [0, -252])
def test_non_positive_periods_per_year_is_rejected(
    metric: Callable[..., float], periods_per_year: int
) -> None:
    with pytest.raises(ValueError):
        metric(ORDINARY_TRADED, periods_per_year=periods_per_year)


def test_invalid_arguments_are_checked_before_anything_else() -> None:
    # An empty array would normally give NaN (rule 3), but the bad argument is
    # a programming mistake and is reported first (rule 1).
    with pytest.raises(ValueError):
        cagr(np.array([]), periods_per_year=0)


# --- the input is never modified -----------------------------------------------


@pytest.mark.parametrize(("metric", "ordinary"), ONE_D_CASES, ids=ONE_D_NAMES)
def test_input_array_is_not_modified(metric: Metric, ordinary: NDArray[np.float64]) -> None:
    # Arrays are passed by reference, as in Java. An operation such as
    # `returns += 1` inside a metric would change the caller's data.
    values = ordinary.copy()
    metric(values)
    np.testing.assert_array_equal(values, ordinary)


def test_exposure_does_not_modify_its_input() -> None:
    original = np.array([[0.5, -0.5], [0.25, 0.25]])
    held_weights = original.copy()
    exposure(held_weights)
    np.testing.assert_array_equal(held_weights, original)
