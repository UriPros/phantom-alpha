"""Shared tools for the engine tests: small panels and the look-ahead checkers.

The checkers are written once and used twice: on the real engine code, where
they must find nothing, and on deliberately leaky code, where they must find
the leak. A detector that has never detected anything proves nothing.
"""

import dataclasses
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.synthetic import generate_panel, no_alpha_params
from phantom_alpha.engine.backtest import BacktestResult

FloatArray = NDArray[np.float64]


def small_panel(seed: int, n_days: int = 90, n_assets: int = 4) -> PricePanel:
    """A random market with several ex-dividend days, so adj_close differs from close."""
    params = dataclasses.replace(
        no_alpha_params(n_assets, n_days), dividend_every=20, dividend_yield=0.01
    )
    return generate_panel(params, seed)


def hand_panel() -> PricePanel:
    """The 2-asset, 4-day market of the hand-computed example (see test_backtest.py).

    Asset X pays no dividend. Asset Y's adjustment factor steps from 0.8 to 1.0
    on day 2: it went ex-dividend that day, having paid out 20% of its price.

    day            0      1      2      3
    X open       100    100    110    108.9
    X close      100    110     99    108.9      adjusted close = close
    Y open        50     50     50     55
    Y close       50     50     55     55
    Y adj close   40     40     55     55        factor 0.8, 0.8, 1.0, 1.0
    """
    days = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"]
    return PricePanel(
        dates=np.array(days, dtype="datetime64[D]"),
        assets=("X", "Y"),
        open=np.array([[100.0, 50.0], [100.0, 50.0], [110.0, 50.0], [108.9, 55.0]]),
        close=np.array([[100.0, 50.0], [110.0, 50.0], [99.0, 55.0], [108.9, 55.0]]),
        adj_close=np.array([[100.0, 40.0], [110.0, 40.0], [99.0, 55.0], [108.9, 55.0]]),
    )


def garbage_after(panel: PricePanel, t: int, seed: int) -> PricePanel:
    """A copy of the panel in which every price after day t is random garbage.

    Rows 0..t are untouched. Rows t+1.. (open of t+1 included) are replaced by
    unrelated positive numbers between 1 and 1,000.
    """
    rng = np.random.default_rng(seed)
    replaced: dict[str, FloatArray] = {}
    for name in ("open", "close", "adj_close"):
        values = np.array(getattr(panel, name))  # np.array makes a writable copy
        values[t + 1 :] = rng.uniform(1.0, 1000.0, size=values[t + 1 :].shape)
        replaced[name] = values
    return PricePanel(dates=panel.dates, assets=panel.assets, **replaced)


def scaled(panel: PricePanel, factors: FloatArray, columns: tuple[str, ...]) -> PricePanel:
    """A copy with the named price columns multiplied by one factor per asset."""
    fields = {name: np.array(getattr(panel, name)) for name in ("open", "close", "adj_close")}
    for name in columns:
        fields[name] = fields[name] * factors
    return PricePanel(dates=panel.dates, assets=panel.assets, **fields)


def same_bits(first: FloatArray, second: FloatArray) -> bool:
    """True if the arrays are identical, treating NaN as equal to NaN."""
    return bool(np.array_equal(first, second, equal_nan=True))


def rows_that_change(
    function: Callable[[PricePanel], FloatArray], panel: PricePanel, t: int, seed: int = 0
) -> list[int]:
    """The look-ahead detector for anything computed from prices.

    Computes function(panel), then function(panel with garbage after day t),
    and returns the rows 0..t whose values differ. For code that respects time
    the list is empty: rows up to t cannot know what comes after t.
    """
    before = function(panel)
    after = function(garbage_after(panel, t, seed))
    return [row for row in range(t + 1) if not same_bits(before[row], after[row])]


def random_targets(rng: np.random.Generator, n_days: int, n_assets: int) -> FloatArray:
    """A random but valid matrix of target weights.

    About half the rows are "no decision" (NaN). The others are long-only
    weights summing to at most 1, some of them all zero (go to cash) and some
    fully invested.
    """
    weights = rng.uniform(0.0, 1.0, size=(n_days, n_assets))
    totals = weights.sum(axis=1, keepdims=True)
    invested = rng.choice([0.0, 0.3, 0.7, 1.0], size=(n_days, 1))  # fraction not left in cash
    targets = weights / totals * invested
    targets[rng.random(n_days) < 0.5] = np.nan
    return targets


def result_arrays(result: BacktestResult) -> dict[str, FloatArray]:
    return {
        "returns": result.returns,
        "held_weights": result.held_weights,
        "traded": result.traded,
        "costs": result.costs,
    }
