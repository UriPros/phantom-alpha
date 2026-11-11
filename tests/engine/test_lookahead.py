"""The look-ahead tests: the heart of Layer 1 (PLAN.md section 6.3).

  1. Future perturbation: replace every price after day t with garbage; nothing
     computed for days up to t may change, bit for bit.
  2. Prefix consistency: a backtest on the first t days equals the first t rows
     of the backtest on all days.
  3. Scale invariance: multiplying an asset's prices by a constant changes no
     feature, no decision and no return.
  4. Execution lag: a decision made after the close of day t changes holdings
     on day t + 1, not on day t.
  5. A deliberately leaky feature and a deliberately leaky strategy must be
     caught by the very same detector that passes the real code.

The hand-computed example that fixes every number of the accounting is in
test_backtest.py.
"""

from collections.abc import Callable

import numpy as np
import pytest

from phantom_alpha.data.panel import PricePanel, truncate
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.baselines import buy_and_hold, xs_momentum
from phantom_alpha.engine.costs import DEFAULT_COSTS
from phantom_alpha.engine.features import (
    feature_drawdown,
    feature_ret,
    feature_sma_ratio,
    feature_vol,
)
from phantom_alpha.engine.portfolio import top_k_weights
from phantom_alpha.engine.returns import compute_returns
from tests.engine.helpers import (
    FloatArray,
    garbage_after,
    random_targets,
    result_arrays,
    rows_that_change,
    same_bits,
    scaled,
    small_panel,
)

PanelFunction = Callable[[PricePanel], FloatArray]

# Every function of prices in the engine, by name. Features take windows that
# fit the 90-day test panel. `lambda p: ...` is a small unnamed function.
FEATURES: dict[str, PanelFunction] = {
    "ret(21, 0)": lambda p: feature_ret(p.adj_close, 21, 0),
    "ret(10, 5)": lambda p: feature_ret(p.adj_close, 10, 5),
    "vol(10)": lambda p: feature_vol(compute_returns(p).close_to_close, 10),
    "sma_ratio(21)": lambda p: feature_sma_ratio(p.adj_close, 21),
    "drawdown(21)": lambda p: feature_drawdown(p.adj_close, 21),
    "overnight returns": lambda p: compute_returns(p).overnight,
    "intraday returns": lambda p: compute_returns(p).intraday,
    "close-to-close returns": lambda p: compute_returns(p).close_to_close,
}
STRATEGIES: dict[str, PanelFunction] = {
    "buy and hold": buy_and_hold,
    "momentum": lambda p: xs_momentum(p, lookback=20, skip=5, top_k=2, every=5),
}
ENGINE_FUNCTIONS = FEATURES | STRATEGIES  # `|` merges two dicts
CUT_DAYS = [0, 1, 29, 30, 31, 44, 60, 88]


# --- 5 (shown first, because it gives the other tests their meaning) ------------------


def leaky_next_day_return(panel: PricePanel) -> FloatArray:
    """WRONG ON PURPOSE: row t holds the return of day t + 1."""
    out = np.full(panel.adj_close.shape, np.nan)
    out[:-1] = panel.adj_close[1:] / panel.adj_close[:-1] - 1.0
    return out


def leaky_full_sample_normalisation(panel: PricePanel) -> FloatArray:
    """WRONG ON PURPOSE: divides by an average taken over the whole history.

    A common real-world leak: no row "looks ahead" in an obvious way, but the
    average knows about the future.
    """
    return np.array(panel.adj_close / panel.adj_close.mean(axis=0) - 1.0)


def leaky_strategy(panel: PricePanel) -> FloatArray:
    """WRONG ON PURPOSE: each day buys the asset that will rise most tomorrow."""
    tomorrow = leaky_next_day_return(panel)
    target = np.full(tomorrow.shape, np.nan)
    for t in range(panel.n_days - 1):
        target[t] = top_k_weights(tomorrow[t], 1)
    return target


@pytest.mark.parametrize(
    "leak", [leaky_next_day_return, leaky_full_sample_normalisation, leaky_strategy]
)
def test_the_detector_catches_planted_leaks(leak: PanelFunction) -> None:
    panel = small_panel(seed=1)
    for t in (10, 44, 80):
        # Five different sets of garbage. One could leave a leaky STRATEGY
        # unchanged by luck: its output is a choice among four assets, and
        # garbage picks the same asset one time in four.
        caught = [rows_that_change(leak, panel, t, seed=garbage) for garbage in range(5)]
        assert any(caught), f"leak not detected at day {t}"


def test_the_detector_points_at_the_right_row() -> None:
    # The next-day return of day t is the only value in rows 0..t that needs day t + 1.
    assert rows_that_change(leaky_next_day_return, small_panel(seed=1), 44) == [44]


# --- 1. future perturbation -----------------------------------------------------------


@pytest.mark.parametrize("name", list(ENGINE_FUNCTIONS))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_feature_or_strategy_sees_the_future(name: str, seed: int) -> None:
    panel = small_panel(seed)
    for t in CUT_DAYS:
        assert rows_that_change(ENGINE_FUNCTIONS[name], panel, t, seed=100 + t) == []


def test_the_backtest_does_not_see_the_future_over_200_random_strategies() -> None:
    # For each random strategy: garble all prices after day t AND all decisions
    # made after the close of day t-1 (those are executed at the open of t+1
    # or later). Every output row up to day t must be bit-identical.
    for trial in range(200):
        rng = np.random.default_rng(1000 + trial)
        panel = small_panel(seed=trial % 5)
        targets = random_targets(rng, panel.n_days, panel.n_assets)
        t = int(rng.integers(1, panel.n_days - 1))

        other_targets = targets.copy()
        other_targets[t:] = random_targets(rng, panel.n_days - t, panel.n_assets)
        base = run_backtest(panel, targets, DEFAULT_COSTS)
        other = run_backtest(garbage_after(panel, t, seed=trial), other_targets, DEFAULT_COSTS)

        for name, values in result_arrays(base).items():
            changed = result_arrays(other)[name]
            assert same_bits(values[: t + 1], changed[: t + 1]), f"trial {trial}: {name}, day {t}"


def test_the_last_decision_is_never_executed() -> None:
    panel = small_panel(seed=2)
    targets = random_targets(np.random.default_rng(5), panel.n_days, panel.n_assets)
    other = targets.copy()
    other[-1] = np.array([1.0, 0.0, 0.0, 0.0])
    base = run_backtest(panel, targets, DEFAULT_COSTS)
    changed = run_backtest(panel, other, DEFAULT_COSTS)
    for name, values in result_arrays(base).items():
        assert same_bits(values, result_arrays(changed)[name])


# --- 2. prefix consistency ------------------------------------------------------------


def test_a_backtest_on_a_truncated_panel_is_a_prefix_of_the_full_backtest() -> None:
    for trial in range(200):
        rng = np.random.default_rng(2000 + trial)
        panel = small_panel(seed=trial % 5)
        targets = random_targets(rng, panel.n_days, panel.n_assets)
        full = run_backtest(panel, targets, DEFAULT_COSTS)
        end = int(rng.integers(1, panel.n_days + 1))
        prefix = run_backtest(truncate(panel, end), targets[:end], DEFAULT_COSTS)
        for name, values in result_arrays(full).items():
            assert same_bits(values[:end], result_arrays(prefix)[name]), f"trial {trial}: {name}"


@pytest.mark.parametrize("name", list(ENGINE_FUNCTIONS))
def test_features_and_strategies_on_a_truncated_panel_are_a_prefix(name: str) -> None:
    panel = small_panel(seed=4)
    full = ENGINE_FUNCTIONS[name](panel)
    for end in (1, 2, 22, 45, 89, 90):
        assert same_bits(full[:end], ENGINE_FUNCTIONS[name](truncate(panel, end)))


def test_both_baselines_pass_through_the_backtest_without_seeing_the_future() -> None:
    panel = small_panel(seed=3)
    for strategy in STRATEGIES.values():

        def returns_of(p: PricePanel, strategy: PanelFunction = strategy) -> FloatArray:
            return run_backtest(p, strategy(p), DEFAULT_COSTS).returns

        for t in CUT_DAYS:
            assert rows_that_change(returns_of, panel, t, seed=7) == []


# --- 3. scale invariance ---------------------------------------------------------------

ALL_PRICES = ("open", "close", "adj_close")


@pytest.mark.parametrize("name", list(ENGINE_FUNCTIONS))
def test_doubling_an_asset_s_prices_changes_nothing_at_all(name: str) -> None:
    # Multiplying by a power of two is exact in floating point, so the results
    # must be identical to the last bit.
    panel = small_panel(seed=5)
    doubled = scaled(panel, np.array([2.0, 1.0, 0.5, 4.0]), ALL_PRICES)
    assert same_bits(ENGINE_FUNCTIONS[name](panel), ENGINE_FUNCTIONS[name](doubled))


@pytest.mark.parametrize("name", list(ENGINE_FUNCTIONS))
def test_any_rescaling_of_prices_changes_nothing_beyond_rounding(name: str) -> None:
    panel = small_panel(seed=5)
    rescaled = scaled(panel, np.array([3.7, 0.013, 1.0, 250.0]), ALL_PRICES)
    np.testing.assert_allclose(
        ENGINE_FUNCTIONS[name](rescaled), ENGINE_FUNCTIONS[name](panel), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("name", list(ENGINE_FUNCTIONS))
def test_a_later_dividend_rescaling_the_adjusted_closes_changes_nothing(name: str) -> None:
    # When a fund pays a dividend after the end of the panel, every adjusted
    # close in the panel is multiplied by the same factor, and raw prices stay
    # as they are (data/adjust.py). No feature, return or decision may move.
    panel = small_panel(seed=6)
    after_dividend = scaled(panel, np.array([0.97, 0.99, 1.0, 0.9]), ("adj_close",))
    np.testing.assert_allclose(
        ENGINE_FUNCTIONS[name](after_dividend), ENGINE_FUNCTIONS[name](panel), rtol=0, atol=1e-12
    )


def test_backtest_returns_do_not_depend_on_the_scale_of_prices() -> None:
    panel = small_panel(seed=6)
    targets = random_targets(np.random.default_rng(9), panel.n_days, panel.n_assets)
    base = run_backtest(panel, targets, DEFAULT_COSTS)
    for columns, factors in (
        (ALL_PRICES, np.array([3.7, 0.013, 1.0, 250.0])),
        (("adj_close",), np.array([0.97, 0.99, 1.0, 0.9])),
    ):
        other = run_backtest(scaled(panel, factors, columns), targets, DEFAULT_COSTS)
        for name, values in result_arrays(base).items():
            np.testing.assert_allclose(result_arrays(other)[name], values, rtol=0, atol=1e-12)


# --- 4. execution lag ------------------------------------------------------------------


def test_a_decision_changes_holdings_the_next_day_not_the_same_day() -> None:
    panel = small_panel(seed=7)
    n_days, n_assets = panel.n_days, panel.n_assets
    for t in (0, 1, 17, 50, 88):
        quiet = np.full((n_days, n_assets), np.nan)
        quiet[0] = 0.25  # hold all four assets from the start
        active = quiet.copy()
        active[t] = np.array([1.0, 0.0, 0.0, 0.0])  # after the close of day t: all into asset 0

        base = run_backtest(panel, quiet, DEFAULT_COSTS)
        moved = run_backtest(panel, active, DEFAULT_COSTS)

        # Up to and including day t nothing differs: the decision did not exist yet.
        for name, values in result_arrays(base).items():
            assert same_bits(values[: t + 1], result_arrays(moved)[name][: t + 1])
        # On day t + 1 the trade happens, at the open.
        assert moved.traded[t + 1] > 0.0
        np.testing.assert_allclose(moved.held_weights[t + 1], [1.0, 0.0, 0.0, 0.0], atol=1e-15)
        assert not same_bits(base.held_weights[t + 1], moved.held_weights[t + 1])


def test_the_new_holding_earns_the_intraday_return_of_the_next_day_only() -> None:
    # All cash until a single decision after the close of day t. The portfolio
    # must earn exactly the intraday return of day t + 1 (open to close), less
    # the cost: not the return of day t, and not the overnight move into t + 1.
    panel = small_panel(seed=8)
    parts = compute_returns(panel)
    t = 30
    targets = np.full((panel.n_days, panel.n_assets), np.nan)
    targets[t] = np.array([0.0, 1.0, 0.0, 0.0])
    result = run_backtest(panel, targets, DEFAULT_COSTS)

    assert same_bits(result.returns[: t + 1], np.zeros(t + 1))
    expected = (1.0 - DEFAULT_COSTS.rate) * (1.0 + parts.intraday[t + 1, 1]) - 1.0
    assert result.returns[t + 1] == pytest.approx(expected, abs=1e-15)
    # From day t + 2 on it earns the full close-to-close return of the asset.
    np.testing.assert_allclose(
        result.returns[t + 2 :], parts.close_to_close[t + 2 :, 1], rtol=0, atol=1e-14
    )
