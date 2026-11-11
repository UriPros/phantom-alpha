"""Tests for the backtester's accounting, starting with a fully hand-computed example."""

import numpy as np
import pytest

from phantom_alpha.data.demo import load_demo
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.baselines import buy_and_hold
from phantom_alpha.engine.costs import DEFAULT_COSTS, NO_COSTS, CostModel
from phantom_alpha.engine.returns import compute_returns
from tests.engine.helpers import (
    garbage_after,
    hand_panel,
    random_targets,
    result_arrays,
    same_bits,
    small_panel,
)

NAN = np.nan


def test_hand_computed_example_fixes_every_number() -> None:
    """Two assets, four days, one dividend, two trades, 10 bp costs.

    Prices (tests/engine/helpers.py, hand_panel):

        day            0      1      2      3
        X open       100    100    110    108.9
        X close      100    110     99    108.9
        Y open        50     50     50     55
        Y close       50     50     55     55
        Y adj close   40     40     55     55      Y goes ex-dividend on day 2

    Returns of each asset:

        X overnight    -      0      0    +10%     (108.9 / 99)
        X intraday     0    +10%   -10%     0
        Y overnight    -      0    +25%     0      (adjusted open 50 * 1.0 over adjusted close 40)
        Y intraday     0      0    +10%     0

    Decisions: after the close of day 0, half in each; after the close of day
    1, nothing; after the close of day 2, everything into X.

    Day 1. Open: all cash, value 1. Buy 0.5 + 0.5: traded 1.0, cost 0.001,
      value 0.999, so 0.4995 in each. Intraday X +10%: X = 0.54945, Y = 0.4995.
      Close value 1.04895: return +4.895%. Weights 0.54945/1.04895 = 11/21 and 10/21.
    Day 2. No trade. Overnight Y +25%; intraday X -10%, Y +10%.
      X = 11/21 * 0.9 = 9.9/21;  Y = 10/21 * 1.25 * 1.1 = 13.75/21.
      Close value 23.65/21: return 2.65/21 = +12.619%. Weights 9.9/23.65 = 18/43 and 25/43.
    Day 3. Overnight X +10%: X = 18/43 * 1.1 = 19.8/43, Y = 25/43, value 44.8/43.
      Weights at the open: 19.8/44.8 and 25/44.8. Target (1, 0):
      traded = (1 - 19.8/44.8) + 25/44.8 = 50/44.8 = 1.11607...
      cost = 0.001 * 50/44.8 = 0.05/44.8. Value = (44.8/43) * (1 - 0.05/44.8) = 44.75/43.
      Intraday X 0%: return 1.75/43 = +4.0698%. Weights (1, 0).
    """
    targets = np.array([[0.5, 0.5], [NAN, NAN], [1.0, 0.0], [NAN, NAN]])
    result = run_backtest(hand_panel(), targets, CostModel(commission_bps=6.0, slippage_bps=4.0))

    np.testing.assert_allclose(
        result.returns, [0.0, 0.04895, 2.65 / 21, 1.75 / 43], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.held_weights,
        [[0.0, 0.0], [11 / 21, 10 / 21], [18 / 43, 25 / 43], [1.0, 0.0]],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(result.traded, [0.0, 1.0, 0.0, 50 / 44.8], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.costs, [0.0, 0.001, 0.0, 0.05 / 44.8], rtol=0, atol=1e-12)


def test_return_parts_of_the_hand_example() -> None:
    parts = compute_returns(hand_panel())
    np.testing.assert_allclose(
        parts.overnight, [[NAN, NAN], [0.0, 0.0], [0.0, 0.25], [0.10, 0.0]], atol=1e-12
    )
    np.testing.assert_allclose(
        parts.intraday, [[0.0, 0.0], [0.10, 0.0], [-0.10, 0.10], [0.0, 0.0]], atol=1e-12
    )
    # (1 + overnight) * (1 + intraday) - 1: for Y on day 2, 1.25 * 1.10 - 1 = 37.5%.
    np.testing.assert_allclose(
        parts.close_to_close, [[NAN, NAN], [0.10, 0.0], [-0.10, 0.375], [0.10, 0.0]], atol=1e-12
    )


def test_overnight_and_intraday_compound_to_the_close_to_close_return() -> None:
    parts = compute_returns(small_panel(seed=1))
    compounded = (1.0 + parts.overnight[1:]) * (1.0 + parts.intraday[1:]) - 1.0
    np.testing.assert_allclose(compounded, parts.close_to_close[1:], rtol=0, atol=1e-14)
    assert bool(np.isnan(parts.overnight[0]).all()) and bool(
        np.isnan(parts.close_to_close[0]).all()
    )


# --- properties of the accounting --------------------------------------------------------


def test_day_zero_is_all_cash_with_zero_return() -> None:
    panel = small_panel(seed=1)
    result = run_backtest(panel, buy_and_hold(panel), DEFAULT_COSTS)
    assert result.returns[0] == 0.0
    assert same_bits(result.held_weights[0], np.zeros(panel.n_assets))
    assert (result.traded[0], result.costs[0]) == (0.0, 0.0)


def test_staying_in_cash_earns_exactly_nothing() -> None:
    panel = small_panel(seed=1)
    never = np.full((panel.n_days, panel.n_assets), NAN)
    to_cash = np.zeros((panel.n_days, panel.n_assets))  # "hold nothing", decided every day
    for targets in (never, to_cash):
        result = run_backtest(panel, targets, DEFAULT_COSTS)
        assert same_bits(result.returns, np.zeros(panel.n_days))
        assert same_bits(result.traded, np.zeros(panel.n_days))


def test_buy_and_hold_without_costs_matches_an_independent_formula() -> None:
    # Bought in equal parts at the open of day 1 and never touched, the
    # portfolio is worth the average of each asset's growth since that open,
    # measured on adjusted prices. This checks the whole chain (overnight,
    # intraday, dividends, drifting weights) against one line of arithmetic.
    panel, _ = load_demo()
    result = run_backtest(panel, buy_and_hold(panel), NO_COSTS)
    wealth = np.cumprod(1.0 + result.returns)
    adjusted_open = panel.open * (panel.adj_close / panel.close)
    expected = (panel.adj_close[1:] / adjusted_open[1]).mean(axis=1)
    np.testing.assert_allclose(wealth[1:], expected, rtol=1e-12)


def test_costs_reduce_each_trading_day_by_exactly_rate_times_traded() -> None:
    for trial in range(20):
        rng = np.random.default_rng(300 + trial)
        panel = small_panel(seed=trial % 5)
        targets = random_targets(rng, panel.n_days, panel.n_assets)
        free = run_backtest(panel, targets, NO_COSTS)
        costly = run_backtest(panel, targets, CostModel(commission_bps=2.0, slippage_bps=8.0))
        # After paying, the portfolio holds the same weights either way, so the
        # amounts traded are identical and each day differs by the factor (1 - cost).
        np.testing.assert_allclose(costly.traded, free.traded, rtol=0, atol=1e-13)
        np.testing.assert_allclose(costly.costs, 0.001 * free.traded, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            1.0 + costly.returns, (1.0 + free.returns) * (1.0 - costly.costs), rtol=0, atol=1e-13
        )
        assert same_bits(free.costs, np.zeros(panel.n_days))


def test_weights_at_the_close_are_long_only_and_sum_to_at_most_one() -> None:
    for trial in range(20):
        rng = np.random.default_rng(400 + trial)
        panel = small_panel(seed=trial % 5)
        result = run_backtest(
            panel, random_targets(rng, panel.n_days, panel.n_assets), DEFAULT_COSTS
        )
        assert bool((result.held_weights >= 0.0).all())
        assert bool((result.held_weights.sum(axis=1) <= 1.0 + 1e-12).all())
        assert bool((result.traded >= 0.0).all()) and bool((result.traded <= 2.0 + 1e-12).all())


def test_cash_earns_nothing() -> None:
    # 40% in asset 0 and 60% in cash, decided once: the portfolio moves 40% as
    # much as the asset on the first day and stays partly in cash afterwards.
    panel = small_panel(seed=2)
    parts = compute_returns(panel)
    targets = np.full((panel.n_days, panel.n_assets), NAN)
    targets[0] = np.array([0.4, 0.0, 0.0, 0.0])
    result = run_backtest(panel, targets, NO_COSTS)
    assert result.returns[1] == pytest.approx(0.4 * parts.intraday[1, 0], abs=1e-15)
    wealth = np.cumprod(1.0 + result.returns)
    asset_growth = panel.adj_close[1:, 0] / (
        panel.open[1, 0] * panel.adj_close[1, 0] / panel.close[1, 0]
    )
    np.testing.assert_allclose(wealth[1:], 0.6 + 0.4 * asset_growth, rtol=1e-12)


def test_repeating_the_weights_already_held_trades_nothing() -> None:
    panel = small_panel(seed=2)
    targets = np.full((panel.n_days, panel.n_assets), NAN)
    targets[0] = np.array([0.0, 1.0, 0.0, 0.0])
    targets[10] = np.array([0.0, 1.0, 0.0, 0.0])  # already fully in asset 1
    result = run_backtest(panel, targets, DEFAULT_COSTS)
    assert result.traded[11] == pytest.approx(0.0, abs=1e-15)


def test_a_full_switch_trades_twice_the_portfolio() -> None:
    panel = small_panel(seed=2)
    targets = np.full((panel.n_days, panel.n_assets), NAN)
    targets[0] = np.array([1.0, 0.0, 0.0, 0.0])
    targets[10] = np.array([0.0, 1.0, 0.0, 0.0])  # sell all of asset 0, buy asset 1
    result = run_backtest(panel, targets, DEFAULT_COSTS)
    assert result.traded[1] == pytest.approx(1.0)  # cash into one asset: one purchase
    assert result.traded[11] == pytest.approx(2.0)  # one sale plus one purchase
    assert result.costs[11] == pytest.approx(2.0 * 0.0005)


def test_two_runs_are_bit_identical_and_outputs_are_read_only() -> None:
    panel = small_panel(seed=3)
    targets = random_targets(np.random.default_rng(1), panel.n_days, panel.n_assets)
    first = run_backtest(panel, targets, DEFAULT_COSTS)
    second = run_backtest(panel, targets, DEFAULT_COSTS)
    for name, values in result_arrays(first).items():
        assert same_bits(values, result_arrays(second)[name])
    with pytest.raises(ValueError, match="read-only"):
        first.returns[0] = 1.0


def test_the_input_targets_are_not_modified() -> None:
    panel = small_panel(seed=3)
    targets = random_targets(np.random.default_rng(1), panel.n_days, panel.n_assets)
    before = targets.copy()
    run_backtest(panel, targets, DEFAULT_COSTS)
    assert same_bits(targets, before)


def test_a_backtester_that_trades_on_the_same_day_would_be_caught() -> None:
    # The mistake the whole design guards against: using the decision of day t
    # at the open of day t. Simulated here by shifting the decisions one row
    # up before handing them to the real backtester. The future-perturbation
    # check must fail on it: results up to day t then depend on a decision
    # that is only made after the close of day t.
    def same_day_backtest(panel, targets):  # type: ignore[no-untyped-def]
        shifted = np.full(targets.shape, NAN)
        shifted[:-1] = targets[1:]
        return run_backtest(panel, shifted, DEFAULT_COSTS)

    caught = 0
    for trial in range(20):
        rng = np.random.default_rng(500 + trial)
        panel = small_panel(seed=trial % 5)
        targets = random_targets(rng, panel.n_days, panel.n_assets)
        t = int(rng.integers(5, panel.n_days - 5))
        other = targets.copy()
        other[t:] = random_targets(rng, panel.n_days - t, panel.n_assets)  # decisions from day t on
        base = same_day_backtest(panel, targets)
        changed = same_day_backtest(garbage_after(panel, t, seed=trial), other)
        if not same_bits(base.returns[: t + 1], changed.returns[: t + 1]):
            caught += 1
    assert caught >= 15  # a few trials can coincide when both random decisions are "no trade"


# --- invalid inputs ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ([0.5, NAN, 0.0, 0.0], "partly NaN"),
        ([0.5, -0.1, 0.0, 0.0], "negative"),
        ([0.5, 0.5, 0.2, 0.0], "at most 1"),
        ([np.inf, 0.0, 0.0, 0.0], "infinity"),
    ],
)
def test_invalid_decisions_are_rejected(row: list[float], message: str) -> None:
    panel = small_panel(seed=1)
    targets = np.full((panel.n_days, panel.n_assets), NAN)
    targets[3] = np.array(row)
    with pytest.raises(ValueError, match=message):
        run_backtest(panel, targets, DEFAULT_COSTS)


def test_targets_of_the_wrong_shape_are_rejected() -> None:
    panel = small_panel(seed=1)
    with pytest.raises(ValueError, match="shape"):
        run_backtest(panel, np.zeros((panel.n_days - 1, panel.n_assets)), DEFAULT_COSTS)
    with pytest.raises(ValueError, match="shape"):
        run_backtest(panel, np.zeros((panel.n_days, panel.n_assets + 1)), DEFAULT_COSTS)


def test_weights_within_rounding_of_the_limits_are_accepted() -> None:
    panel = small_panel(seed=1)
    targets = np.full((panel.n_days, panel.n_assets), NAN)
    targets[0] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 + 1e-12, -1e-12])
    run_backtest(panel, targets, DEFAULT_COSTS)


def test_cost_model_checks_its_values() -> None:
    assert CostModel(commission_bps=1.0, slippage_bps=4.0).rate == pytest.approx(0.0005)
    assert DEFAULT_COSTS.rate == pytest.approx(0.0005)
    assert NO_COSTS.rate == 0.0
    with pytest.raises(ValueError):
        CostModel(commission_bps=-1.0, slippage_bps=0.0)
    with pytest.raises(ValueError):
        CostModel(commission_bps=5000.0, slippage_bps=5000.0)
