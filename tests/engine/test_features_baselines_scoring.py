"""Hand-computed tests for the features, the baselines and the scoring."""

import math

import numpy as np
import pytest

from phantom_alpha.data.demo import DEMO_SPLIT_LENGTHS, load_demo
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.splits import IndexRange, make_splits_from_lengths
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.baselines import buy_and_hold, xs_momentum
from phantom_alpha.engine.costs import DEFAULT_COSTS
from phantom_alpha.engine.features import (
    feature_drawdown,
    feature_ret,
    feature_sma_ratio,
    feature_vol,
)
from phantom_alpha.engine.portfolio import rebalance_targets, slot_shares, top_k_weights
from phantom_alpha.engine.returns import compute_returns
from phantom_alpha.engine.scoring import score
from phantom_alpha.metrics import exposure, max_drawdown, sharpe, turnover

NAN = np.nan


def column(*values: float) -> np.ndarray:
    """A one-asset (T, 1) array from a list of numbers."""
    return np.array(values, dtype=np.float64)[:, None]


def panel_from_adjusted(adj: np.ndarray) -> PricePanel:
    """A panel whose open, close and adjusted close all equal `adj` (no dividends, no gaps)."""
    one_day = np.timedelta64(1, "D")
    dates = np.datetime64("2020-01-01", "D") + np.arange(adj.shape[0]) * one_day
    names = tuple(f"A{i}" for i in range(adj.shape[1]))
    return PricePanel(dates=dates, assets=names, open=adj, close=adj, adj_close=adj)


# --- features ------------------------------------------------------------------------------

GROWING = column(100.0, 110.0, 121.0, 133.1, 146.41)  # +10% every day


def test_ret_is_the_return_over_the_window() -> None:
    # window 2: price today over the price two days ago: 1.1 * 1.1 - 1 = 21%.
    np.testing.assert_allclose(
        feature_ret(GROWING, window=2)[:, 0], [NAN, NAN, 0.21, 0.21, 0.21], atol=1e-12
    )


def test_ret_with_skip_ends_the_window_in_the_past() -> None:
    prices = column(100.0, 110.0, 99.0, 108.9, 130.68)  # +10%, -10%, +10%, +20%
    # window 1, skip 1: yesterday's one-day return.
    np.testing.assert_allclose(
        feature_ret(prices, window=1, skip=1)[:, 0], [NAN, NAN, 0.10, -0.10, 0.10], atol=1e-12
    )
    # window 2, skip 2: needs prices 4 days back, so only the last row exists:
    # price two days ago (99) over price four days ago (100).
    np.testing.assert_allclose(
        feature_ret(prices, window=2, skip=2)[:, 0], [NAN, NAN, NAN, NAN, -0.01], atol=1e-12
    )


def test_vol_is_the_sample_standard_deviation_of_recent_returns() -> None:
    prices = column(100.0, 100.0, 102.0, 106.08, 106.08)  # returns: 0%, 2%, 4%, 0%
    returns = compute_returns(panel_from_adjusted(prices)).close_to_close
    vol = feature_vol(returns, window=3)[:, 0]
    # Day 3: returns 0, 0.02, 0.04 -> mean 0.02, squares sum 0.0008, / 2 -> std 0.02.
    # Day 4: returns 0.02, 0.04, 0 -> the same three numbers -> 0.02.
    np.testing.assert_allclose(vol, [NAN, NAN, NAN, 0.02, 0.02], atol=1e-12)


def test_sma_ratio_compares_the_price_with_its_average() -> None:
    prices = column(100.0, 110.0, 90.0)
    # window 2: day 1: 110 / 105 - 1;  day 2: 90 / 100 - 1 = -10%.
    np.testing.assert_allclose(
        feature_sma_ratio(prices, window=2)[:, 0], [NAN, 110.0 / 105.0 - 1.0, -0.10], atol=1e-12
    )
    # window 1: the average of one price is the price itself: always 0.
    np.testing.assert_allclose(feature_sma_ratio(prices, window=1)[:, 0], [0.0, 0.0, 0.0])


def test_drawdown_compares_the_price_with_its_recent_high() -> None:
    prices = column(100.0, 120.0, 90.0, 108.0)
    # window 3: day 2: 90 / 120 - 1 = -25%;  day 3: 108 / 120 - 1 = -10%.
    np.testing.assert_allclose(
        feature_drawdown(prices, window=3)[:, 0], [NAN, NAN, -0.25, -0.10], atol=1e-12
    )
    # window 2: day 3: the high of (90, 108) is 108 itself -> 0.
    np.testing.assert_allclose(
        feature_drawdown(prices, window=2)[:, 0], [NAN, 0.0, -0.25, 0.0], atol=1e-12
    )


def test_features_treat_each_asset_separately() -> None:
    both = np.hstack([GROWING, GROWING[::-1]])  # second asset: the first one backwards
    np.testing.assert_array_equal(
        feature_ret(both, window=2)[:, 0], feature_ret(GROWING, window=2)[:, 0]
    )
    np.testing.assert_allclose(
        feature_ret(both, window=2)[2:, 1],
        1.0 / 1.21 - 1.0,
        atol=1e-12,  # -10% twice
    )


def test_a_window_longer_than_the_history_gives_only_nan() -> None:
    for values in (
        feature_ret(GROWING, window=5),
        feature_ret(GROWING, window=3, skip=2),
        feature_vol(GROWING, window=5),
        feature_sma_ratio(GROWING, window=6),
        feature_drawdown(GROWING, window=6),
    ):
        assert values.shape == GROWING.shape
        assert bool(np.isnan(values).all())


def test_features_do_not_modify_their_input() -> None:
    prices = GROWING.copy()
    feature_ret(prices, 2)
    feature_sma_ratio(prices, 2)
    feature_drawdown(prices, 2)
    np.testing.assert_array_equal(prices, GROWING)


def test_invalid_feature_arguments_are_rejected() -> None:
    with pytest.raises(ValueError):
        feature_ret(GROWING, window=0)
    with pytest.raises(ValueError):
        feature_ret(GROWING, window=2, skip=-1)
    with pytest.raises(ValueError):
        feature_vol(GROWING, window=1)  # a standard deviation needs two returns
    with pytest.raises(ValueError):
        feature_sma_ratio(GROWING[:, 0], window=2)  # a 1-D array
    with pytest.raises(ValueError):
        feature_drawdown(GROWING, window=0)


def test_warm_up_is_exactly_as_documented_on_real_sized_windows() -> None:
    panel, _ = load_demo()
    returns = compute_returns(panel).close_to_close
    cases = [
        (feature_ret(panel.adj_close, 252, 21), 273),  # the project's longest: 252 + 21
        (feature_vol(returns, 63), 63),
        (feature_sma_ratio(panel.adj_close, 126), 125),
        (feature_drawdown(panel.adj_close, 21), 20),
    ]
    for values, first_valid in cases:
        assert bool(np.isnan(values[:first_valid]).all())
        assert bool(np.isfinite(values[first_valid:]).all())


# --- baselines -----------------------------------------------------------------------------


def test_buy_and_hold_decides_once() -> None:
    panel = panel_from_adjusted(np.hstack([GROWING, GROWING, GROWING, GROWING]))
    target = buy_and_hold(panel)
    np.testing.assert_array_equal(target[0], [0.25, 0.25, 0.25, 0.25])
    assert bool(np.isnan(target[1:]).all())


def test_top_k_gives_each_of_the_best_assets_one_slot() -> None:
    weights = top_k_weights(np.array([0.1, 0.5, 0.3, 0.4]), 2)
    np.testing.assert_array_equal(weights, [0.0, 0.5, 0.0, 0.5])  # two slots of 1/2


def test_fewer_eligible_assets_than_slots_leaves_the_rest_in_cash() -> None:
    # One asset has a score, two slots: half the portfolio is invested.
    np.testing.assert_array_equal(
        top_k_weights(np.array([NAN, 0.2, NAN, NAN]), 2), [0.0, 0.5, 0.0, 0.0]
    )
    # No asset has a score: everything in cash.
    np.testing.assert_array_equal(top_k_weights(np.array([NAN, NAN]), 1), [0.0, 0.0])


def test_tied_assets_share_the_slots_instead_of_being_ranked_by_position() -> None:
    # Three assets tie for two slots: each gets 2/3 of a slot, that is 1/3 of the portfolio.
    np.testing.assert_allclose(
        top_k_weights(np.array([0.7, 0.7, 0.7, 0.1]), 2), [1 / 3, 1 / 3, 1 / 3, 0.0], rtol=1e-15
    )
    # One clear winner takes a slot; the two tied for second share the other.
    np.testing.assert_array_equal(
        top_k_weights(np.array([0.9, 0.5, 0.5, 0.1]), 2), [0.5, 0.25, 0.25, 0.0]
    )
    # A constant score cannot pick anything: it ends up holding every asset equally.
    np.testing.assert_array_equal(top_k_weights(np.full(4, 1.0), 3), [0.25, 0.25, 0.25, 0.25])
    # slot_shares shows the slots themselves: one full, two halves.
    np.testing.assert_array_equal(
        slot_shares(np.array([0.9, 0.5, 0.5, 0.1]), 2), [1.0, 0.5, 0.5, 0.0]
    )


def test_min_score_keeps_only_scores_strictly_above_it() -> None:
    scores = np.array([0.3, -0.1, 0.2])
    np.testing.assert_array_equal(top_k_weights(scores, 2, min_score=0.25), [0.5, 0.0, 0.0])
    # A score equal to the threshold is not above it.
    np.testing.assert_array_equal(top_k_weights(scores, 2, min_score=0.2), [0.5, 0.0, 0.0])
    np.testing.assert_array_equal(top_k_weights(scores, 2, min_score=0.0), [0.5, 0.0, 0.5])
    np.testing.assert_array_equal(top_k_weights(scores, 2, min_score=1.0), [0.0, 0.0, 0.0])


def test_inverse_volatility_weighting_gives_calmer_assets_more() -> None:
    scores = np.array([0.3, 0.1, 0.2])
    volatility = np.array([0.01, 0.02, 0.04])
    # Chosen: assets 0 and 2. 1/vol = 100 and 25, total 125: weights 0.8 and 0.2.
    np.testing.assert_allclose(top_k_weights(scores, 2, volatility), [0.8, 0.0, 0.2], rtol=1e-15)
    # One eligible asset for two slots: half invested, whatever its volatility.
    np.testing.assert_allclose(
        top_k_weights(np.array([0.3, NAN, NAN]), 2, volatility), [0.5, 0.0, 0.0], rtol=1e-15
    )


def test_an_asset_without_a_usable_volatility_is_not_eligible() -> None:
    scores = np.array([0.3, 0.2, 0.1])
    # Asset 0 has no volatility yet and asset 1 has none at all: only asset 2 remains.
    weights = top_k_weights(scores, 2, np.array([NAN, 0.0, 0.02]))
    np.testing.assert_allclose(weights, [0.0, 0.0, 0.5], rtol=1e-15)


def test_top_k_does_not_modify_its_inputs() -> None:
    scores = np.array([0.3, -0.1, 0.2])
    volatility = np.array([0.01, 0.02, 0.04])
    top_k_weights(scores, 2, volatility, min_score=0.0)
    np.testing.assert_array_equal(scores, [0.3, -0.1, 0.2])
    np.testing.assert_array_equal(volatility, [0.01, 0.02, 0.04])


def test_reordering_the_assets_only_reorders_the_weights() -> None:
    # The property that makes the rule blind to which asset is which. Scores are
    # rounded to one decimal so that ties are frequent; the weights must match
    # to the last bit, with both weightings and with a threshold.
    rng = np.random.default_rng(7)
    for _ in range(500):
        n_assets = int(rng.integers(2, 11))
        scores = np.round(rng.normal(size=n_assets), 1)
        scores[rng.random(n_assets) < 0.15] = NAN
        volatility = rng.uniform(0.005, 0.03, size=n_assets)
        k = int(rng.integers(1, 6))
        min_score = None if rng.random() < 0.5 else float(np.round(rng.normal(), 1))
        order = rng.permutation(n_assets)
        for vol in (None, volatility):
            weights = top_k_weights(scores, k, vol, min_score)
            shuffled_vol = None if vol is None else vol[order]
            shuffled = top_k_weights(scores[order], k, shuffled_vol, min_score)
            np.testing.assert_array_equal(shuffled, weights[order])
            assert weights.sum() <= 1.0 + 1e-12
            assert bool((weights >= 0.0).all())


def test_rebalance_targets_decides_only_on_every_nth_day() -> None:
    scores = np.array([[NAN, NAN], [0.1, 0.2], [0.3, 0.1], [0.2, 0.2], [0.5, 0.1]])
    target = rebalance_targets(scores, k=1, every=2)
    # Day 0: a decision day, but no asset has a score: all cash.
    np.testing.assert_array_equal(target[0], [0.0, 0.0])
    # Days 1 and 3 are not decision days.
    assert bool(np.isnan(target[[1, 3]]).all())
    np.testing.assert_array_equal(target[2], [1.0, 0.0])
    np.testing.assert_array_equal(target[4], [1.0, 0.0])


def test_rebalance_targets_rejects_invalid_arguments() -> None:
    scores = np.zeros((4, 2))
    with pytest.raises(ValueError):
        rebalance_targets(scores, k=0, every=1)
    with pytest.raises(ValueError):
        rebalance_targets(scores, k=1, every=0)
    with pytest.raises(ValueError):
        rebalance_targets(scores[:, 0], k=1, every=1)
    with pytest.raises(ValueError):
        rebalance_targets(scores, k=1, every=1, volatility=np.zeros((4, 3)))


def test_momentum_holds_the_assets_with_the_best_past_return() -> None:
    days = np.arange(12.0)[:, None]
    # Four assets growing by 1%, 3%, 2% and 0% a day.
    adj = 100.0 * (1.0 + np.array([[0.01, 0.03, 0.02, 0.0]])) ** days
    target = xs_momentum(panel_from_adjusted(adj), lookback=3, skip=1, top_k=2, every=4)

    # The score needs lookback + skip = 4 earlier days: rows 0..3 have none.
    # Decision days are 0, 4 and 8. On day 0 there is no score yet, so the
    # decision is "all cash"; the other days are not decision days.
    np.testing.assert_array_equal(target[0], [0.0, 0.0, 0.0, 0.0])
    assert bool(np.isnan(target[[1, 2, 3, 5, 6, 7, 9, 10, 11]]).all())
    # On days 4 and 8 the two fastest growers are assets 1 and 2.
    np.testing.assert_array_equal(target[4], [0.0, 0.5, 0.5, 0.0])
    np.testing.assert_array_equal(target[8], [0.0, 0.5, 0.5, 0.0])


def test_momentum_uses_the_skip() -> None:
    # Asset 0 rose 50% only on the last day; asset 1 rose 10% four days ago.
    adj = np.array([[100.0, 100.0], [100.0, 110.0], [100.0, 110.0], [100.0, 110.0], [150.0, 110.0]])
    panel = panel_from_adjusted(adj)
    # With skip 1 the last day is ignored: asset 1 has the better past return.
    np.testing.assert_array_equal(xs_momentum(panel, 3, 1, 1, 4)[4], [0.0, 1.0])
    # Without the skip, asset 0's jump counts.
    np.testing.assert_array_equal(xs_momentum(panel, 3, 0, 1, 4)[4], [1.0, 0.0])


def test_momentum_rejects_invalid_parameters() -> None:
    panel = panel_from_adjusted(np.hstack([GROWING, GROWING]))
    with pytest.raises(ValueError):
        xs_momentum(panel, top_k=3)  # only two assets
    with pytest.raises(ValueError):
        xs_momentum(panel, top_k=0)
    with pytest.raises(ValueError):
        xs_momentum(panel, top_k=1, every=0)


def test_default_momentum_on_the_demo_data_trades_about_once_a_month() -> None:
    panel, _ = load_demo()
    target = xs_momentum(panel)
    decision_days = np.flatnonzero(~np.isnan(target[:, 0]))
    assert bool((decision_days == np.arange(0, panel.n_days, 21)).all())
    invested = decision_days[target[decision_days].sum(axis=1) > 0.0]
    # The first 13 decisions (days 0..252) are "all cash": no score exists yet.
    assert invested[0] == 273  # 252 + 21 days of history, and 273 = 13 * 21
    np.testing.assert_allclose(target[invested].sum(axis=1), 1.0)
    assert bool(((target[invested] > 0).sum(axis=1) == 3).all())


# --- scoring -------------------------------------------------------------------------------


def test_score_is_the_metrics_of_the_requested_rows_only() -> None:
    panel, _ = load_demo()
    splits = make_splits_from_lengths(panel.n_days, DEMO_SPLIT_LENGTHS)
    result = run_backtest(panel, xs_momentum(panel), DEFAULT_COSTS)
    rows = splits.validation
    scored = score(result, rows)

    piece = result.returns[rows.start : rows.end]
    assert scored.sharpe == sharpe(piece)
    assert scored.max_drawdown == max_drawdown(piece)
    assert scored.turnover == turnover(result.traded[rows.start : rows.end])
    assert scored.exposure == exposure(result.held_weights[rows.start : rows.end])
    assert set(scored.as_dict()) == {
        "cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "turnover",
        "exposure",
    }  # fmt: skip


def test_score_of_a_portfolio_in_cash_is_undefined_where_it_should_be() -> None:
    panel, _ = load_demo()
    in_cash = np.full((panel.n_days, panel.n_assets), NAN)
    scored = score(run_backtest(panel, in_cash, DEFAULT_COSTS), IndexRange(273, 900))
    assert (scored.cagr, scored.volatility, scored.max_drawdown) == (0.0, 0.0, 0.0)
    assert (scored.turnover, scored.exposure) == (0.0, 0.0)
    assert math.isnan(scored.sharpe) and math.isnan(scored.sortino) and math.isnan(scored.calmar)


def test_score_rejects_rows_beyond_the_backtest() -> None:
    panel, _ = load_demo()
    result = run_backtest(panel, buy_and_hold(panel), DEFAULT_COSTS)
    with pytest.raises(ValueError):
        score(result, IndexRange(1400, 1501))
