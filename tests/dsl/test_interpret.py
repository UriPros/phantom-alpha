"""Hand-computed tests for the interpreter: each operator, safe arithmetic, the
portfolio options, and the behaviour hash."""

from typing import Any

import numpy as np
import pytest

from phantom_alpha.data.demo import load_demo
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.dsl.canonical import InvalidStrategyError, canonical_hash
from phantom_alpha.dsl.interpret import (
    BINARY_FUNCTIONS,
    UNARY_FUNCTIONS,
    Interpreter,
    behaviour_hash,
    to_target_weights,
)
from phantom_alpha.dsl.spec import BINARY_OPS, UNARY_OPS
from phantom_alpha.engine.baselines import xs_momentum
from phantom_alpha.engine.features import feature_ret, feature_vol
from phantom_alpha.engine.returns import compute_returns
from tests.dsl.helpers import MOMENTUM

NAN = np.nan


def row(*values: float) -> np.ndarray:
    """One day of scores for several assets, as a (1, N) array."""
    return np.array([values], dtype=np.float64)


def growth_panel(daily_growth: tuple[float, ...], n_days: int = 12) -> PricePanel:
    """Assets that each grow by a fixed percentage every day; no dividends, open = close."""
    days = np.arange(n_days, dtype=np.float64)[:, None]
    prices = 100.0 * (1.0 + np.array([daily_growth])) ** days
    dates = np.datetime64("2020-01-01", "D") + np.arange(n_days) * np.timedelta64(1, "D")
    names = tuple(f"A{i}" for i in range(len(daily_growth)))
    return PricePanel(dates=dates, assets=names, open=prices, close=prices, adj_close=prices)


def strategy(signal: dict[str, Any], every: int = 1, **portfolio: Any) -> dict[str, Any]:
    return {"signal": signal, "portfolio": {"k": 1, **portfolio}, "rebalance": {"every": every}}


RET5 = {"op": "ret", "window": 5}


# --- the instruction set -------------------------------------------------------------------


def test_every_operator_of_the_language_has_exactly_one_function() -> None:
    assert tuple(UNARY_FUNCTIONS) == UNARY_OPS
    assert tuple(BINARY_FUNCTIONS) == BINARY_OPS


def test_neg_abs_sign() -> None:
    x = row(-0.3, 0.0, 0.2, NAN)
    np.testing.assert_array_equal(UNARY_FUNCTIONS["neg"](x), row(0.3, -0.0, -0.2, NAN))
    np.testing.assert_array_equal(UNARY_FUNCTIONS["abs"](x), row(0.3, 0.0, 0.2, NAN))
    np.testing.assert_array_equal(UNARY_FUNCTIONS["sign"](x), row(-1.0, 0.0, 1.0, NAN))


def test_cs_rank_goes_from_zero_for_the_lowest_to_one_for_the_highest() -> None:
    rank = UNARY_FUNCTIONS["cs_rank"]
    np.testing.assert_array_equal(rank(row(0.3, 0.1, 0.2)), row(1.0, 0.0, 0.5))
    np.testing.assert_array_equal(
        rank(row(5.0, -1.0, 2.0, 0.0, 9.0)), row(0.75, 0.0, 0.5, 0.25, 1.0)
    )


def test_cs_rank_gives_equal_values_the_same_rank() -> None:
    rank = UNARY_FUNCTIONS["cs_rank"]
    # The two tied values occupy places 0 and 1 of 0..2: both get (0 + 1) / 2 / 2 = 0.25.
    np.testing.assert_array_equal(rank(row(0.2, 0.2, 0.5)), row(0.25, 0.25, 1.0))
    np.testing.assert_array_equal(rank(row(1.0, 1.0, 1.0)), row(0.5, 0.5, 0.5))


def test_cs_rank_ignores_assets_without_a_value() -> None:
    rank = UNARY_FUNCTIONS["cs_rank"]
    np.testing.assert_array_equal(rank(row(0.3, NAN, 0.1)), row(1.0, NAN, 0.0))
    np.testing.assert_array_equal(rank(row(NAN, 0.7, NAN)), row(NAN, 0.5, NAN))  # a single value
    np.testing.assert_array_equal(rank(row(NAN, NAN)), row(NAN, NAN))


def test_cs_zscore() -> None:
    zscore = UNARY_FUNCTIONS["cs_zscore"]
    # mean 2; deviations -1, 0, 1; standard deviation sqrt(2/3) (dividing by 3).
    np.testing.assert_allclose(
        zscore(row(1.0, 2.0, 3.0)), row(-np.sqrt(1.5), 0.0, np.sqrt(1.5)), rtol=1e-15
    )
    # Without the middle asset: mean 2, standard deviation 1.
    np.testing.assert_array_equal(zscore(row(1.0, NAN, 3.0)), row(-1.0, NAN, 1.0))


def test_cs_zscore_is_missing_when_the_assets_do_not_differ() -> None:
    zscore = UNARY_FUNCTIONS["cs_zscore"]
    assert bool(np.isnan(zscore(row(2.0, 2.0, 2.0))).all())  # nothing to divide by
    assert bool(np.isnan(zscore(row(NAN, 2.0, NAN))).all())  # a single value
    assert bool(np.isnan(zscore(row(NAN, NAN, NAN))).all())


def test_cross_sectional_operators_treat_each_day_separately() -> None:
    two_days = np.array([[0.3, 0.1, 0.2], [1.0, 3.0, 2.0]])
    np.testing.assert_array_equal(
        UNARY_FUNCTIONS["cs_rank"](two_days), [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]]
    )


def test_arithmetic_operators() -> None:
    a, b = row(1.0, -2.0, 0.5), row(4.0, 0.5, 0.5)
    np.testing.assert_array_equal(BINARY_FUNCTIONS["add"](a, b), row(5.0, -1.5, 1.0))
    np.testing.assert_array_equal(BINARY_FUNCTIONS["sub"](a, b), row(-3.0, -2.5, 0.0))
    np.testing.assert_array_equal(BINARY_FUNCTIONS["mul"](a, b), row(4.0, -1.0, 0.25))
    np.testing.assert_array_equal(BINARY_FUNCTIONS["div"](a, b), row(0.25, -4.0, 1.0))
    np.testing.assert_array_equal(BINARY_FUNCTIONS["min"](a, b), row(1.0, -2.0, 0.5))
    np.testing.assert_array_equal(BINARY_FUNCTIONS["max"](a, b), row(4.0, 0.5, 0.5))
    np.testing.assert_array_equal(BINARY_FUNCTIONS["gt"](a, b), row(0.0, 0.0, 0.0))
    np.testing.assert_array_equal(
        BINARY_FUNCTIONS["gt"](b, a), row(1.0, 1.0, 0.0)
    )  # 0.5 > 0.5 is false


def test_division_by_almost_zero_gives_a_missing_score_not_an_error() -> None:
    result = BINARY_FUNCTIONS["div"](row(1.0, 1.0, 1.0, 1.0), row(0.0, 1e-13, -1e-13, 1e-11))
    np.testing.assert_array_equal(result, row(NAN, NAN, NAN, 1e11))


@pytest.mark.parametrize("name", BINARY_OPS)
def test_a_missing_operand_gives_a_missing_result(name: str) -> None:
    function = BINARY_FUNCTIONS[name]
    assert bool(np.isnan(function(row(NAN, 1.0), row(1.0, NAN))).all())


# --- strategies on small markets ----------------------------------------------------------------


def test_a_leaf_is_the_engine_feature() -> None:
    panel, _ = load_demo()
    interpreter = Interpreter(panel)
    np.testing.assert_array_equal(
        interpreter.scores(strategy({"op": "ret", "window": 126, "skip": 21})),
        feature_ret(panel.adj_close, 126, 21),
    )
    np.testing.assert_array_equal(
        interpreter.scores(strategy({"op": "vol", "window": 63})),
        feature_vol(compute_returns(panel).close_to_close, 63),
    )


def test_the_momentum_strategy_written_in_the_language_is_the_baseline_exactly() -> None:
    panel, _ = load_demo()
    assert bool(
        np.array_equal(to_target_weights(MOMENTUM, panel), xs_momentum(panel), equal_nan=True)
    )


def test_scores_of_a_small_hand_made_market() -> None:
    # Three assets growing 1%, 2% and -1% a day. From day 5 on, the 5-day
    # return of each is constant: 1.01^5 - 1, 1.02^5 - 1, 0.99^5 - 1.
    panel = growth_panel((0.01, 0.02, -0.01))
    interpreter = Interpreter(panel)
    expected = np.array([1.01**5 - 1, 1.02**5 - 1, 0.99**5 - 1])

    scores = interpreter.scores(strategy(RET5))
    assert bool(np.isnan(scores[:5]).all())
    np.testing.assert_allclose(scores[5:], np.tile(expected, (7, 1)), rtol=1e-12)

    ranks = interpreter.scores(strategy({"op": "cs_rank", "x": RET5}))
    np.testing.assert_array_equal(ranks[5:], np.tile([0.5, 1.0, 0.0], (7, 1)))

    positive = interpreter.scores(
        strategy({"op": "gt", "a": RET5, "b": {"op": "const", "value": 0}})
    )
    np.testing.assert_array_equal(positive[5:], np.tile([1.0, 1.0, 0.0], (7, 1)))
    assert bool(np.isnan(positive[:5]).all())  # no return yet: no answer, not "false"


def test_decisions_of_a_small_hand_made_market() -> None:
    panel = growth_panel((0.01, 0.02, -0.01))
    weights = to_target_weights(strategy(RET5, every=5, k=2), panel)
    # Decision days are 0, 5 and 10. Day 0 has no score: all cash.
    np.testing.assert_array_equal(weights[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(weights[5], [0.5, 0.5, 0.0])  # the two best: assets 0 and 1
    np.testing.assert_array_equal(weights[10], [0.5, 0.5, 0.0])
    assert bool(np.isnan(weights[[1, 2, 3, 4, 6, 7, 8, 9, 11]]).all())


def test_min_score_leaves_slots_in_cash() -> None:
    panel = growth_panel((0.01, 0.02, -0.01))
    # Three slots, but only assets with a positive 5-day return may be held.
    weights = to_target_weights(strategy(RET5, k=3, min_score=0), panel)
    np.testing.assert_allclose(weights[5:], np.tile([1 / 3, 1 / 3, 0.0], (7, 1)), rtol=1e-15)
    # A threshold nothing reaches: all cash.
    weights = to_target_weights(strategy(RET5, k=3, min_score=1.5), panel)
    np.testing.assert_array_equal(weights, np.zeros((12, 3)))


def test_a_constant_signal_cannot_choose_and_holds_everything_equally() -> None:
    # sign(vol) is 1 for every asset: three assets tie for one slot.
    panel = growth_panel((0.01, 0.02, -0.01, 0.03), n_days=12)
    signal = {
        "op": "sign",
        "x": {"op": "abs", "x": {"op": "sub", "a": RET5, "b": {"op": "const", "value": 2}}},
    }
    weights = to_target_weights(strategy(signal, k=1), panel)
    np.testing.assert_array_equal(weights[5:], np.full((7, 4), 0.25))


def test_a_signal_that_is_always_missing_stays_in_cash() -> None:
    panel = growth_panel((0.01, 0.02, -0.01))
    by_zero = {"op": "div", "a": RET5, "b": {"op": "const", "value": 0}}
    assert bool(np.isnan(Interpreter(panel).scores(strategy(by_zero))).all())
    np.testing.assert_array_equal(to_target_weights(strategy(by_zero), panel), np.zeros((12, 3)))


def test_inverse_volatility_weighting_on_the_demo_data() -> None:
    panel, _ = load_demo()
    interpreter = Interpreter(panel)
    spec = strategy({"op": "ret", "window": 126}, every=21, k=3, weighting="inverse_vol")
    weights = interpreter.target_weights(spec)
    volatility = feature_vol(compute_returns(panel).close_to_close, 63)
    scores = feature_ret(panel.adj_close, 126, 0)

    day = 630  # a decision day (30 * 21) well after the warm-up
    held = np.flatnonzero(weights[day] > 0)
    assert len(held) == 3
    assert set(held) == set(np.argsort(-scores[day])[:3])  # the three best scores
    assert weights[day].sum() == pytest.approx(1.0, abs=1e-12)
    # Weights are proportional to 1 / volatility: weight * volatility is the same for all three.
    products = weights[day, held] * volatility[day, held]
    np.testing.assert_allclose(products, products[0], rtol=1e-12)
    # Before the volatility exists (63 days) nothing can be held with this weighting.
    np.testing.assert_array_equal(weights[42], np.zeros(panel.n_assets))


def test_an_invalid_strategy_is_never_interpreted() -> None:
    panel = growth_panel((0.01, 0.02))
    with pytest.raises(InvalidStrategyError):
        to_target_weights({"signal": {"op": "ret", "window": 7}}, panel)
    with pytest.raises(InvalidStrategyError):
        Interpreter(panel).scores({"signal": {"op": "system", "x": "rm -rf"}})


def test_features_are_computed_once_and_shared_read_only() -> None:
    panel, _ = load_demo()
    interpreter = Interpreter(panel)
    first = interpreter.scores(strategy({"op": "ret", "window": 21}))
    second = interpreter.scores(strategy({"op": "ret", "window": 21, "skip": 0}))
    assert first is second  # the very same array object, not a recomputation
    with pytest.raises(ValueError, match="read-only"):
        first[0, 0] = 1.0


# --- behaviour hash ----------------------------------------------------------------------


def test_formulas_that_decide_the_same_share_a_behaviour_hash_but_not_a_canonical_hash() -> None:
    panel, _ = load_demo()
    interpreter = Interpreter(panel)
    base = {"op": "ret", "window": 126}
    variants = [
        strategy({"op": "cs_rank", "x": base}, every=21, k=2),
        strategy(
            {"op": "cs_rank", "x": {"op": "mul", "a": base, "b": {"op": "const", "value": 2}}},
            every=21,
            k=2,
        ),
        strategy(base, every=21, k=2),  # ranking by x picks the same assets as ranking by rank(x)
        strategy({"op": "neg", "x": {"op": "neg", "x": base}}, every=21, k=2),
    ]
    behaviour = {behaviour_hash(interpreter.target_weights(v), 0, 900) for v in variants}
    canonical = {canonical_hash(v) for v in variants}
    assert len(behaviour) == 1
    assert len(canonical) == 4


def test_strategies_that_decide_differently_have_different_behaviour_hashes() -> None:
    panel, _ = load_demo()
    interpreter = Interpreter(panel)
    base = {"op": "ret", "window": 126}
    variants = [
        strategy(base, every=21, k=2),
        strategy(base, every=21, k=3),
        strategy(base, every=5, k=2),
        strategy({"op": "neg", "x": base}, every=21, k=2),
        strategy(base, every=21, k=2, weighting="inverse_vol"),
    ]
    hashes = {behaviour_hash(interpreter.target_weights(v), 0, 900) for v in variants}
    assert len(hashes) == len(variants)


def test_behaviour_hash_looks_only_at_the_rows_asked_for() -> None:
    weights = np.array([[0.5, 0.5], [NAN, NAN], [1.0, 0.0], [0.0, 1.0]])
    other = weights.copy()
    other[3] = [1.0, 0.0]
    assert behaviour_hash(weights, 0, 3) == behaviour_hash(other, 0, 3)
    assert behaviour_hash(weights, 0, 4) != behaviour_hash(other, 0, 4)
    assert behaviour_hash(weights, 0, 3) != behaviour_hash(weights, 1, 4)


def test_behaviour_hash_ignores_differences_below_one_billionth() -> None:
    weights = np.array([[0.5, 0.5], [NAN, NAN], [0.25, 0.0]])
    nudged = weights + np.array([[1e-12, -1e-12], [0.0, 0.0], [1e-13, 0.0]])
    assert behaviour_hash(weights, 0, 3) == behaviour_hash(nudged, 0, 3)
    assert behaviour_hash(weights, 0, 3) != behaviour_hash(weights + 1e-6, 0, 3)
    # Minus zero and zero are the same decision.
    assert behaviour_hash(np.array([[0.0, 1.0]]), 0, 1) == behaviour_hash(
        np.array([[-0.0, 1.0]]), 0, 1
    )
    # "No decision" and "go to cash" are not.
    assert behaviour_hash(np.array([[0.0, 0.0]]), 0, 1) != behaviour_hash(
        np.array([[NAN, NAN]]), 0, 1
    )
