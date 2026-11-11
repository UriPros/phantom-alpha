"""Properties that must hold for EVERY strategy of the language.

They are checked on random strategies drawn by the project's own sampler:

  1. Every sampled strategy is valid, and can be evaluated without an error, a
     warning or an invalid portfolio (10,000 strategies).
  2. No strategy sees the future (the engine's look-ahead detector).
  3. A strategy on the first days of a panel decides what it decides on the
     whole panel for those days.
  4. Rescaling an asset's prices changes no decision.
  5. Reordering the assets only reorders the weights: the language is blind to
     which asset is which.

Properties 2 to 5 require bit-identical results.
"""

import copy

import numpy as np
import pytest

from phantom_alpha.data.panel import truncate
from phantom_alpha.dsl import interpret
from phantom_alpha.dsl.canonical import canonical_hash, canonicalize, expression_size
from phantom_alpha.dsl.interpret import Interpreter, to_target_weights
from phantom_alpha.dsl.spec import MAX_DEPTH, MAX_NODES
from phantom_alpha.dsl.validate import validate
from phantom_alpha.engine.backtest import check_target_weights, run_backtest
from phantom_alpha.engine.costs import DEFAULT_COSTS
from tests.dsl.helpers import dsl_panel, reordered, sampled_strategies
from tests.engine.helpers import rows_that_change, same_bits, scaled

# Days at which the future is cut off. All lie after the 273-day warm-up, so
# the rows being compared contain real decisions, not just "all cash".
CUT_DAYS = (275, 300, 328)


def test_ten_thousand_sampled_strategies_are_valid_and_evaluate_cleanly() -> None:
    panel = dsl_panel()
    interpreter = Interpreter(panel)
    invested = 0
    for strategy in sampled_strategies(10_000, seed=2026):
        assert validate(strategy) == []
        depth, nodes = expression_size(strategy["signal"])
        assert depth <= MAX_DEPTH and nodes <= MAX_NODES

        weights = interpreter.target_weights(strategy)  # must not raise or warn
        check_target_weights(weights, panel.n_days, panel.n_assets)  # long-only, sum <= 1
        decided = ~np.isnan(weights[:, 0])
        every = strategy["rebalance"]["every"]
        assert bool((np.flatnonzero(decided) % every == 0).all())
        assert int(decided.sum()) == len(range(0, panel.n_days, every))
        invested += bool(weights[decided].sum() > 0.0)
    # The sampler is not allowed to produce mostly dead strategies.
    assert invested > 9_000


def test_sampled_strategies_run_through_the_backtester() -> None:
    panel = dsl_panel()
    interpreter = Interpreter(panel)
    for strategy in sampled_strategies(300, seed=5):
        result = run_backtest(panel, interpreter.target_weights(strategy), DEFAULT_COSTS)
        assert bool(np.isfinite(result.returns).all())
        assert bool((result.returns > -1.0).all())


def test_no_sampled_strategy_sees_the_future() -> None:
    panel = dsl_panel()
    for number, strategy in enumerate(sampled_strategies(300, seed=11)):

        def decide(p, strategy=strategy):  # type: ignore[no-untyped-def]
            return to_target_weights(strategy, p)

        for t in CUT_DAYS:
            changed = rows_that_change(decide, panel, t, seed=number)
            assert changed == [], f"strategy {number} changed rows {changed[:5]}: {strategy}"


def test_the_detector_would_catch_a_leaky_operator(monkeypatch: pytest.MonkeyPatch) -> None:
    # The language has no operator that looks ahead. To show that the test
    # above would notice one, "neg" is temporarily replaced by an operator that
    # returns tomorrow's value. monkeypatch undoes the change after the test.
    def tomorrow(x):  # type: ignore[no-untyped-def]
        out = np.full(x.shape, np.nan)
        out[:-1] = x[1:]
        return out

    monkeypatch.setitem(interpret.UNARY_FUNCTIONS, "neg", tomorrow)
    strategy = {
        "signal": {"op": "neg", "x": {"op": "ret", "window": 5}},
        "portfolio": {"k": 1},
        "rebalance": {"every": 1},
    }
    panel = dsl_panel()
    caught = [
        rows_that_change(lambda p: to_target_weights(strategy, p), panel, t, seed=s)
        for t in CUT_DAYS
        for s in range(3)
    ]
    assert any(caught)


def test_sampled_strategies_on_a_truncated_panel_decide_the_same() -> None:
    panel = dsl_panel()
    short = truncate(panel, 300)
    for strategy in sampled_strategies(200, seed=13):
        full = to_target_weights(strategy, panel)
        assert same_bits(full[:300], to_target_weights(strategy, short)), strategy


def test_rescaling_prices_changes_no_decision() -> None:
    panel = dsl_panel()
    factors = np.array([2.0, 0.5, 1.0, 8.0, 0.25])  # powers of two: exact in floating point
    rescaled = scaled(panel, factors, ("open", "close", "adj_close"))
    for strategy in sampled_strategies(200, seed=17):
        assert same_bits(
            to_target_weights(strategy, panel), to_target_weights(strategy, rescaled)
        ), strategy


def test_a_later_dividend_changes_no_score_beyond_rounding() -> None:
    # Adjusted closes rescaled per asset, raw prices untouched: what a dividend
    # paid after the end of the panel does to the data (data/adjust.py).
    # The factors are not powers of two, so features move in their last digits.
    # A yes/no operator (gt, sign, a tie in cs_rank) can turn such a difference
    # into a different answer for a single asset-day, which is why this test
    # compares scores and allows a rare disagreement instead of demanding
    # identical decisions.
    panel = dsl_panel()
    after_dividend = scaled(panel, np.array([0.97, 0.99, 1.0, 0.9, 0.95]), ("adj_close",))
    for strategy in sampled_strategies(200, seed=19):
        before = Interpreter(panel).scores(strategy)
        after = Interpreter(after_dividend).scores(strategy)
        same = np.isclose(after, before, rtol=1e-9, atol=1e-12, equal_nan=True)
        assert same.mean() > 0.999, strategy


def test_reordering_the_assets_only_reorders_the_weights() -> None:
    # The test of "the language cannot name an asset". If any operator, the
    # portfolio rule or a tie-break depended on an asset's position, some
    # strategy here would give different weights after the shuffle.
    panel = dsl_panel()
    rng = np.random.default_rng(23)
    for strategy in sampled_strategies(300, seed=23):
        order = rng.permutation(panel.n_assets)
        weights = to_target_weights(strategy, panel)
        shuffled = to_target_weights(strategy, reordered(panel, order))
        assert same_bits(shuffled, weights[:, order]), strategy


def test_reordering_the_assets_only_reorders_the_scores() -> None:
    # The same property one step earlier, on the scores. Decisions are
    # discrete, so a difference in the last digit of a score almost never
    # changes a weight and the test above would not see it. Scores must
    # nevertheless be identical: a sum across assets taken in panel order would
    # make a z-score depend, in its last bit, on where each asset sits.
    panel = dsl_panel()
    rng = np.random.default_rng(37)
    with_zscore = 0
    for strategy in sampled_strategies(400, seed=37):
        order = rng.permutation(panel.n_assets)
        scores = Interpreter(panel).scores(strategy)
        shuffled = Interpreter(reordered(panel, order)).scores(strategy)
        assert same_bits(shuffled, scores[:, order]), strategy
        with_zscore += "cs_zscore" in str(strategy)
    assert with_zscore >= 30  # the operator this test is mostly about is well represented


def test_evaluating_does_not_modify_the_strategy_or_depend_on_earlier_evaluations() -> None:
    panel = dsl_panel()
    interpreter = Interpreter(panel)  # one interpreter, reused: its feature cache fills up
    for strategy in sampled_strategies(100, seed=29):
        untouched = copy.deepcopy(strategy)
        cached = interpreter.target_weights(strategy)
        assert strategy == untouched
        assert same_bits(cached, to_target_weights(strategy, panel))  # a fresh interpreter


def test_canonical_form_of_sampled_strategies_is_stable() -> None:
    for strategy in sampled_strategies(1_000, seed=31):
        canonical = canonicalize(strategy)
        assert validate(canonical) == []
        assert canonicalize(canonical) == canonical
        assert canonical_hash(canonical) == canonical_hash(strategy)
