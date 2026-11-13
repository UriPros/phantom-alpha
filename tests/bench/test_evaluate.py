"""The period evaluator, checked against the engine called directly."""

import numpy as np
import pytest

from phantom_alpha.agents.eligibility import ineligible_reasons
from phantom_alpha.agents.evaluator import ResearchEvaluator, SeenStrategies
from phantom_alpha.bench.evaluate import BASELINES, BUY_AND_HOLD, MOMENTUM, PeriodEvaluator
from phantom_alpha.data.panel import truncate
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.canonical import canonicalize
from phantom_alpha.dsl.interpret import to_target_weights
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.baselines import buy_and_hold, xs_momentum
from phantom_alpha.engine.costs import DEFAULT_COSTS, CostModel
from phantom_alpha.engine.scoring import score
from tests.agents.helpers import PROVISIONAL_RULE
from tests.dsl.helpers import MOMENTUM as MOMENTUM_STRATEGY
from tests.dsl.helpers import dsl_panel, sampled_strategies
from tests.engine.helpers import garbage_after

# A 420-day market: 273 days of warm-up, research to row 330, a "validation"
# period of 50 days and a "holdout" of 40.
PANEL = dsl_panel(seed=7, n_days=420)
RESEARCH = IndexRange(273, 330)
VALIDATION = IndexRange(330, 380)
HOLDOUT = IndexRange(380, 420)


def evaluator(rows: IndexRange, costs: CostModel = DEFAULT_COSTS) -> PeriodEvaluator:
    return PeriodEvaluator(truncate(PANEL, rows.end), rows, costs, PROVISIONAL_RULE)


def same(a: object, b: object) -> bool:
    """Equality that treats NaN as equal to NaN (two undefined metrics agree)."""
    return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)


def test_the_panel_must_end_where_the_period_ends() -> None:
    # Like the research evaluator: the validation stage cannot be handed
    # holdout rows by mistake.
    with pytest.raises(ValueError, match="must end where the period ends"):
        PeriodEvaluator(PANEL, VALIDATION, DEFAULT_COSTS, PROVISIONAL_RULE)
    with pytest.raises(ValueError, match="must end where the period ends"):
        PeriodEvaluator(truncate(PANEL, 370), VALIDATION, DEFAULT_COSTS, PROVISIONAL_RULE)


def test_a_strategy_gets_the_numbers_of_the_engine_called_directly() -> None:
    for rows in (VALIDATION, HOLDOUT):
        panel = truncate(PANEL, rows.end)
        period = evaluator(rows)
        for strategy in sampled_strategies(40, seed=3):
            result = run_backtest(panel, to_target_weights(strategy, panel), DEFAULT_COSTS)
            expected = score(result, rows)
            got = period.strategy(canonicalize(strategy))
            assert same(
                list(got.period.score.as_dict().values()), list(expected.as_dict().values())
            )
            assert got.period.ineligible == ineligible_reasons(expected, PROVISIONAL_RULE)
            assert got.period.eligible == (not got.period.ineligible)
            assert np.array_equal(got.returns, result.returns[rows.start : rows.end])
            assert got.returns.shape == (rows.n_days,)


def test_on_the_research_period_it_agrees_with_the_research_evaluator() -> None:
    # Two pieces of code score strategies; on the period both can see they
    # must give the same numbers.
    research = ResearchEvaluator(truncate(PANEL, RESEARCH.end), RESEARCH)
    period = evaluator(RESEARCH)
    for strategy in sampled_strategies(40, seed=5):
        expected = research.evaluate(strategy, SeenStrategies())
        got = period.strategy(canonicalize(strategy))
        assert expected.metrics is not None
        assert same(
            list(got.period.score.as_dict().values()), list(expected.metrics.as_dict().values())
        )
        assert got.period.ineligible == expected.ineligible


def test_the_baselines_are_the_engines_baselines() -> None:
    assert BASELINES == (BUY_AND_HOLD, MOMENTUM)
    panel = truncate(PANEL, VALIDATION.end)
    period = evaluator(VALIDATION)
    for name, weights in ((BUY_AND_HOLD, buy_and_hold(panel)), (MOMENTUM, xs_momentum(panel))):
        expected = run_backtest(panel, weights, DEFAULT_COSTS)
        got = period.baseline(name)
        assert np.array_equal(got.returns, expected.returns[VALIDATION.start : VALIDATION.end])
        assert same(
            list(got.period.score.as_dict().values()),
            list(score(expected, VALIDATION).as_dict().values()),
        )
    with pytest.raises(ValueError, match="unknown baseline"):
        period.baseline("equal_weight")


def test_the_momentum_baseline_is_the_momentum_strategy_of_the_language() -> None:
    period = evaluator(HOLDOUT)
    assert np.array_equal(
        period.baseline(MOMENTUM).returns,
        period.strategy(canonicalize(MOMENTUM_STRATEGY)).returns,
    )


def test_cash_earns_nothing_and_is_not_eligible() -> None:
    got = evaluator(HOLDOUT).cash()
    assert np.array_equal(got.returns, np.zeros(HOLDOUT.n_days))
    assert got.period.score.exposure == 0.0 and got.period.score.cagr == 0.0
    assert not got.period.eligible  # no Sharpe ratio, no exposure


def test_the_costs_are_the_ones_it_was_built_with() -> None:
    strategy = canonicalize(sampled_strategies(1, seed=11)[0])
    free = evaluator(VALIDATION, CostModel(commission_bps=0.0, slippage_bps=0.0))
    dear = evaluator(VALIDATION, CostModel(commission_bps=0.0, slippage_bps=50.0))
    assert free.strategy(strategy).returns.sum() > dear.strategy(strategy).returns.sum()


def test_a_period_is_scored_without_looking_past_its_end() -> None:
    # The validation numbers of a strategy do not change when every holdout
    # price is replaced by garbage: the validation evaluator's panel ends with
    # validation, and the backtest of the longer panel agrees on those rows.
    spoiled = garbage_after(PANEL, VALIDATION.end - 1, seed=1)
    for strategy in sampled_strategies(20, seed=13):
        canonical = canonicalize(strategy)
        clean = evaluator(VALIDATION).strategy(canonical)
        other = PeriodEvaluator(
            truncate(spoiled, VALIDATION.end), VALIDATION, DEFAULT_COSTS, PROVISIONAL_RULE
        ).strategy(canonical)
        assert np.array_equal(clean.returns, other.returns)
        full = run_backtest(PANEL, to_target_weights(strategy, PANEL), DEFAULT_COSTS)
        assert np.array_equal(clean.returns, full.returns[VALIDATION.start : VALIDATION.end])


def test_the_same_strategy_twice_gives_the_same_bits() -> None:
    period = evaluator(HOLDOUT)
    strategy = canonicalize(sampled_strategies(1, seed=17)[0])
    assert np.array_equal(period.strategy(strategy).returns, period.strategy(strategy).returns)
