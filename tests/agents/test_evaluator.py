"""The research evaluator: what it holds, what it computes, what it refuses."""

import dataclasses
import math
from typing import Any

import pytest

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.agents.evaluator import Evaluation, ResearchEvaluator, SeenStrategies
from phantom_alpha.agents.types import (
    DUPLICATE_BEHAVIOUR,
    DUPLICATE_CANONICAL,
    EVAL_ERROR,
    INVALID_STRATEGY,
    OK,
)
from phantom_alpha.data.panel import truncate
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.canonical import canonical_hash, canonicalize
from phantom_alpha.dsl.interpret import behaviour_hash, to_target_weights
from phantom_alpha.dsl.validate import validate
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.baselines import xs_momentum
from phantom_alpha.engine.costs import DEFAULT_COSTS, NO_COSTS
from phantom_alpha.engine.scoring import score
from tests.agents.helpers import (
    MOMENTUM,
    MOMENTUM_RANKED,
    MOMENTUM_RESPELLED,
    PROVISIONAL_RULE,
    SHORT_TREND,
    SMALL_RESEARCH,
    demo_research,
    small_evaluator,
)
from tests.dsl.helpers import dsl_panel
from tests.engine.helpers import garbage_after

# A drawdown is never positive, so with min_score 0 no asset ever qualifies:
# a valid strategy that stays in cash for ever.
NEVER_INVESTS: dict[str, Any] = {
    "signal": {"op": "drawdown", "window": 21},
    "portfolio": {"k": 2, "min_score": 0},
    "rebalance": {"every": 5},
}


def demo_evaluator(**options: Any) -> ResearchEvaluator:
    research_panel, _full, splits = demo_research()
    return ResearchEvaluator(research_panel, splits.research, **options)


# --- what the evaluator holds ------------------------------------------------------------


def test_the_evaluator_refuses_a_panel_that_goes_beyond_the_research_period() -> None:
    # The whole demo dataset has 1,500 days; research ends at row 900. Handing
    # over the complete panel would put validation and holdout prices within
    # reach of the research loop, so it is refused outright.
    _research_panel, full_panel, splits = demo_research()
    assert full_panel.n_days == 1500 and splits.research.end == 900
    with pytest.raises(ValueError, match="must end where the research period ends"):
        ResearchEvaluator(full_panel, splits.research)


def test_one_row_too_many_is_already_refused() -> None:
    _research_panel, full_panel, splits = demo_research()
    with pytest.raises(ValueError, match="must end where the research period ends"):
        ResearchEvaluator(truncate(full_panel, splits.research.end + 1), splits.research)


def test_a_panel_that_stops_before_the_end_of_research_is_refused_too() -> None:
    _research_panel, full_panel, splits = demo_research()
    with pytest.raises(ValueError, match="must end where the research period ends"):
        ResearchEvaluator(truncate(full_panel, splits.research.end - 1), splits.research)


def test_the_evaluator_holds_exactly_the_rows_up_to_the_end_of_research() -> None:
    assert demo_evaluator().n_days == 900
    assert small_evaluator().n_days == SMALL_RESEARCH.end == 330


def test_prices_after_the_research_period_cannot_change_an_evaluation() -> None:
    # Two markets that agree up to the last research day and have nothing in
    # common afterwards. Cut at the boundary, they must give the same numbers.
    full = dsl_panel(n_days=400)
    other = garbage_after(full, SMALL_RESEARCH.end - 1, seed=7)
    assert not (full.close[SMALL_RESEARCH.end :] == other.close[SMALL_RESEARCH.end :]).any()
    for strategy in (MOMENTUM, SHORT_TREND):
        first = ResearchEvaluator(truncate(full, SMALL_RESEARCH.end), SMALL_RESEARCH)
        second = ResearchEvaluator(truncate(other, SMALL_RESEARCH.end), SMALL_RESEARCH)
        assert first.evaluate(strategy, SeenStrategies()) == second.evaluate(
            strategy, SeenStrategies()
        )


# --- what it computes --------------------------------------------------------------------


def test_momentum_gets_the_research_numbers_of_the_baseline_command() -> None:
    # `phantom-alpha baseline --dataset demo` backtests the hand-coded momentum
    # baseline on the complete panel and scores the research rows. The
    # evaluator, working on the panel cut at the end of research, must report
    # exactly the same eight numbers for the same strategy written in the DSL.
    _research_panel, full_panel, splits = demo_research()
    expected = score(
        run_backtest(full_panel, xs_momentum(full_panel), DEFAULT_COSTS), splits.research
    )

    evaluation = demo_evaluator().evaluate(MOMENTUM, SeenStrategies())

    assert evaluation.status == OK
    assert evaluation.metrics == expected
    # The numbers recorded in PROGRESS.md for this row: Sharpe 0.74, CAGR 10.9%.
    assert evaluation.metrics is not None
    assert evaluation.metrics.sharpe == pytest.approx(0.74, abs=0.005)
    assert evaluation.metrics.cagr == pytest.approx(0.109, abs=0.0005)


def test_a_valid_strategy_gets_both_hashes() -> None:
    research_panel, _full, splits = demo_research()
    evaluation = demo_evaluator().evaluate(MOMENTUM, SeenStrategies())

    assert evaluation.errors == ()
    assert evaluation.canonical == canonicalize(MOMENTUM)
    assert evaluation.canonical_hash == canonical_hash(MOMENTUM)
    weights = to_target_weights(MOMENTUM, research_panel)
    assert evaluation.behaviour_hash == behaviour_hash(weights, 0, splits.research.end)
    assert evaluation.duplicate_of is None


def test_the_default_costs_are_five_basis_points_and_they_are_charged() -> None:
    # SHORT_TREND trades every week, so costs must lower its return.
    with_costs = demo_evaluator().evaluate(SHORT_TREND, SeenStrategies()).metrics
    explicit = demo_evaluator(costs=DEFAULT_COSTS).evaluate(SHORT_TREND, SeenStrategies()).metrics
    free = demo_evaluator(costs=NO_COSTS).evaluate(SHORT_TREND, SeenStrategies()).metrics
    assert with_costs is not None and explicit is not None and free is not None
    assert with_costs == explicit
    assert DEFAULT_COSTS.rate == 0.0005
    assert free.cagr > with_costs.cagr
    assert free.turnover == with_costs.turnover  # the same trades; only their price differs


def test_evaluating_twice_gives_the_same_result() -> None:
    evaluator = demo_evaluator()
    assert evaluator.evaluate(SHORT_TREND, SeenStrategies()) == evaluator.evaluate(
        SHORT_TREND, SeenStrategies()
    )


def test_the_candidate_is_not_modified() -> None:
    candidate = {"signal": {"op": "ret", "window": 21.0}, "portfolio": {"k": 1},
                 "rebalance": {"every": 5}}  # fmt: skip
    before = repr(candidate)
    small_evaluator().evaluate(candidate, SeenStrategies())
    assert repr(candidate) == before


# --- eligibility -------------------------------------------------------------------------


def test_the_reasons_for_ineligibility_come_from_the_rule_given() -> None:
    # Momentum on the demo data falls 22.3% from a peak during research
    # (PROGRESS.md): fine under the provisional limit of 30%, not under 20%.
    assert demo_evaluator().evaluate(MOMENTUM, SeenStrategies()).ineligible == ()

    strict = dataclasses.replace(PROVISIONAL_RULE, version="strict", max_drawdown=0.20)
    evaluation = demo_evaluator(rule=strict).evaluate(MOMENTUM, SeenStrategies())
    assert evaluation.status == OK  # ineligible is not the same as invalid
    assert len(evaluation.ineligible) == 1
    assert evaluation.ineligible[0].startswith("max drawdown 22.")
    assert evaluation.ineligible[0].endswith("is above the limit of 20%")


def test_a_strategy_that_never_invests_is_evaluated_and_ineligible() -> None:
    evaluation = demo_evaluator().evaluate(NEVER_INVESTS, SeenStrategies())
    assert evaluation.status == OK
    assert evaluation.metrics is not None
    assert evaluation.metrics.exposure == 0.0
    assert evaluation.metrics.turnover == 0.0
    assert math.isnan(evaluation.metrics.sharpe)
    assert "sharpe is undefined" in evaluation.ineligible
    assert "exposure 0.00% is below the minimum of 20%" in evaluation.ineligible


# --- what it refuses ---------------------------------------------------------------------


def test_an_invalid_candidate_gets_the_validators_messages_and_nothing_else() -> None:
    candidate = {"signal": {"op": "ret", "window": 200}, "portfolio": {"k": 12},
                 "rebalance": {"every": 30}}  # fmt: skip
    evaluation = small_evaluator().evaluate(candidate, SeenStrategies())
    assert evaluation == Evaluation(
        status=INVALID_STRATEGY,
        errors=tuple(validate(candidate)),
        canonical=None,
        canonical_hash=None,
        behaviour_hash=None,
        duplicate_of=None,
        metrics=None,
        ineligible=(),
    )
    assert len(evaluation.errors) == 3


@pytest.mark.parametrize(
    "candidate",
    [None, 3, 2.5, True, "import os", [], [1, 2], {}, {"signal": 1}, {"strategy": MOMENTUM}],
)
def test_anything_that_is_not_a_strategy_is_invalid_and_never_raises(candidate: object) -> None:
    evaluation = small_evaluator().evaluate(candidate, SeenStrategies())
    assert evaluation.status == INVALID_STRATEGY
    assert evaluation.errors != ()
    assert evaluation.metrics is None


def test_a_failing_evaluation_is_reported_not_raised() -> None:
    # Planted failure: the evaluator's interpreter is replaced by one that
    # breaks. A valid strategy should never do this; if it ever does, the run
    # must go on and the log must say what happened.
    class BrokenInterpreter:
        def target_weights(self, strategy: dict[str, Any]) -> None:
            raise RuntimeError("planted failure")

    evaluator = small_evaluator()
    evaluator._interpreter = BrokenInterpreter()  # type: ignore[assignment]
    evaluation = evaluator.evaluate(MOMENTUM, SeenStrategies())

    assert evaluation.status == EVAL_ERROR
    assert evaluation.errors == ("RuntimeError: planted failure",)
    assert evaluation.canonical_hash == canonical_hash(MOMENTUM)  # it was a valid strategy
    assert evaluation.behaviour_hash is None
    assert evaluation.metrics is None


# --- duplicates --------------------------------------------------------------------------


def registered(
    evaluator: ResearchEvaluator, strategy: dict[str, Any], attempt: int
) -> SeenStrategies:
    """A register holding `strategy` as evaluated in attempt number `attempt`."""
    seen = SeenStrategies()
    first = evaluator.evaluate(strategy, seen)
    assert first.status == OK
    assert first.canonical_hash is not None and first.behaviour_hash is not None
    seen.add(attempt, first.canonical_hash, first.behaviour_hash)
    return seen


def test_the_same_strategy_spelled_differently_is_a_canonical_duplicate() -> None:
    evaluator = small_evaluator()
    seen = registered(evaluator, MOMENTUM, attempt=4)

    evaluation = evaluator.evaluate(MOMENTUM_RESPELLED, seen)

    assert evaluation.status == DUPLICATE_CANONICAL
    assert evaluation.duplicate_of == 4
    assert evaluation.canonical == canonicalize(MOMENTUM)
    assert evaluation.canonical_hash == canonical_hash(MOMENTUM)
    assert evaluation.behaviour_hash is None  # recognised before anything was computed
    assert evaluation.metrics is None and evaluation.ineligible == ()


def test_another_formula_with_the_same_positions_is_a_behaviour_duplicate() -> None:
    evaluator = small_evaluator()
    seen = registered(evaluator, MOMENTUM, attempt=2)
    assert canonical_hash(MOMENTUM_RANKED) != canonical_hash(MOMENTUM)  # different on paper

    evaluation = evaluator.evaluate(MOMENTUM_RANKED, seen)

    assert evaluation.status == DUPLICATE_BEHAVIOUR
    assert evaluation.duplicate_of == 2
    assert evaluation.canonical_hash == canonical_hash(MOMENTUM_RANKED)
    assert evaluation.behaviour_hash == seen_behaviour_hash(seen, 2)
    assert evaluation.metrics is None and evaluation.ineligible == ()


def seen_behaviour_hash(seen: SeenStrategies, attempt: int) -> str:
    (found,) = [key for key, value in seen.behaviour.items() if value == attempt]
    return found


def test_a_strategy_is_a_duplicate_only_of_what_was_registered() -> None:
    evaluator = small_evaluator()
    assert evaluator.evaluate(MOMENTUM, SeenStrategies()).status == OK
    # Evaluating does not register: the same strategy again, with an empty
    # register, is evaluated again.
    assert evaluator.evaluate(MOMENTUM, SeenStrategies()).status == OK
    assert evaluator.evaluate(SHORT_TREND, registered(evaluator, MOMENTUM, 1)).status == OK


def test_the_register_keeps_the_first_attempt_that_had_a_strategy() -> None:
    seen = SeenStrategies()
    seen.add(3, "canonical-a", "behaviour-a")
    seen.add(8, "canonical-b", "behaviour-a")  # same positions, proposed again later
    seen.add(9, "canonical-a", "behaviour-c")
    assert seen.canonical == {"canonical-a": 3, "canonical-b": 8}
    assert seen.behaviour == {"behaviour-a": 3, "behaviour-c": 9}


def test_two_strategies_that_never_invest_are_one_strategy() -> None:
    evaluator = small_evaluator()
    seen = registered(evaluator, NEVER_INVESTS, attempt=1)
    also_never: dict[str, Any] = {
        "signal": {"op": "neg", "x": {"op": "vol", "window": 10}},  # minus a volatility: never > 0
        "portfolio": {"k": 2, "min_score": 0},
        "rebalance": {"every": 5},
    }
    evaluation = evaluator.evaluate(also_never, seen)
    assert evaluation.status == DUPLICATE_BEHAVIOUR
    assert evaluation.duplicate_of == 1


def test_only_the_rows_of_the_research_period_are_scored() -> None:
    # The same panel with a later start of the scored rows: the decisions are
    # the same, the metrics are those of the rows asked for. The warm-up rows
    # before research.start are in the panel (features need them) and are
    # never scored.
    panel = truncate(dsl_panel(), SMALL_RESEARCH.end)
    whole = ResearchEvaluator(panel, SMALL_RESEARCH).evaluate(SHORT_TREND, SeenStrategies())
    later = ResearchEvaluator(panel, IndexRange(300, 330)).evaluate(SHORT_TREND, SeenStrategies())
    assert whole.metrics is not None and later.metrics is not None
    assert whole.metrics != later.metrics
    assert whole.behaviour_hash == later.behaviour_hash

    weights = to_target_weights(SHORT_TREND, panel)
    result = run_backtest(panel, weights, DEFAULT_COSTS)
    assert whole.metrics == score(result, SMALL_RESEARCH)
    assert later.metrics == score(result, IndexRange(300, 330))


def test_an_unlimited_rule_makes_every_defined_score_eligible() -> None:
    unlimited = EligibilityRule(version="x", max_drawdown=1.0, max_turnover=1e9, min_exposure=0.0)
    evaluator = ResearchEvaluator(
        truncate(dsl_panel(), SMALL_RESEARCH.end), SMALL_RESEARCH, rule=unlimited
    )
    evaluation = evaluator.evaluate(SHORT_TREND, SeenStrategies())
    assert evaluation.status == OK and evaluation.ineligible == ()
