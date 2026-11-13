"""The selection rule, on small runs whose answers are worked out by hand."""

import dataclasses
import math

import pytest

from phantom_alpha.agents.eligibility import ELIGIBILITY_V1, EligibilityRule
from phantom_alpha.agents.log import AttemptRecord, Timing
from phantom_alpha.agents.types import DUPLICATE_BEHAVIOUR, INVALID_STRATEGY, OK
from phantom_alpha.bench.selection import (
    SELECTION_V1,
    PeriodScore,
    SelectionRule,
    select,
    shortlist,
)
from phantom_alpha.engine.scoring import Score
from tests.agents.helpers import PROVISIONAL_RULE
from tests.bench.helpers import PROVISIONAL_SELECTION

BASE = Score(
    cagr=0.08,
    volatility=0.12,
    sharpe=0.70,
    sortino=1.0,
    max_drawdown=0.15,
    calmar=0.5,
    turnover=4.0,
    exposure=1.0,
)


def record(
    attempt: int, sharpe: float, status: str = OK, ineligible: tuple[str, ...] = ()
) -> AttemptRecord:
    """A logged attempt with the given research Sharpe; everything else is filler."""
    evaluated = status == OK
    return AttemptRecord(
        attempt=attempt,
        status=status,
        errors=(),
        proposed=None,
        canonical={"n": attempt} if evaluated else None,
        canonical_hash=f"c{attempt}" if evaluated else None,
        behaviour_hash=f"b{attempt}" if evaluated else None,
        duplicate_of=None,
        metrics=dataclasses.replace(BASE, sharpe=sharpe) if evaluated else None,
        ineligible=ineligible,
        notes=None,
        calls=(),
        timing=Timing(utc="t", elapsed_s=0.0, propose_s=0.0, evaluate_s=0.0),
    )


def on_validation(sharpe: float, eligible: bool = True) -> PeriodScore:
    reasons = () if eligible else ("max drawdown 41.00% is above the limit of 30%",)
    return PeriodScore(dataclasses.replace(BASE, sharpe=sharpe), reasons)


# --- the rule object ---------------------------------------------------------------------


def test_the_frozen_rule_is_the_one_oriol_decided() -> None:
    # PLAN.md section 8.2, frozen on 2026-11-13 (D-69): drawdown 40%, turnover
    # 24, exposure 20%, shortlist of 5. Before the freeze this test pinned the
    # provisional rule (30 / 24 / 20 / 5).
    rule = SELECTION_V1
    assert rule.version == "1" and not rule.provisional
    assert rule.shortlist_size == 5
    assert rule.eligibility is ELIGIBILITY_V1
    assert (rule.eligibility.max_drawdown, rule.eligibility.max_turnover) == (0.40, 24.0)
    assert rule.eligibility.min_exposure == 0.20


def test_a_rule_says_whether_it_is_still_provisional() -> None:
    assert PROVISIONAL_SELECTION.provisional
    frozen_limits = EligibilityRule(
        version="1", max_drawdown=0.3, max_turnover=24.0, min_exposure=0.2
    )
    assert not SelectionRule("1", frozen_limits, 5).provisional
    # Provisional limits make the whole rule provisional, whatever it is called.
    assert SelectionRule("1", PROVISIONAL_RULE, 5).provisional
    assert SelectionRule("1-provisional", frozen_limits, 5).provisional


def test_a_shortlist_holds_at_least_one_strategy() -> None:
    with pytest.raises(ValueError, match="shortlist_size"):
        SelectionRule("x", PROVISIONAL_RULE, 0)


# --- the shortlist: research numbers only ----------------------------------------------------


def test_the_shortlist_is_the_best_research_sharpe_first() -> None:
    #  attempt   1     2     3     4     5     6     7
    #  sharpe   0.40  0.90  0.10  0.75  0.60  0.95  0.20
    # The five highest are 0.95 (#6), 0.90 (#2), 0.75 (#4), 0.60 (#5), 0.40 (#1).
    sharpes = [0.40, 0.90, 0.10, 0.75, 0.60, 0.95, 0.20]
    records = [record(k + 1, value) for k, value in enumerate(sharpes)]
    assert shortlist(records, 5) == [6, 2, 4, 5, 1]
    assert shortlist(records, 2) == [6, 2]
    assert shortlist(records, 1) == [6]


def test_a_run_with_fewer_eligible_strategies_has_a_shorter_shortlist() -> None:
    records = [record(1, 0.3), record(2, 0.5)]
    assert shortlist(records, 5) == [2, 1]
    assert shortlist([], 5) == []


def test_an_ineligible_strategy_is_never_shortlisted_however_good() -> None:
    # #2 has by far the best Sharpe but broke the turnover limit on research.
    records = [
        record(1, 0.50),
        record(2, 3.00, ineligible=("turnover 31.20 per year is above the limit of 24",)),
        record(3, 0.40),
    ]
    assert shortlist(records, 5) == [1, 3]


def test_only_evaluated_attempts_can_be_shortlisted() -> None:
    # An invalid reply and a duplicate have no metrics: they are not candidates.
    records = [
        record(1, 0.50),
        record(2, 0.0, status=INVALID_STRATEGY),
        record(3, 0.0, status=DUPLICATE_BEHAVIOUR),
        record(4, 0.60),
    ]
    assert shortlist(records, 5) == [4, 1]


def test_equal_research_sharpes_go_to_the_earlier_attempt() -> None:
    records = [record(1, 0.50), record(2, 0.70), record(3, 0.70), record(4, 0.50)]
    assert shortlist(records, 4) == [2, 3, 1, 4]
    # The tie decides who gets the last place.
    assert shortlist(records, 1) == [2]
    assert shortlist(records, 3) == [2, 3, 1]


def test_the_order_of_the_records_does_not_matter() -> None:
    records = [record(k + 1, value) for k, value in enumerate([0.4, 0.9, 0.1, 0.9])]
    assert shortlist(records, 3) == shortlist(list(reversed(records)), 3) == [2, 4, 1]


def test_a_negative_sharpe_can_be_shortlisted() -> None:
    # The rule ranks; it has no minimum. A run whose eligible strategies all
    # lost money still has a shortlist, and validation decides.
    assert shortlist([record(1, -0.20), record(2, -0.05)], 5) == [2, 1]


def test_an_undefined_research_sharpe_is_ineligible_and_so_not_shortlisted() -> None:
    # The research loop marks a NaN metric as a reason for ineligibility; the
    # shortlist relies on that mark and never has to compare a NaN.
    records = [record(1, math.nan, ineligible=("sharpe is undefined",)), record(2, 0.1)]
    assert shortlist(records, 5) == [2]


# --- the selection: validation decides among the shortlist ----------------------------------------


def test_the_selected_strategy_has_the_best_validation_sharpe_of_the_shortlist() -> None:
    # Research order was 6, 2, 4; on validation #4 is best.
    validation = {6: on_validation(0.10), 2: on_validation(0.35), 4: on_validation(0.55)}
    assert select([6, 2, 4], validation) == 4


def test_the_research_order_plays_no_part_in_the_selection() -> None:
    validation = {6: on_validation(0.10), 2: on_validation(0.35), 4: on_validation(0.55)}
    assert select([4, 2, 6], validation) == select([2, 6, 4], validation) == 4


def test_a_strategy_that_is_not_eligible_on_validation_cannot_be_selected() -> None:
    # #4 has the best validation Sharpe but broke the drawdown limit there.
    validation = {
        6: on_validation(0.10),
        2: on_validation(0.35),
        4: on_validation(0.55, eligible=False),
    }
    assert select([6, 2, 4], validation) == 2


def test_a_run_whose_shortlist_fails_on_validation_selects_nothing() -> None:
    validation = {1: on_validation(0.9, eligible=False), 2: on_validation(0.8, eligible=False)}
    assert select([1, 2], validation) is None
    assert select([], {}) is None


def test_equal_validation_sharpes_go_to_the_earlier_attempt() -> None:
    validation = {9: on_validation(0.40), 3: on_validation(0.40), 5: on_validation(0.20)}
    assert select([9, 3, 5], validation) == 3
    assert select([5, 3, 9], validation) == 3


def test_a_negative_validation_sharpe_is_still_a_selection() -> None:
    # Eligible on validation and the best of the shortlist: it is selected and
    # goes to the holdout. Whether it is any good is what the holdout is for.
    assert select([1, 2], {1: on_validation(-0.30), 2: on_validation(-0.10)}) == 2


def test_a_strategy_outside_the_shortlist_cannot_be_selected() -> None:
    # #7 did best on validation but was not shortlisted on research.
    validation = {1: on_validation(0.2), 2: on_validation(0.3), 7: on_validation(2.0)}
    assert select([1, 2], validation) == 2


def test_a_missing_validation_result_is_an_error_not_a_guess() -> None:
    with pytest.raises(KeyError):
        select([1, 2], {1: on_validation(0.2)})


def test_shortlist_then_select_on_one_run_worked_by_hand() -> None:
    #  attempt        1      2      3      4      5      6      7      8
    #  research      0.80   0.95   0.60   0.70   0.90   0.20   0.85   0.75
    #  eligible R    yes    no     yes    yes    yes    yes    yes    yes
    #  shortlist (5): 5 (0.90), 7 (0.85), 1 (0.80), 8 (0.75), 4 (0.70)
    #  validation    0.10          --     0.50   0.45          0.60   0.30
    #  eligible V    yes                  yes    yes           no     yes
    #  selected: #4 (0.50); #7 has 0.60 but is not eligible on validation.
    research = [0.80, 0.95, 0.60, 0.70, 0.90, 0.20, 0.85, 0.75]
    records = [record(k + 1, value) for k, value in enumerate(research)]
    records[1] = record(2, 0.95, ineligible=("exposure 12.00% is below the minimum of 20%",))
    listed = shortlist(records, PROVISIONAL_SELECTION.shortlist_size)
    assert listed == [5, 7, 1, 8, 4]
    validation = {
        1: on_validation(0.10),
        4: on_validation(0.50),
        5: on_validation(0.45),
        7: on_validation(0.60, eligible=False),
        8: on_validation(0.30),
    }
    assert select(listed, validation) == 4
