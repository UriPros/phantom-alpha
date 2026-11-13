"""The small summaries of the report, on runs written by hand.

Written and committed before the bodies of bench/summary.py (CLAUDE.md rule 6).
"""

import math

import pytest

from phantom_alpha.agents.types import (
    DUPLICATE_BEHAVIOUR,
    DUPLICATE_CANONICAL,
    EVAL_ERROR,
    INVALID_JSON,
    INVALID_STRATEGY,
    LLM_ERROR,
    STATUSES,
)
from phantom_alpha.bench.stats import binomial_interval
from phantom_alpha.bench.summary import (
    Rate,
    beats,
    best_so_far,
    comparison_sharpe,
    inflation,
    rate,
    status_counts,
    value_at,
)
from tests.bench.helpers import logged

TOO_DEEP = ("max drawdown 55.00% is above the limit of 40%",)

# The run of the worked example in best_so_far's docstring.
RUN = [
    logged(1, status=INVALID_STRATEGY, elapsed_s=1.0),
    logged(2, 0.40, elapsed_s=2.0),
    logged(3, 0.25, elapsed_s=3.5),
    logged(4, 0.90, ineligible=TOO_DEEP, elapsed_s=4.0),
    logged(5, 0.55, elapsed_s=9.0),
]

# --- best so far -------------------------------------------------------------------------


def test_the_curve_of_the_worked_example() -> None:
    #  attempt  1        2     3     4 (0.90, not eligible)  5
    #  curve    None     0.40  0.40  0.40                    0.55
    assert best_so_far(RUN) == [None, 0.40, 0.40, 0.40, 0.55]


def test_the_curve_has_one_entry_per_attempt_and_never_falls() -> None:
    records = [logged(k + 1, s) for k, s in enumerate([0.3, 0.1, 0.5, 0.5, -0.2, 0.7, 0.6])]
    assert best_so_far(records) == [0.3, 0.3, 0.5, 0.5, 0.5, 0.7, 0.7]


def test_a_strategy_that_breaks_a_limit_never_raises_the_curve() -> None:
    records = [logged(1, 2.0, ineligible=TOO_DEEP), logged(2, -0.3), logged(3, 1.5)]
    # Attempt 1 is not eligible; attempt 2 is, with a negative Sharpe; attempt 3 is eligible.
    assert best_so_far(records) == [None, -0.3, 1.5]


def test_attempts_that_found_nothing_leave_the_curve_where_it_was() -> None:
    records = [
        logged(1, 0.2),
        logged(2, status=DUPLICATE_BEHAVIOUR),
        logged(3, status=INVALID_JSON),
        logged(4, status=LLM_ERROR),
    ]
    assert best_so_far(records) == [0.2, 0.2, 0.2, 0.2]


def test_a_run_with_no_eligible_strategy_has_an_empty_curve() -> None:
    assert best_so_far([logged(1, status=INVALID_JSON), logged(2, 0.9, ineligible=TOO_DEEP)]) == [
        None,
        None,
    ]
    assert best_so_far([]) == []


# --- reading the curve at a time ---------------------------------------------------------

TIMES = [1.0, 2.0, 5.0]
CURVE: list[float | None] = [None, 0.4, 0.6]


def test_the_curve_at_a_time_is_its_value_after_the_last_finished_attempt() -> None:
    assert value_at(TIMES, CURVE, 4.9) == 0.4
    assert value_at(TIMES, CURVE, 99.0) == 0.6


def test_an_attempt_that_ended_exactly_then_counts() -> None:
    assert value_at(TIMES, CURVE, 2.0) == 0.4
    assert value_at(TIMES, CURVE, 5.0) == 0.6


def test_before_the_first_eligible_strategy_the_curve_has_no_value() -> None:
    assert value_at(TIMES, CURVE, 0.5) is None  # no attempt finished yet
    assert value_at(TIMES, CURVE, 1.0) is None  # one finished, nothing eligible
    assert value_at([], [], 3.0) is None


def test_reading_the_run_of_the_worked_example_by_time() -> None:
    times = [record.timing.elapsed_s for record in RUN]  # 1, 2, 3.5, 4, 9
    curve = best_so_far(RUN)
    assert [value_at(times, curve, at) for at in (1.5, 2.0, 8.9, 9.0)] == [None, 0.40, 0.40, 0.55]


def test_times_and_values_must_belong_to_the_same_attempts() -> None:
    with pytest.raises(ValueError):
        value_at([1.0, 2.0], [0.1], 1.5)


# --- how the attempts ended --------------------------------------------------------------


def test_every_status_is_counted_and_every_status_is_listed() -> None:
    records = [
        logged(1, 0.4),
        logged(2, 0.9, ineligible=TOO_DEEP),
        logged(3, status=INVALID_JSON),
        logged(4, status=INVALID_STRATEGY),
        logged(5, status=INVALID_STRATEGY),
        logged(6, status=DUPLICATE_CANONICAL),
        logged(7, status=DUPLICATE_BEHAVIOUR),
        logged(8, status=LLM_ERROR),
        logged(9, 0.1),
    ]
    counts = status_counts(records)
    assert counts == {
        "ok": 3,
        "invalid_json": 1,
        "invalid_strategy": 2,
        "duplicate_canonical": 1,
        "duplicate_behaviour": 1,
        "eval_error": 0,
        "llm_error": 1,
        "eligible": 2,
    }
    assert list(counts) == [*STATUSES, "eligible"]
    assert sum(counts[status] for status in STATUSES) == len(records)


def test_an_empty_run_counts_zero_of_everything() -> None:
    counts = status_counts([])
    assert set(counts.values()) == {0} and len(counts) == len(STATUSES) + 1


def test_a_failed_evaluation_is_counted_as_such() -> None:
    assert status_counts([logged(1, status=EVAL_ERROR)])["eval_error"] == 1


# --- the Sharpe ratio a run is compared with ---------------------------------------------


def test_a_defined_sharpe_is_compared_as_it_is() -> None:
    assert comparison_sharpe(0.83) == 0.83
    assert comparison_sharpe(-1.2) == -1.2
    assert comparison_sharpe(0.0) == 0.0


def test_a_run_in_cash_is_compared_as_zero() -> None:
    # Selected nothing: no number in the file (None), or the undefined Sharpe
    # of a series of zeros (NaN).
    assert comparison_sharpe(None) == 0.0
    assert comparison_sharpe(math.nan) == 0.0


# --- the control's two rates and the inflation -------------------------------------------


def test_a_selected_strategy_beats_the_baseline_only_with_a_strictly_higher_sharpe() -> None:
    assert beats(0.61, 0.60)
    assert not beats(0.60, 0.60)
    assert not beats(0.59, 0.60)
    assert beats(-0.1, -0.2)


def test_a_run_that_selected_nothing_discovered_nothing() -> None:
    assert not beats(None, 0.3)
    assert not beats(None, -5.0)  # not even against a losing baseline


def test_an_undefined_number_is_not_a_discovery() -> None:
    assert not beats(math.nan, 0.3)
    assert not beats(0.8, math.nan)
    assert not beats(0.8, None)


def test_a_rate_is_a_count_of_seeds_with_its_exact_interval() -> None:
    got = rate([True, False, True, True])
    low, high = binomial_interval(3, 4)
    assert got == Rate(successes=3, trials=4, rate=0.75, low=low, high=high)


def test_the_rates_of_no_seed_and_of_every_seed() -> None:
    none = rate([False] * 8)
    assert (none.successes, none.rate, none.low) == (0, 0.0, 0.0)
    assert none.high == pytest.approx(0.369417, abs=1e-6)  # 1 - 0.025^(1/8)
    every = rate([True] * 8)
    assert (every.successes, every.rate, every.high) == (8, 1.0, 1.0)
    assert every.low == pytest.approx(0.630583, abs=1e-6)


def test_a_rate_can_be_given_another_confidence() -> None:
    assert (rate([True, False], confidence=0.80).low, rate([True, False], 0.80).high) == (
        binomial_interval(1, 2, 0.80)
    )


def test_a_rate_over_no_seeds_is_refused() -> None:
    with pytest.raises(ValueError):
        rate([])


def test_inflation_is_research_minus_true() -> None:
    assert inflation(1.10, 0.25) == pytest.approx(0.85)
    # A strategy that looked worse in research than it truly is: negative.
    assert inflation(0.10, 0.25) == pytest.approx(-0.15)


def test_a_run_that_selected_nothing_has_no_inflation() -> None:
    assert inflation(None, 0.25) is None
    assert inflation(1.1, None) is None
    assert inflation(math.nan, 0.25) is None
    assert inflation(1.1, math.nan) is None
