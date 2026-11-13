"""Where the long random run is cut, on runs written by hand.

Written and committed before the bodies of bench/timematch.py (CLAUDE.md rule 6).
"""

import math

import pytest

from phantom_alpha.agents.log import AttemptRecord
from phantom_alpha.agents.types import INVALID_STRATEGY
from phantom_alpha.bench.timematch import TimeCut, cut_at, median_seconds, run_seconds
from tests.bench.helpers import logged


def run(*elapsed: float) -> list[AttemptRecord]:
    """A run whose attempts ended at these running times, in seconds."""
    return [logged(k + 1, 0.5, elapsed_s=seconds) for k, seconds in enumerate(elapsed)]


# --- the running time of a run -----------------------------------------------------------


def test_the_running_time_of_a_run_is_when_its_last_attempt_ended() -> None:
    assert run_seconds(run(10.0, 25.0, 400.5)) == 400.5
    assert run_seconds(run(3.0)) == 3.0


def test_an_attempt_without_a_strategy_took_time_too() -> None:
    # The last attempt was invalid: it still ended the run, at 12 seconds.
    records = [logged(1, 0.5, elapsed_s=5.0), logged(2, status=INVALID_STRATEGY, elapsed_s=12.0)]
    assert run_seconds(records) == 12.0


def test_a_run_without_attempts_has_no_running_time() -> None:
    with pytest.raises(ValueError):
        run_seconds([])


# --- the median over the seeds -----------------------------------------------------------


def test_the_median_of_an_odd_number_of_runs_is_the_middle_one() -> None:
    assert median_seconds([673.0, 400.0, 669.0]) == 669.0


def test_the_median_of_an_even_number_of_runs_is_the_mean_of_the_two_middle_ones() -> None:
    # sorted 400, 500, 600, 700: (500 + 600) / 2.
    assert median_seconds([400.0, 700.0, 500.0, 600.0]) == 550.0


def test_one_slow_run_does_not_move_the_median() -> None:
    # A run that hit a timeout and took an hour: the mean would be 1,080 s.
    assert median_seconds([400.0, 410.0, 420.0, 430.0, 3600.0]) == 420.0


def test_the_median_of_no_runs_is_refused() -> None:
    with pytest.raises(ValueError):
        median_seconds([])


# --- the cut -----------------------------------------------------------------------------

LONG = run(0.1, 0.2, 0.3, 0.4, 0.5)


def test_the_cut_keeps_the_attempts_that_were_finished_in_time() -> None:
    assert cut_at(LONG, 0.35) == TimeCut(limit_s=0.35, attempts=3, exhausted=False)


def test_an_attempt_that_ended_exactly_on_the_limit_counts() -> None:
    assert cut_at(LONG, 0.3) == TimeCut(limit_s=0.3, attempts=3, exhausted=False)


def test_a_limit_before_the_first_attempt_keeps_nothing() -> None:
    assert cut_at(LONG, 0.05) == TimeCut(limit_s=0.05, attempts=0, exhausted=False)


def test_a_run_that_ended_before_the_limit_is_exhausted() -> None:
    # Random search had less time than the agent it is matched to: 0.5 s of 2 s.
    assert cut_at(LONG, 2.0) == TimeCut(limit_s=2.0, attempts=5, exhausted=True)
    # Ending exactly on the limit: every attempt counts, so the budget ran out
    # no later than the time did.
    assert cut_at(LONG, 0.5) == TimeCut(limit_s=0.5, attempts=5, exhausted=True)


def test_the_cut_is_a_prefix_of_the_run() -> None:
    # Counting stops at the first attempt that ended after the limit. Running
    # times never decrease in a real log; if a later line claimed an earlier
    # time it would still not be counted, because the attempts before it were
    # not all finished in time.
    assert cut_at(run(0.1, 0.5, 0.2), 0.3).attempts == 1


def test_an_empty_long_run_is_cut_to_nothing() -> None:
    assert cut_at([], 10.0) == TimeCut(limit_s=10.0, attempts=0, exhausted=True)


def test_a_limit_that_is_not_a_time_is_refused() -> None:
    for limit in (-1.0, math.nan):
        with pytest.raises(ValueError):
            cut_at(LONG, limit)
