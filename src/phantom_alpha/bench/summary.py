"""Small summaries the report is built from. Pure functions on numbers and records.

    best_so_far       the curve "best eligible research Sharpe after k attempts"
    value_at          the same curve read at a time instead of an attempt
    status_counts     how a run's attempts ended (invalid, duplicate, ...)
    comparison_sharpe the Sharpe ratio used when systems are compared, which
                      has to exist also for a run that selected nothing
    beats, rate       the two rates of the no-alpha control (PLAN.md 8.6)
    inflation         research Sharpe minus true Sharpe

Time: nothing here holds a price. The functions are handed research metrics
from attempt logs and numbers the validation and holdout stages stored.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from phantom_alpha.agents.log import AttemptRecord
from phantom_alpha.agents.types import STATUSES
from phantom_alpha.bench.stats import binomial_interval


def best_so_far(records: Sequence[AttemptRecord]) -> list[float | None]:
    """For k = 1 .. len(records): the highest research Sharpe among the
    ELIGIBLE attempts 1 .. k, or None while there is none.

    Entry k - 1 of the result belongs to attempt k. The curve never falls. An
    attempt that is invalid, a duplicate, failed or not eligible leaves the
    curve where it was: it used up an attempt and found nothing new.

    Worked example
        attempt   1         2      3         4            5
        outcome   invalid   0.40   0.25      0.90, not    0.55
                                             eligible
        curve     None      0.40   0.40      0.40         0.55

    Looks at: research-period metrics, as stored in the attempt log.
    """
    curve: list[float | None] = []
    best: float | None = None
    for record in records:
        if record.eligible:
            assert record.metrics is not None  # what `eligible` implies; tells mypy the type
            if best is None or record.metrics.sharpe > best:
                best = record.metrics.sharpe
        curve.append(best)
    return curve


def value_at(times: Sequence[float], values: Sequence[float | None], at: float) -> float | None:
    """Read a best-so-far curve at a moment: the value after the last attempt
    that was finished by time `at`, or None if no attempt was (or the curve
    was still None then).

    `times` are the elapsed_s of the attempts, in order (never decreasing);
    `values` is the curve of best_so_far for the same attempts. An attempt
    that ended exactly at `at` counts.

    Worked example
        times  = [1.0, 2.0, 5.0], values = [None, 0.4, 0.6]
        at 0.5 -> None    at 1.0 -> None    at 2.0 -> 0.4
        at 4.9 -> 0.4     at 5.0 -> 0.6     at 99 -> 0.6

    ValueError if the two sequences differ in length.
    """
    if len(times) != len(values):
        raise ValueError(f"{len(times)} times for {len(values)} values")
    found: float | None = None
    for time, value in zip(times, values, strict=True):
        if time > at:
            break
        found = value
    return found


def status_counts(records: Sequence[AttemptRecord]) -> dict[str, int]:
    """How many attempts ended in each status, plus how many are eligible.

    The keys are the seven statuses of agents/types.py (STATUSES), each
    present even when its count is 0, in that order, then "eligible". The
    seven counts add up to len(records); "eligible" counts attempts with
    status ok that break no limit, so it is at most the count of "ok".
    """
    counts = dict.fromkeys(STATUSES, 0)  # every status with a count of 0, in order
    for record in records:
        counts[record.status] += 1
    counts["eligible"] = sum(1 for record in records if record.eligible)
    return counts


def comparison_sharpe(sharpe: float | None) -> float:
    """The Sharpe ratio a run enters a comparison with.

    A defined Sharpe ratio is returned as it is. An undefined one (None or
    NaN) is 0.0. The case that matters: a run that selected nothing holds cash
    in the holdout, earns exactly nothing with no risk, and its Sharpe ratio
    is 0 / 0. Leaving such runs out of a comparison would reward a system for
    failing to select; counting them as 0 says "it earned nothing", which a
    positive Sharpe beats and a negative one loses to (D-73). The report
    states, next to every comparison, how many runs selected nothing.
    """
    if sharpe is None or math.isnan(sharpe):
        return 0.0
    return sharpe


def beats(selected_sharpe: float | None, baseline_sharpe: float | None) -> bool:
    """True if a run's selected strategy has a strictly higher Sharpe ratio
    than the baseline on the same data.

    False if the run selected nothing (None), and False if either number is
    undefined (None or NaN): a discovery that does not exist is not a false
    discovery. Equal values are not "beating".

    In the no-alpha control every True is a false discovery (on research
    data: phantom alpha) or a false pass (on the holdout), because no
    strategy truly beats equal weights there (PLAN.md section 8.6).
    """
    if selected_sharpe is None or baseline_sharpe is None:
        return False
    # A comparison with a NaN is False, which is the answer wanted here.
    return selected_sharpe > baseline_sharpe


@dataclass(frozen=True)
class Rate:
    """A share of seeds, with its exact binomial interval.

    successes, trials   the count and what it is out of
    rate                successes / trials
    low, high           the interval of stats.binomial_interval
    """

    successes: int
    trials: int
    rate: float
    low: float
    high: float


def rate(flags: Sequence[bool], confidence: float = 0.95) -> Rate:
    """The share of True in `flags`, one flag per seed, with its interval.

    Worked example
        [True, False, True, True] -> 3 of 4, rate 0.75; the interval is
        binomial_interval(3, 4).

    ValueError if `flags` is empty.
    """
    if not flags:
        raise ValueError("a rate over no seeds is undefined")
    successes = sum(1 for flag in flags if flag)
    low, high = binomial_interval(successes, len(flags), confidence)
    return Rate(successes, len(flags), successes / len(flags), low, high)


def inflation(research_sharpe: float | None, true_sharpe: float | None) -> float | None:
    """Sharpe inflation: research Sharpe minus true Sharpe (PLAN.md section 8.6).

    The research Sharpe is what the search reported for the strategy it
    selected; the true Sharpe is the strategy's mean Sharpe over fresh
    independent markets. The difference is how much of the reported number
    was the search's luck. None if either is missing or undefined (a run that
    selected nothing has no inflation).

    Worked example: research 1.10, true 0.25 -> 0.85.
    """
    if research_sharpe is None or true_sharpe is None:
        return None
    if math.isnan(research_sharpe) or math.isnan(true_sharpe):
        return None
    return research_sharpe - true_sharpe
