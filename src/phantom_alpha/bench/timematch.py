"""Time-matched random search: where the long random run is cut (PLAN.md section 7.4).

The main comparison gives every system the same number of attempts. That is
generous to the LLM agents in one respect: an attempt costs them seconds and
costs random search milliseconds. The secondary, pre-registered analysis asks
the other question: "does the agent beat brute force given the same TIME?"

How it is built (D-72). Besides its run with the common budget, random search
makes one long run per seed and part (system name "random_long", its own,
larger budget, the same seed, so its first attempts are the attempts of the
short run). Nothing is stopped by a clock: the long run is cut afterwards,

    limit   = the median, over the seeds of a part, of the running time of an
              LLM system's complete runs (the elapsed_s of their last attempt);
    prefix  = the attempts of the long run that were finished within `limit`
              seconds of running time.

The selection rule is then applied to the prefix exactly as to any run. There
is one cut per LLM system, so "time-matched to llm" and "time-matched to
llm_reflect" are two prefixes of the same long run.

If the long run ended before the limit, random search had LESS time than the
agent. The cut is then the whole run and `exhausted` says so; the report
repeats it wherever the comparison is shown.

What a time is. `elapsed_s` is the running time of a run up to the end of an
attempt, as the research loop measured it on this machine (agents/log.py); time
during which an interrupted run was not running is not counted. The clock
readings sit in the attempt logs, the logs are frozen, so the cut is a
function of frozen files and cannot be moved after the freeze.

Time: pure functions of attempt records. No prices.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from phantom_alpha.agents.log import AttemptRecord


@dataclass(frozen=True)
class TimeCut:
    """Where a long run is cut.

    limit_s     the running time it was matched to
    attempts    how many of its attempts, from the first, fit into that time
    exhausted   True if the whole run fits: its budget ended before the time did
    """

    limit_s: float
    attempts: int
    exhausted: bool


def run_seconds(records: Sequence[AttemptRecord]) -> float:
    """The running time of a complete run: the elapsed_s of its last attempt.

    ValueError if the run has no attempts.
    """
    if not records:
        raise ValueError("a run without attempts has no running time")
    return records[-1].timing.elapsed_s


def median_seconds(seconds: Sequence[float]) -> float:
    """The median of the running times of several runs.

    With an even count it is the mean of the two middle values:
    [400, 700, 500, 600] -> 550. ValueError if `seconds` is empty.
    """
    if not seconds:
        raise ValueError("the median of no running times is undefined")
    return float(statistics.median(seconds))


def cut_at(records: Sequence[AttemptRecord], limit_s: float) -> TimeCut:
    """Cut a long run at `limit_s` seconds of running time.

    `attempts` is the number of attempts, counted from the first, whose
    elapsed_s is at most limit_s; an attempt that ended exactly on the limit
    counts. Counting stops at the first attempt that ended later (elapsed_s
    never decreases along a run). `exhausted` is True when every attempt of
    the run counts.

    Worked example
        elapsed_s of the attempts: 0.1, 0.2, 0.3, 0.4, 0.5
        limit 0.3   -> attempts 3, not exhausted
        limit 0.05  -> attempts 0, not exhausted (nothing was finished in time)
        limit 2.0   -> attempts 5, exhausted

    ValueError if limit_s is negative or NaN.
    """
    if not limit_s >= 0.0:  # written this way so that NaN is refused too
        raise ValueError(f"the limit must be a time of 0 seconds or more, got {limit_s}")
    attempts = 0
    for record in records:
        if record.timing.elapsed_s > limit_s:
            break
        attempts += 1
    return TimeCut(limit_s=limit_s, attempts=attempts, exhausted=attempts == len(records))
