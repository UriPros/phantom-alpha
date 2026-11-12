"""The research loop: the one loop every searching system goes through.

    for each attempt until the budget is used:
        ask the proposer for a candidate, given the history so far
        evaluate it on the research period (or record why there is nothing to evaluate)
        append the attempt to the log
        add it to the history

The proposer chooses the candidate. Everything else is done here and in the
evaluator, identically for random search and for the LLM agents: what counts
as valid, what counts as a duplicate, how a strategy is backtested and scored,
how many attempts there are, and what is written down.

Budget. The number of attempts is part of the run's header. Every pass through
the loop consumes one attempt, whatever its outcome: an invalid reply, a
duplicate and a model error cost the same as a good strategy (D-14).

Resuming. The loop starts from whatever the log already holds: the history and
the register of seen strategies are rebuilt from its records, and the next
attempt is the one after the last complete line. An uninterrupted run and a
run interrupted any number of times write the same attempts.

Time: the loop holds an evaluator whose panel ends with the research period.
The clock is used for the "timing" entries of the log and for nothing else.
"""

from phantom_alpha.agents.evaluator import ResearchEvaluator
from phantom_alpha.agents.log import AttemptLog, AttemptRecord
from phantom_alpha.agents.types import Clock, Feedback, Proposer


def feedback_from(record: AttemptRecord) -> Feedback:
    """What the proposer is told about a logged attempt.

    The same function is used during a run and when a run is resumed from its
    file, so the proposer sees the same history either way.
    """
    raise NotImplementedError


def run_research(
    proposer: Proposer, evaluator: ResearchEvaluator, log: AttemptLog, clock: Clock
) -> None:
    """Run (or continue) the research stage of one run until its budget is used.

    The budget is `log.header.n_attempts`. Returns when the log holds that
    many attempts; does nothing if it already does.

    A candidate that cannot be written as strict JSON (it contains NaN, or
    something that is not JSON at all) is logged as an invalid strategy with
    `proposed` set to None: the log must stay readable whatever a proposer
    returns.

    Clock readings, in this order: once when the loop starts; then for each
    attempt before the proposer, after it, after the evaluation, and once more
    for the timestamp.

    Raises ValueError if the evaluator is not the one the header describes
    (panel shape, research rows, costs, eligibility rule), or if a proposer
    reports a failure that is not one of PROPOSER_FAILURES. An exception
    raised by the proposer is not caught: the run stops and can be resumed.
    """
    raise NotImplementedError
