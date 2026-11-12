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

from phantom_alpha.agents.evaluator import Evaluation, ResearchEvaluator, SeenStrategies
from phantom_alpha.agents.log import AttemptLog, AttemptRecord, RunHeader, Timing, is_json_value
from phantom_alpha.agents.types import (
    INVALID_STRATEGY,
    OK,
    PROPOSER_FAILURES,
    Clock,
    Feedback,
    Proposal,
    Proposer,
)

TIMING_DECIMALS = 6  # durations are stored to the microsecond


def feedback_from(record: AttemptRecord) -> Feedback:
    """What the proposer is told about a logged attempt.

    The same function is used during a run and when a run is resumed from its
    file, so the proposer sees the same history either way.
    """
    return Feedback(
        attempt=record.attempt,
        status=record.status,
        errors=record.errors,
        proposed=record.proposed,
        canonical=record.canonical,
        metrics=record.metrics,
        ineligible=record.ineligible,
        duplicate_of=record.duplicate_of,
        notes=record.notes,
    )


def _check_evaluator(evaluator: ResearchEvaluator, header: RunHeader) -> None:
    """Raise ValueError unless `header` describes the evaluation `evaluator` performs."""
    described = {
        "panel_days": header.panel_days,
        "n_assets": header.n_assets,
        "research_start": header.research_start,
        "research_end": header.research_end,
        "commission_bps": header.commission_bps,
        "slippage_bps": header.slippage_bps,
        "eligibility": header.eligibility,
    }
    actual = {
        "panel_days": evaluator.n_days,
        "n_assets": evaluator.n_assets,
        "research_start": evaluator.research.start,
        "research_end": evaluator.research.end,
        "commission_bps": evaluator.costs.commission_bps,
        "slippage_bps": evaluator.costs.slippage_bps,
        "eligibility": evaluator.rule,
    }
    wrong = [name for name in described if described[name] != actual[name]]
    if wrong:
        details = "; ".join(f"{n}: header {described[n]!r}, evaluator {actual[n]!r}" for n in wrong)
        raise ValueError(f"the run header does not describe the evaluator ({details})")


def _no_evaluation(status: str, errors: tuple[str, ...]) -> Evaluation:
    """The outcome of an attempt in which nothing was evaluated."""
    return Evaluation(status, errors, None, None, None, None, None, ())


def _judge(
    proposal: Proposal, evaluator: ResearchEvaluator, seen: SeenStrategies
) -> tuple[object, Evaluation]:
    """Decide the outcome of one proposal: (the candidate as it will be logged, its evaluation)."""
    if proposal.failure is not None:
        if proposal.failure not in PROPOSER_FAILURES:
            raise ValueError(
                f"a proposer reported the failure {proposal.failure!r}; "
                f"the only failures it may report are {PROPOSER_FAILURES}"
            )
        return None, _no_evaluation(proposal.failure, proposal.errors)
    if not is_json_value(proposal.candidate):
        return None, _no_evaluation(INVALID_STRATEGY, ("the candidate is not a JSON value",))
    return proposal.candidate, evaluator.evaluate(proposal.candidate, seen)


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
    header = log.header
    _check_evaluator(evaluator, header)

    # Start from what the log holds: nothing for a new run, the attempts
    # already made for a resumed one.
    done = log.records
    history = [feedback_from(record) for record in done]
    seen = SeenStrategies()
    for record in done:
        if record.status == OK:
            assert record.canonical_hash is not None and record.behaviour_hash is not None
            seen.add(record.attempt, record.canonical_hash, record.behaviour_hash)
    if len(done) >= header.n_attempts:
        return
    elapsed_before = done[-1].timing.elapsed_s if done else 0.0

    loop_started = clock.seconds()
    for attempt in range(len(done) + 1, header.n_attempts + 1):
        before = clock.seconds()
        proposal = proposer.propose(history)
        proposed_at = clock.seconds()
        proposed, evaluation = _judge(proposal, evaluator, seen)
        evaluated_at = clock.seconds()

        record = AttemptRecord(
            attempt=attempt,
            status=evaluation.status,
            errors=evaluation.errors,
            proposed=proposed,
            canonical=evaluation.canonical,
            canonical_hash=evaluation.canonical_hash,
            behaviour_hash=evaluation.behaviour_hash,
            duplicate_of=evaluation.duplicate_of,
            metrics=evaluation.metrics,
            ineligible=evaluation.ineligible,
            notes=proposal.notes,
            calls=proposal.calls,
            timing=Timing(
                utc=clock.utc_now(),
                elapsed_s=round(elapsed_before + (evaluated_at - loop_started), TIMING_DECIMALS),
                propose_s=round(proposed_at - before, TIMING_DECIMALS),
                evaluate_s=round(evaluated_at - proposed_at, TIMING_DECIMALS),
            ),
        )
        log.append(record)  # on the disk before the next attempt starts

        if evaluation.status == OK:
            assert evaluation.canonical_hash is not None and evaluation.behaviour_hash is not None
            seen.add(attempt, evaluation.canonical_hash, evaluation.behaviour_hash)
        history.append(feedback_from(record))
