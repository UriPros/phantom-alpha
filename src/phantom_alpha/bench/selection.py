"""The selection rule: which strategy of a run goes to the holdout (PLAN.md section 8.2).

Three steps, the same for every system and every seed:

    eligible    on a period: maximum drawdown, turnover and exposure within the
                limits and all metrics defined (agents/eligibility.py; the
                research loop already recorded this for the research period);
    shortlist   per run: the `shortlist_size` eligible strategies with the
                highest RESEARCH Sharpe ratio;
    selection   per run: among the shortlist, the strategy with the highest
                VALIDATION Sharpe ratio that is also eligible on validation.

Ties go to the earlier attempt. If no shortlisted strategy is eligible on
validation, the run selects nothing: it holds cash in the holdout and is
reported as having selected nothing.

Why two steps. The research period is where the search happened, so the best
research Sharpe of many tries is biased upwards; choosing the final strategy
on data the search never saw removes most of that bias from the choice. The
shortlist keeps the number of looks at the validation period small and fixed:
`shortlist_size` strategies per run, whatever the budget.

The functions here are pure: they receive numbers that were computed elsewhere
and return attempt numbers. The shortlist is built from research results only;
`shortlist` has no parameter through which a validation number could reach it.

The rule is FROZEN as version 1 (Oriol, 2026-11-13, decision D-69): the
limits of agents/eligibility.py and a shortlist of 5. A rule whose version
says "provisional" is still refused by a final run (bench/protocol.py); the
check stays, for any later version that is being worked on.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from phantom_alpha.agents.eligibility import ELIGIBILITY_V1, EligibilityRule
from phantom_alpha.agents.log import AttemptRecord
from phantom_alpha.engine.scoring import Score


@dataclass(frozen=True)
class SelectionRule:
    """The whole rule: a version name, the eligibility limits, the size of the shortlist."""

    version: str
    eligibility: EligibilityRule
    shortlist_size: int

    def __post_init__(self) -> None:
        if self.shortlist_size < 1:
            raise ValueError("shortlist_size must be at least 1")

    @property
    def provisional(self) -> bool:
        """True while the limits have not been frozen (the version says so)."""
        return "provisional" in self.version or "provisional" in self.eligibility.version


SELECTION_V1 = SelectionRule(version="1", eligibility=ELIGIBILITY_V1, shortlist_size=5)


@dataclass(frozen=True)
class PeriodScore:
    """A strategy's metrics over one period and why they break the limits, if they do."""

    score: Score
    ineligible: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        return not self.ineligible


def shortlist(records: Sequence[AttemptRecord], size: int) -> list[int]:
    """The attempt numbers of a run's shortlist, best research Sharpe first.

    Only attempts that were evaluated and are eligible on the research period
    (record.eligible) can be on it. Equal Sharpe ratios are ordered by attempt
    number, earlier first. At most `size` attempts; fewer, or none, if the run
    has fewer eligible strategies. A duplicate has no metrics of its own and
    is never on the list, so the strategies listed are distinct.

    Looks at: research-period metrics, as stored in the attempt log.
    """
    candidates = [record for record in records if record.eligible]

    def rank(record: AttemptRecord) -> tuple[float, int]:
        assert record.metrics is not None  # what `eligible` implies; tells mypy the type
        # Sorting by (-sharpe, attempt) puts the highest Sharpe first and,
        # among equal ones, the lowest attempt number first.
        return (-record.metrics.sharpe, record.attempt)

    return [record.attempt for record in sorted(candidates, key=rank)[:size]]


def select(shortlisted: Sequence[int], validation: Mapping[int, PeriodScore]) -> int | None:
    """The attempt a run selects, or None if it selects nothing.

    `shortlisted` are attempt numbers and `validation` holds the validation
    result of each of them (KeyError if one is missing: a strategy is not
    selected on a number that was never computed). The selected attempt is
    the one with the highest validation Sharpe among those eligible on
    validation; equal values go to the earlier attempt. None if no
    shortlisted strategy is eligible on validation.

    Entries of `validation` for attempts that are not shortlisted are ignored:
    a strategy that was not shortlisted cannot be selected, however well it
    did on validation.
    """
    # Every shortlisted attempt is looked up first, so a missing result is an
    # error even when another attempt would have won anyway.
    results = [(attempt, validation[attempt]) for attempt in shortlisted]
    eligible = [(attempt, result) for attempt, result in results if result.eligible]
    if not eligible:
        return None
    best = min(eligible, key=lambda item: (-item[1].score.sharpe, item[0]))
    return best[0]
