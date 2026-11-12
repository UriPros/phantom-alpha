"""The research evaluator: the only thing in a research run that touches prices.

    candidate -> validate -> canonical form and hash -> target weights
              -> behaviour hash -> backtest -> research metrics -> eligibility

It is built from a panel that has ALREADY been cut at the end of the research
period (data.panel.truncate), and it refuses any other panel. So the research
loop, the proposers and the log cannot see a validation or holdout price:
those rows are not in memory. This is a property of what the object holds, not
of how carefully it is used (PLAN.md section 3).

Duplicates. A run should not be credited twice for one strategy (D-13). The
loop keeps a `SeenStrategies` register of the strategies it has evaluated and
passes it in; a candidate whose canonical hash or behaviour hash is in the
register is reported as a duplicate of the attempt that came first, and gets
no metrics of its own. A respelled strategy is recognised before anything is
computed; a different formula with the same positions after the weights are
known and before the backtest.

Time: the evaluator only ever sees rows [0, research.end). Scoring uses the
rows [research.start, research.end): the warm-up is never scored.
"""

from dataclasses import dataclass

from phantom_alpha.agents.eligibility import PROVISIONAL_RULE, EligibilityRule
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.costs import DEFAULT_COSTS, CostModel
from phantom_alpha.engine.scoring import Score


@dataclass(frozen=True)
class Evaluation:
    """The outcome of evaluating one candidate.

    status          OK, INVALID_STRATEGY, DUPLICATE_CANONICAL, DUPLICATE_BEHAVIOUR
                    or EVAL_ERROR (agents/types.py)
    errors          the validator's messages, or the error of a failed evaluation
    canonical       canonical form; None if the candidate is not a valid strategy
    canonical_hash  likewise
    behaviour_hash  hash of the research-period decisions; None if they were
                    not computed (invalid, or recognised by its canonical hash)
    duplicate_of    the attempt that first had this strategy, for a duplicate
    metrics         the eight research metrics; only for status OK
    ineligible      why the metrics break the eligibility rule; () if they do not
    """

    status: str
    errors: tuple[str, ...]
    canonical: JsonObject | None
    canonical_hash: str | None
    behaviour_hash: str | None
    duplicate_of: int | None
    metrics: Score | None
    ineligible: tuple[str, ...]


class SeenStrategies:
    """The distinct strategies a run has evaluated: hash -> the attempt that came first.

    Only attempts with status OK are registered. Two dictionaries, one per
    kind of hash (D-13).
    """

    def __init__(self) -> None:
        self.canonical: dict[str, int] = {}
        self.behaviour: dict[str, int] = {}

    def add(self, attempt: int, canonical_hash: str, behaviour_hash: str) -> None:
        """Register an evaluated strategy. An existing entry is never replaced."""
        raise NotImplementedError


class ResearchEvaluator:
    """Evaluates candidates on the research period of one panel.

    Create one per run: it keeps the interpreter's feature cache, so the
    features are computed once however many strategies use them.
    """

    def __init__(
        self,
        panel: PricePanel,
        research: IndexRange,
        costs: CostModel = DEFAULT_COSTS,
        rule: EligibilityRule = PROVISIONAL_RULE,
    ) -> None:
        """`panel` must end exactly where `research` ends, or ValueError is raised."""
        raise NotImplementedError

    @property
    def n_days(self) -> int:
        """The number of rows the evaluator holds: always research.end."""
        raise NotImplementedError

    # What the evaluator was built with, readable but not changeable, so the
    # loop can check that the run's header describes this very evaluation.
    @property
    def n_assets(self) -> int:
        raise NotImplementedError

    @property
    def research(self) -> IndexRange:
        raise NotImplementedError

    @property
    def costs(self) -> CostModel:
        raise NotImplementedError

    @property
    def rule(self) -> EligibilityRule:
        raise NotImplementedError

    def evaluate(self, candidate: object, seen: SeenStrategies) -> Evaluation:
        """Evaluate one candidate. Never raises, whatever `candidate` is.

        `seen` is read, not modified: registering a new strategy is the
        caller's decision.
        """
        raise NotImplementedError
