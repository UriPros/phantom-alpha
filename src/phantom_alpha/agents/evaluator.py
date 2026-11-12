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

from phantom_alpha.agents.eligibility import PROVISIONAL_RULE, EligibilityRule, ineligible_reasons
from phantom_alpha.agents.types import (
    DUPLICATE_BEHAVIOUR,
    DUPLICATE_CANONICAL,
    EVAL_ERROR,
    INVALID_STRATEGY,
    OK,
)
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.canonical import canonical_hash, canonicalize
from phantom_alpha.dsl.interpret import Interpreter, behaviour_hash
from phantom_alpha.dsl.validate import JsonObject, validate
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.costs import DEFAULT_COSTS, CostModel
from phantom_alpha.engine.scoring import Score, score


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
        # setdefault stores the value only if the key is not there yet.
        self.canonical.setdefault(canonical_hash, attempt)
        self.behaviour.setdefault(behaviour_hash, attempt)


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
        if panel.n_days != research.end:
            raise ValueError(
                f"the panel has {panel.n_days} days and the research period ends at row "
                f"{research.end}: the evaluator's panel must end where the research period "
                "ends (cut it with data.panel.truncate before handing it over)"
            )
        self._panel = panel
        self._research = research
        self._costs = costs
        self._rule = rule
        self._interpreter = Interpreter(panel)

    @property
    def n_days(self) -> int:
        """The number of rows the evaluator holds: always research.end."""
        return self._panel.n_days

    # What the evaluator was built with, readable but not changeable, so the
    # loop can check that the run's header describes this very evaluation.
    @property
    def n_assets(self) -> int:
        return self._panel.n_assets

    @property
    def research(self) -> IndexRange:
        return self._research

    @property
    def costs(self) -> CostModel:
        return self._costs

    @property
    def rule(self) -> EligibilityRule:
        return self._rule

    def evaluate(self, candidate: object, seen: SeenStrategies) -> Evaluation:
        """Evaluate one candidate. Never raises, whatever `candidate` is.

        `seen` is read, not modified: registering a new strategy is the
        caller's decision.
        """
        errors = validate(candidate)  # never raises; [] means a valid strategy
        if errors:
            return Evaluation(INVALID_STRATEGY, tuple(errors), None, None, None, None, None, ())
        assert isinstance(candidate, dict)  # what "valid" implies; tells mypy the type
        canonical = canonicalize(candidate)
        c_hash = canonical_hash(candidate)

        if c_hash in seen.canonical:
            first = seen.canonical[c_hash]
            return Evaluation(DUPLICATE_CANONICAL, (), canonical, c_hash, None, first, None, ())

        b_hash: str | None = None
        try:
            weights = self._interpreter.target_weights(canonical)
            # From row 0, not from the first scored row: a position held on
            # the first scored day was decided earlier (D-43).
            b_hash = behaviour_hash(weights, 0, self._research.end)
            if b_hash in seen.behaviour:
                first = seen.behaviour[b_hash]
                return Evaluation(
                    DUPLICATE_BEHAVIOUR, (), canonical, c_hash, b_hash, first, None, ()
                )
            result = run_backtest(self._panel, weights, self._costs)
            metrics = score(result, self._research)
        except Exception as error:
            # A valid strategy should never get here (10,000 sampled strategies
            # evaluate cleanly in the DSL tests). If one does, the run goes on,
            # and the attempt is logged with the error so that it is counted
            # and can be investigated. Exception does not include Ctrl-C.
            message = f"{type(error).__name__}: {error}"
            return Evaluation(EVAL_ERROR, (message,), canonical, c_hash, b_hash, None, None, ())

        reasons = ineligible_reasons(metrics, self._rule)
        return Evaluation(OK, (), canonical, c_hash, b_hash, None, metrics, reasons)
