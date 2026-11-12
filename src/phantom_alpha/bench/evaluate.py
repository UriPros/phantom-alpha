"""Evaluate frozen strategies and baselines on one period of a panel.

Used by the validation and holdout stages, which need what the research
evaluator refuses by design: rows after the research period. It lives in the
benchmark layer so that the research loop cannot import it.

A backtest always starts at row 0 of the panel, so a strategy enters the
period holding what it would really be holding (PLAN.md section 5.3). Only the
rows of the period are scored.

Time: the evaluator is built from a panel cut at the end of the period it
scores, and refuses any other panel, exactly as the research evaluator does.
The validation stage therefore never holds a holdout price.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.agents.eligibility import EligibilityRule, ineligible_reasons
from phantom_alpha.bench.selection import PeriodScore
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.interpret import Interpreter
from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.baselines import buy_and_hold, xs_momentum
from phantom_alpha.engine.costs import CostModel
from phantom_alpha.engine.scoring import score

BUY_AND_HOLD = "buy_and_hold"
MOMENTUM = "momentum_12_1"
BASELINES = (BUY_AND_HOLD, MOMENTUM)


@dataclass(frozen=True)
class PeriodResult:
    """One strategy over one period: its metrics, eligibility and daily returns.

    returns   the portfolio's daily returns on the rows of the period, in order
    """

    period: PeriodScore
    returns: NDArray[np.float64]


class PeriodEvaluator:
    """Scores strategies on the rows `rows` of `panel`.

    Create one per panel: it keeps the interpreter's feature cache.
    """

    def __init__(
        self, panel: PricePanel, rows: IndexRange, costs: CostModel, rule: EligibilityRule
    ) -> None:
        """`panel` must end exactly where `rows` ends, or ValueError is raised."""
        if panel.n_days != rows.end:
            raise ValueError(
                f"the panel has {panel.n_days} days and the period ends at row {rows.end}: "
                "the evaluator's panel must end where the period ends (cut it with "
                "data.panel.truncate before handing it over)"
            )
        self._panel = panel
        self._rows = rows
        self._costs = costs
        self._rule = rule
        self._interpreter = Interpreter(panel)

    def _evaluate(self, target_weights: NDArray[np.float64]) -> PeriodResult:
        """Backtest from row 0, score the rows of the period."""
        result = run_backtest(self._panel, target_weights, self._costs)
        metrics = score(result, self._rows)
        reasons = ineligible_reasons(metrics, self._rule)
        # np.array makes a copy, so the result does not keep the whole backtest alive.
        returns = np.array(result.returns[self._rows.start : self._rows.end])
        return PeriodResult(PeriodScore(metrics, reasons), returns)

    def strategy(self, canonical: JsonObject) -> PeriodResult:
        """A strategy of the language, given in canonical form."""
        return self._evaluate(self._interpreter.target_weights(canonical))

    def baseline(self, name: str) -> PeriodResult:
        """One of BASELINES: buy and hold, or 12-1 momentum (engine/baselines.py)."""
        if name == BUY_AND_HOLD:
            return self._evaluate(buy_and_hold(self._panel))
        if name == MOMENTUM:
            return self._evaluate(xs_momentum(self._panel))
        raise ValueError(f"unknown baseline {name!r}; the baselines are {BASELINES}")

    def cash(self) -> PeriodResult:
        """Holding nothing: what a run that selected no strategy does."""
        # A target of zeros on every day is the decision "all cash" (D-40).
        return self._evaluate(np.zeros((self._panel.n_days, self._panel.n_assets)))
