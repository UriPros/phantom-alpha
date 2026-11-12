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

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.bench.selection import PeriodScore
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.costs import CostModel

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
        raise NotImplementedError

    def strategy(self, canonical: JsonObject) -> PeriodResult:
        """A strategy of the language, given in canonical form."""
        raise NotImplementedError

    def baseline(self, name: str) -> PeriodResult:
        """One of BASELINES: buy and hold, or 12-1 momentum (engine/baselines.py)."""
        raise NotImplementedError

    def cash(self) -> PeriodResult:
        """Holding nothing: what a run that selected no strategy does."""
        raise NotImplementedError
