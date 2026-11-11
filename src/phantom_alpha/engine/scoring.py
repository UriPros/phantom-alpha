"""Turn a backtest into the eight metrics, for one period.

A backtest always runs from the first day of the panel, so that a strategy
enters every period holding what it would really be holding and with real
history behind its features. Scoring then looks only at the rows of the period
asked for (PLAN.md section 5.3).

Time: scoring a period uses the backtest rows of that period and nothing else.
Which period may be scored at which stage of the protocol is decided by the
caller, not here.
"""

from dataclasses import asdict, dataclass

from phantom_alpha.data.splits import IndexRange
from phantom_alpha.engine.backtest import BacktestResult
from phantom_alpha.metrics import (
    cagr,
    calmar,
    exposure,
    max_drawdown,
    sharpe,
    sortino,
    turnover,
    volatility,
)


@dataclass(frozen=True)
class Score:
    """The eight metrics of one strategy over one period (docs/METRICS.md).

    A NaN means the metric is undefined for that period, for example the
    Sharpe ratio of a portfolio that stayed in cash.
    """

    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    turnover: float
    exposure: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def score(result: BacktestResult, rows: IndexRange) -> Score:
    """Metrics of `result` over the rows [rows.start, rows.end)."""
    n_days = result.returns.shape[0]
    if rows.end > n_days:
        raise ValueError(f"rows end at {rows.end}, the backtest has {n_days} days")
    returns = result.returns[rows.start : rows.end]
    return Score(
        cagr=cagr(returns),
        volatility=volatility(returns),
        sharpe=sharpe(returns),
        sortino=sortino(returns),
        max_drawdown=max_drawdown(returns),
        calmar=calmar(returns),
        turnover=turnover(result.traded[rows.start : rows.end]),
        exposure=exposure(result.held_weights[rows.start : rows.end]),
    )
