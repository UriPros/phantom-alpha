"""The backtester: the only place where a decision becomes a trade.

Input: a matrix of target weights, shape (T, N). Row t is the decision made
AFTER THE CLOSE of day t: the fraction of the portfolio wanted in each asset.
Whatever is not allocated is cash, which earns nothing. A row of NaN means "no
decision today": the portfolio is left alone and simply drifts with prices.

What happens on day t, for t = 1 .. T-1 (weights are fractions of the
portfolio value at the previous close):

  1. Overnight. Yesterday's holdings move from the close of t-1 to the open of
     t (returns.overnight[t]). The portfolio is now worth `value`.
  2. Trade at the open, if row t-1 of the targets holds a decision.
       traded = sum over assets of |target weight - weight held at the open|
       cost   = cost rate * traded
     The cost is paid, and the portfolio then holds exactly the target
     weights of what is left. Moving money in or out of cash is free; buying
     and selling assets is what costs.
  3. Intraday. The holdings move from the open to the close of t
     (returns.intraday[t]).
  4. The day's return is the portfolio value at the close of t over the value
     at the close of t-1, minus 1.

Day 0 is the starting point: the portfolio is all cash, nothing can have been
decided yet, and its return is 0. The decision in the last row is never
executed, because there is no following day.

Why the decision of day t-1 and not of day t: the decision is made after the
close, when the market is shut. The first price at which anything can be done
is the next open. Using row t here would be trading on a close that had not
happened yet when the order had to be placed.

Units. `traded[t]` is the notional bought plus the notional sold on day t, as a
fraction of the portfolio value at that open: 1.0 for investing all the cash,
2.0 for selling everything and buying something else. `costs[t]` is the cost
paid, as a fraction of the same value.

Approximation, stated: the amount traded is measured before the cost is taken
out. The exact trade is smaller by a factor of about (1 - cost), a relative
error of the order of the cost rate itself (0.05% of an already small number).

Time: row t of every output uses target rows up to t-1 and prices up to day t.
Tests replace everything later with garbage and require identical results.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.data.panel import PricePanel
from phantom_alpha.engine.costs import CostModel
from phantom_alpha.engine.returns import compute_returns

# Rounding slack when checking that weights are long-only and sum to at most 1.
WEIGHT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class BacktestResult:
    """Everything a backtest produces. Row t describes trading day t.

    returns       (T,)    portfolio return from the close of t-1 to the close of t
    held_weights  (T, N)  fraction of the portfolio in each asset at the close of t
    traded        (T,)    notional bought plus sold at the open of t, per unit of portfolio
    costs         (T,)    cost paid at the open of t, per unit of portfolio
    """

    returns: NDArray[np.float64]
    held_weights: NDArray[np.float64]
    traded: NDArray[np.float64]
    costs: NDArray[np.float64]


def check_target_weights(target_weights: NDArray[np.float64], n_days: int, n_assets: int) -> None:
    """Raise ValueError unless every row is a valid long-only decision or all NaN."""
    if target_weights.shape != (n_days, n_assets):
        raise ValueError(
            f"target weights must have shape ({n_days}, {n_assets}), got {target_weights.shape}"
        )
    missing = np.isnan(target_weights)
    no_decision = missing.all(axis=1)  # one boolean per row
    if bool((missing.any(axis=1) & ~no_decision).any()):
        raise ValueError("a row of target weights is partly NaN; it must be all NaN or all numbers")
    decided = target_weights[~no_decision]  # boolean indexing keeps the rows where it is True
    if not bool(np.all(np.isfinite(decided))):
        raise ValueError("target weights contain infinity")
    if bool((decided < -WEIGHT_TOLERANCE).any()):
        raise ValueError("target weights must not be negative (long-only)")
    if bool((decided.sum(axis=1) > 1.0 + WEIGHT_TOLERANCE).any()):
        raise ValueError("target weights must sum to at most 1 (no leverage)")


def run_backtest(
    panel: PricePanel, target_weights: NDArray[np.float64], costs: CostModel
) -> BacktestResult:
    """Simulate holding `target_weights` on `panel`. See the module docstring.

    target_weights[t] is the decision after the close of day t, executed at
    the open of day t + 1. Deterministic: same inputs, same outputs.
    """
    n_days, n_assets = panel.n_days, panel.n_assets
    check_target_weights(target_weights, n_days, n_assets)
    parts = compute_returns(panel)
    rate = costs.rate

    returns = np.zeros(n_days)
    held_weights = np.zeros((n_days, n_assets))
    traded = np.zeros(n_days)
    cost_paid = np.zeros(n_days)

    weights = np.zeros(n_assets)  # holdings at the previous close; all cash at the start
    for t in range(1, n_days):
        # 1. Overnight: from the close of t-1 (portfolio value 1) to the open of t.
        cash = 1.0 - float(np.sum(weights))
        assets = weights * (1.0 + parts.overnight[t])
        value = cash + float(np.sum(assets))

        # 2. Trade at the open on the decision made after the close of t-1.
        decision = target_weights[t - 1]
        if not np.isnan(decision[0]):  # rows are all NaN or all numbers (checked above)
            held_at_open = assets / value
            traded[t] = float(np.sum(np.abs(decision - held_at_open)))
            cost_paid[t] = rate * traded[t]
            value = value * (1.0 - cost_paid[t])
            assets = decision * value
            cash = value * (1.0 - float(np.sum(decision)))

        # 3. Intraday: from the open to the close of t.
        assets = assets * (1.0 + parts.intraday[t])
        value = cash + float(np.sum(assets))

        # 4. `value` is the close of t per unit of value at the close of t-1.
        returns[t] = value - 1.0
        weights = assets / value
        held_weights[t] = weights

    for array in (returns, held_weights, traded, cost_paid):
        array.flags.writeable = False
    return BacktestResult(
        returns=returns, held_weights=held_weights, traded=traded, costs=cost_paid
    )
