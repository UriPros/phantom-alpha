"""Trading costs: a fixed number of basis points on everything that is traded.

One basis point (bp) is 0.01%. The cost of a trade is

    (commission_bps + slippage_bps) / 10,000  *  notional traded

charged on purchases and on sales alike. Commission is what the broker
charges; slippage stands for the difference between the price in the data and
the price actually obtained. They are separate fields because they are separate
things, but only their sum matters to the backtest.

The default, 5 bp per unit traded, is deliberately on the cautious side for
large exchange-traded funds (decision D-9).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    commission_bps: float
    slippage_bps: float

    def __post_init__(self) -> None:
        if self.commission_bps < 0.0 or self.slippage_bps < 0.0:
            raise ValueError("costs must not be negative")
        if self.rate >= 1.0:
            raise ValueError("costs of 100% or more per trade make no sense")

    @property
    def rate(self) -> float:
        """Cost as a fraction of the notional traded: 5 bp -> 0.0005."""
        return (self.commission_bps + self.slippage_bps) / 10_000.0


DEFAULT_COSTS = CostModel(commission_bps=0.0, slippage_bps=5.0)
NO_COSTS = CostModel(commission_bps=0.0, slippage_bps=0.0)
