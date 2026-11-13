"""The eligibility limits: which strategies count as acceptable at all.

A strategy is eligible on a period if, over that period (PLAN.md section 8.2):

    its maximum drawdown is at most `max_drawdown`,
    its turnover is at most `max_turnover` per year,
    its mean exposure is at least `min_exposure`,
    and all eight metrics are defined (none is NaN).

Turnover is in the engine's unit (D-34): purchases plus sales per year as a
multiple of the portfolio value, so 24 is replacing the whole portfolio once a
month.

Why this lives in the agents layer and not with the rest of the selection rule
(decision D-45): the limits are part of the task. Every searching system is
told them, the research loop reports for every attempt whether it meets them,
and the log records it. The benchmark layer later applies the very same rule
object to the validation period.

The limits are FROZEN as version 1 (Oriol, 2026-11-13, decision D-69):
drawdown 40%, turnover 24, exposure 20%. Until then they were provisional
(30 / 24 / 20). The drawdown limit was raised because the passive baseline
itself lost 37.1% in the research period of the real data: a limit that buy
and hold fails would select for having avoided one crisis, not for prudence.
The decision used research-period information only, and no search had been
run on the real data. A change from here on is a new version and a new
experiment.

Time: a pure function of metrics that were already computed.
"""

import math
from dataclasses import dataclass

from phantom_alpha.engine.scoring import Score


@dataclass(frozen=True)
class EligibilityRule:
    version: str
    max_drawdown: float  # a fraction: 0.30 is a fall of 30% from a peak
    max_turnover: float  # per year, in multiples of the portfolio value
    min_exposure: float  # a fraction: 0.20 is 20% invested on average

    def __post_init__(self) -> None:
        if not 0.0 < self.max_drawdown <= 1.0:
            raise ValueError("max_drawdown must be in (0, 1]")
        if not self.max_turnover > 0.0:
            raise ValueError("max_turnover must be positive")
        if not 0.0 <= self.min_exposure <= 1.0:
            raise ValueError("min_exposure must be in [0, 1]")


ELIGIBILITY_V1 = EligibilityRule(
    version="1", max_drawdown=0.40, max_turnover=24.0, min_exposure=0.20
)


def ineligible_reasons(score: Score, rule: EligibilityRule) -> tuple[str, ...]:
    """Why `score` breaks `rule`, one message per reason; () means eligible.

    Order: first every undefined metric, in the order of the Score fields,
    then drawdown, turnover, exposure. A limit is only checked on a metric
    that is defined. A value exactly on a limit is allowed.

    The messages are shown to the agents, so they state the value and the
    limit:
        "sharpe is undefined"
        "max drawdown 37.10% is above the limit of 30%"
        "turnover 31.20 per year is above the limit of 24"
        "exposure 12.00% is below the minimum of 20%"
    """
    reasons = []
    # as_dict() lists the metrics in the order of the Score fields.
    for name, value in score.as_dict().items():
        if not math.isfinite(value):
            reasons.append(f"{name} is undefined")

    drawdown, turnover, exposure = score.max_drawdown, score.turnover, score.exposure
    if math.isfinite(drawdown) and drawdown > rule.max_drawdown:
        reasons.append(
            f"max drawdown {drawdown:.2%} is above the limit of {percent(rule.max_drawdown)}"
        )
    if math.isfinite(turnover) and turnover > rule.max_turnover:
        reasons.append(
            f"turnover {turnover:.2f} per year is above the limit of {rule.max_turnover:g}"
        )
    if math.isfinite(exposure) and exposure < rule.min_exposure:
        reasons.append(
            f"exposure {exposure:.2%} is below the minimum of {percent(rule.min_exposure)}"
        )
    return tuple(reasons)


def percent(fraction: float) -> str:
    """A limit as text: 0.3 -> "30%", 0.125 -> "12.5%". Also used by the prompts.

    The format code "g" drops trailing zeros and rounds to six significant
    digits, which also hides that 100 * 0.3 is 30.000000000000004 in binary.
    """
    return f"{100.0 * fraction:g}%"
