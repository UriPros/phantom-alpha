"""The eligibility limits, checked on scores written by hand.

Every expected message can be read off the score next to it: no backtest is
involved, so nothing here depends on a dataset.
"""

import dataclasses
import math

import pytest

from phantom_alpha.agents.eligibility import (
    ELIGIBILITY_V1,
    EligibilityRule,
    ineligible_reasons,
)
from phantom_alpha.engine.scoring import Score

RULE = EligibilityRule(version="test", max_drawdown=0.30, max_turnover=24.0, min_exposure=0.20)

# A score well inside every limit: 20% drawdown, turnover 6, 90% invested.
GOOD = Score(
    cagr=0.08,
    volatility=0.10,
    sharpe=0.8,
    sortino=1.1,
    max_drawdown=0.20,
    calmar=0.4,
    turnover=6.0,
    exposure=0.9,
)


def changed(**fields: float) -> Score:
    """GOOD with some metrics replaced."""
    return dataclasses.replace(GOOD, **fields)


def test_the_frozen_limits_are_the_ones_oriol_decided() -> None:
    # PLAN.md section 8.2, frozen on 2026-11-13 (D-69): drawdown at most 40%,
    # turnover at most 24, exposure at least 20%. Before the freeze this test
    # pinned the provisional limits, 30 / 24 / 20.
    assert ELIGIBILITY_V1 == EligibilityRule(
        version="1", max_drawdown=0.40, max_turnover=24.0, min_exposure=0.20
    )


def test_a_score_inside_every_limit_is_eligible() -> None:
    assert ineligible_reasons(GOOD, RULE) == ()


def test_a_value_exactly_on_a_limit_is_allowed() -> None:
    on_the_limits = changed(max_drawdown=0.30, turnover=24.0, exposure=0.20)
    assert ineligible_reasons(on_the_limits, RULE) == ()


def test_a_drawdown_above_the_limit() -> None:
    assert ineligible_reasons(changed(max_drawdown=0.371), RULE) == (
        "max drawdown 37.10% is above the limit of 30%",
    )


def test_a_drawdown_just_above_the_limit_is_still_above_it() -> None:
    assert ineligible_reasons(changed(max_drawdown=0.3001), RULE) == (
        "max drawdown 30.01% is above the limit of 30%",
    )


def test_a_turnover_above_the_limit() -> None:
    assert ineligible_reasons(changed(turnover=31.2), RULE) == (
        "turnover 31.20 per year is above the limit of 24",
    )


def test_an_exposure_below_the_minimum() -> None:
    assert ineligible_reasons(changed(exposure=0.12), RULE) == (
        "exposure 12.00% is below the minimum of 20%",
    )


def test_every_broken_limit_is_reported_in_a_fixed_order() -> None:
    bad = changed(exposure=0.05, turnover=40.0, max_drawdown=0.5)
    assert ineligible_reasons(bad, RULE) == (
        "max drawdown 50.00% is above the limit of 30%",
        "turnover 40.00 per year is above the limit of 24",
        "exposure 5.00% is below the minimum of 20%",
    )


@pytest.mark.parametrize(
    "name",
    ["cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "turnover", "exposure"],
)
def test_any_undefined_metric_makes_a_score_ineligible(name: str) -> None:
    # Only the "undefined" message: a limit is not checked on a metric that has no value.
    assert ineligible_reasons(changed(**{name: math.nan}), RULE) == (f"{name} is undefined",)


def test_an_infinite_metric_counts_as_undefined() -> None:
    assert ineligible_reasons(changed(sortino=math.inf), RULE) == ("sortino is undefined",)


def test_a_strategy_that_never_invested() -> None:
    # What the engine reports for a portfolio that stayed in cash: no return,
    # no volatility, so every ratio is undefined; turnover and exposure are 0.
    cash = Score(
        cagr=0.0,
        volatility=0.0,
        sharpe=math.nan,
        sortino=math.nan,
        max_drawdown=0.0,
        calmar=math.nan,
        turnover=0.0,
        exposure=0.0,
    )
    assert ineligible_reasons(cash, RULE) == (
        "sharpe is undefined",
        "sortino is undefined",
        "calmar is undefined",
        "exposure 0.00% is below the minimum of 20%",
    )


def test_the_limits_in_the_messages_come_from_the_rule() -> None:
    strict = EligibilityRule(version="s", max_drawdown=0.125, max_turnover=2.5, min_exposure=0.95)
    assert ineligible_reasons(GOOD, strict) == (
        "max drawdown 20.00% is above the limit of 12.5%",
        "turnover 6.00 per year is above the limit of 2.5",
        "exposure 90.00% is below the minimum of 95%",
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"max_drawdown": 0.0},
        {"max_drawdown": 1.5},
        {"max_turnover": 0.0},
        {"max_turnover": -1.0},
        {"min_exposure": -0.1},
        {"min_exposure": 1.1},
        {"max_drawdown": math.nan},
    ],
)
def test_a_rule_with_a_senseless_limit_cannot_be_created(fields: dict[str, float]) -> None:
    values = {"max_drawdown": 0.3, "max_turnover": 24.0, "min_exposure": 0.2, **fields}
    with pytest.raises(ValueError, match="must be"):
        EligibilityRule(version="x", **values)
