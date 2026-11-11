"""Metrics computed from a series of portfolio returns.

The bodies are Oriol's to write (CLAUDE.md, rule 6). The shared conventions are
in conventions.py; each docstring below adds only what is specific to its
function. The tests are in tests/metrics/, one file per function.

About the type hint `NDArray[np.float64]`: it reads "a numpy array whose
elements are 64-bit floats", the same `double` as in C and Java. Type hints are
not enforced when the program runs; `uv run mypy` checks them, like a compiler
would.
"""

import numpy as np
from numpy.typing import NDArray


def cagr(returns: NDArray[np.float64], periods_per_year: int = 252) -> float:
    """Compound annual growth rate: the constant yearly return that would have
    produced the same final wealth.

    Definition
        growth = (1 + r_1) * (1 + r_2) * ... * (1 + r_n)      final wealth per 1 invested
        years  = n / periods_per_year
        cagr   = growth ** (1 / years) - 1

    Returns compound: they multiply, they do not add. +100% followed by -50%
    leaves you where you started, so the CAGR is 0, although the average of the
    two returns is +25%.

    Worked example
        returns = [0.10, 0.10], periods_per_year = 2   (two half-years = 1 year)
        growth = 1.10 * 1.10 = 1.21, years = 2 / 2 = 1
        cagr = 1.21 ** (1 / 1) - 1 = 0.21

    Undefined (returns NaN)
        n == 0: there is no period to measure.

    Special case that is defined
        A return of exactly -1 makes growth 0, so cagr is -1.0 (everything lost).
    """
    raise NotImplementedError("cagr: to be implemented by Oriol")


def volatility(returns: NDArray[np.float64], periods_per_year: int = 252) -> float:
    """Annualised volatility: how much the returns scatter around their mean.

    Definition
        mean = (r_1 + ... + r_n) / n
        std  = sqrt( ((r_1 - mean)**2 + ... + (r_n - mean)**2) / (n - 1) )
        volatility = std * sqrt(periods_per_year)

    The division by n - 1 (not n) is the sample standard deviation. The square
    root of periods_per_year comes from variances of independent periods
    adding up: a year has periods_per_year times the variance of one period,
    so sqrt(periods_per_year) times the standard deviation.

    Worked example
        returns = [0.00, 0.02, 0.04], periods_per_year = 4
        mean = 0.02; deviations = -0.02, 0, +0.02; squares sum to 0.0008
        std = sqrt(0.0008 / 2) = sqrt(0.0004) = 0.02
        volatility = 0.02 * sqrt(4) = 0.04

    Undefined (returns NaN)
        n < 2: a spread needs at least two observations.

    Special case that is defined
        Constant returns have volatility 0.0 (possibly a tiny number such as
        1e-17 because of floating point; that is acceptable here).
    """
    raise NotImplementedError("volatility: to be implemented by Oriol")


def sharpe(
    returns: NDArray[np.float64],
    risk_free_per_period: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualised Sharpe ratio: average excess return per unit of volatility.

    Definition
        excess_i = r_i - risk_free_per_period
        sharpe   = mean(excess) / std(excess) * sqrt(periods_per_year)
    with the same sample standard deviation (n - 1) as in `volatility`.

    `risk_free_per_period` is the return of a risk-free investment over ONE
    period (one day here), not per year. The project uses 0.0 (decision D-8).

    Worked example
        returns = [0.00, 0.02, 0.04], risk_free_per_period = 0.01,
        periods_per_year = 4
        excess = [-0.01, 0.01, 0.03]; mean = 0.01; std = 0.02 (see volatility)
        sharpe = 0.01 / 0.02 * sqrt(4) = 1.0

    Undefined (returns NaN)
        n < 2;
        std(excess) <= ZERO_TOLERANCE (see conventions.py): returns that never
        vary have no risk to divide by. This includes a portfolio that sits in
        cash and returns exactly 0 every day.
    """
    raise NotImplementedError("sharpe: to be implemented by Oriol")


def sortino(
    returns: NDArray[np.float64],
    target_per_period: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualised Sortino ratio: like Sharpe, but only returns below a target
    count as risk. Gains above the target are not penalised.

    Definition
        excess_i   = r_i - target_per_period
        shortfall_i = min(excess_i, 0)            0 for every period at or above the target
        downside   = sqrt( (shortfall_1**2 + ... + shortfall_n**2) / n )
        sortino    = mean(excess) / downside * sqrt(periods_per_year)

    Two details that differ from `volatility`, both part of the definition:
        - the sum is divided by n, the number of ALL periods, not by the number
          of losing periods and not by n - 1;
        - shortfalls are measured from the target, not from the mean.

    Worked example
        returns = [0.03, -0.02, 0.01, 0.02], target_per_period = 0,
        periods_per_year = 4
        mean(excess) = 0.04 / 4 = 0.01
        shortfalls = [0, -0.02, 0, 0]; squares sum to 0.0004
        downside = sqrt(0.0004 / 4) = sqrt(0.0001) = 0.01
        sortino = 0.01 / 0.01 * sqrt(4) = 2.0

    Undefined (returns NaN)
        n < 2;
        downside <= ZERO_TOLERANCE: no period fell below the target, so there
        is no downside risk to divide by.
    """
    raise NotImplementedError("sortino: to be implemented by Oriol")


def max_drawdown(returns: NDArray[np.float64]) -> float:
    """Maximum drawdown: the largest loss from a peak in wealth to a later low,
    as a positive fraction. 0.25 means that at the worst moment the portfolio
    was 25% below its previous high.

    Definition
        wealth_0 = 1                                   before the first period
        wealth_t = wealth_(t-1) * (1 + r_t)            for t = 1 .. n
        peak_t   = max(wealth_0, wealth_1, ..., wealth_t)
        drawdown_t = 1 - wealth_t / peak_t
        max_drawdown = the largest drawdown_t over t = 1 .. n

    The starting wealth of 1 counts as a peak, so a loss on the very first
    period is a drawdown. A drawdown can build up over several periods.

    Worked example
        returns = [0.10, -0.20, 0.05, -0.10, 0.30]
        wealth  = 1.10, 0.88, 0.924, 0.8316, 1.08108
        the peak stays at 1.10 throughout; the lowest wealth after it is 0.8316
        max_drawdown = 1 - 0.8316 / 1.10 = 0.244

    Undefined (returns NaN)
        n == 0.

    Special cases that are defined
        Wealth that never falls below an earlier level: 0.0.
        A return of exactly -1 (everything lost): 1.0.
    """
    raise NotImplementedError("max_drawdown: to be implemented by Oriol")


def calmar(returns: NDArray[np.float64], periods_per_year: int = 252) -> float:
    """Calmar ratio: annual growth earned per unit of worst loss suffered.

    Definition
        calmar = cagr(returns, periods_per_year) / max_drawdown(returns)

    Worked example
        returns = [-0.20, 0.50], periods_per_year = 2   (one year)
        wealth = 0.80, 1.20
        cagr = 1.20 - 1 = 0.20; max_drawdown = 1 - 0.80 / 1 = 0.20
        calmar = 0.20 / 0.20 = 1.0

    Undefined (returns NaN)
        n == 0;
        max_drawdown <= ZERO_TOLERANCE: with no drawdown there is nothing to
        divide by.
    """
    raise NotImplementedError("calmar: to be implemented by Oriol")
