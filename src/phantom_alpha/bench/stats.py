"""The statistics of the report (PLAN.md section 8.5). Pure functions on numbers.

Two kinds of uncertainty are kept apart, and each has its own tool here:

    across market periods   "would this strategy have looked as good over
                            other days?" Answered by resampling DAYS: the
                            stationary block bootstrap (stationary_indices).
    across seeds            "would this system select as good a strategy on
                            another run?" Answered by resampling SEEDS
                            (resampled_means).

Why blocks. Daily returns are not independent: volatility clusters, and a
strategy holds positions for weeks. Resampling single days would destroy that
dependence and give intervals that are too narrow. The stationary bootstrap
(Politis and Romano, 1994) copies runs of consecutive days whose length is
random with a chosen mean, and wraps around from the last day to the first.

Why "paired". To compare two strategies the SAME resampled days are used for
both (one index matrix, applied to both return series), so what the days had
in common cancels in the difference. The caller does that by passing the same
index matrix; nothing here draws days for one side only.

Intervals are percentile intervals: the quantiles of the resampled estimates.

Randomness: every function that draws takes a seed and creates its own
generator; the same seed gives the same numbers. Only uniform random numbers
are drawn (a block ends with probability 1 / mean_block, decided by comparing
a uniform number with it), in the spirit of D-31.

Time: these functions are handed returns that were computed elsewhere. They
hold no prices and decide nothing about which period may be looked at.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.metrics.conventions import ZERO_TOLERANCE

TRADING_DAYS = 252


def quantile(values: Sequence[float], q: float) -> float:
    """The q-quantile of `values`, interpolating linearly between neighbours.

    Definition (the usual one; numpy's default): sort the n values as
    s[0] <= ... <= s[n-1]; the position is h = q * (n - 1); with i = floor(h)
        quantile = s[i] + (h - i) * (s[i+1] - s[i])        (s[i] if h is whole)

    Worked example
        values = [4, 1, 3, 2], q = 0.25: sorted [1, 2, 3, 4], h = 0.75,
        quantile = 1 + 0.75 * (2 - 1) = 1.75.
        q = 0.5 gives 2.5 (the median), q = 0 the minimum, q = 1 the maximum.

    ValueError if `values` is empty, contains a NaN, or q is outside [0, 1]:
    an interval is never computed from a number that is not there.
    """
    if not 0.0 <= q <= 1.0:  # also False for NaN, which compares False with everything
        raise ValueError(f"q must be between 0 and 1, got {q}")
    ordered = sorted(values)  # a new list; the input is left as it was
    if not ordered:
        raise ValueError("a quantile of no values is undefined")
    if any(math.isnan(value) for value in ordered):
        raise ValueError("a quantile of values that contain a NaN is undefined")
    position = q * (len(ordered) - 1)
    below = math.floor(position)
    if below == len(ordered) - 1:  # q = 1: there is no neighbour above
        return float(ordered[below])
    share = position - below
    return float(ordered[below] + share * (ordered[below + 1] - ordered[below]))


def percentile_interval(estimates: Sequence[float], confidence: float) -> tuple[float, float]:
    """The central `confidence` share of `estimates`: (low, high).

    low  = quantile(estimates, (1 - confidence) / 2)
    high = quantile(estimates, (1 + confidence) / 2)

    Worked example
        estimates = 0, 1, ..., 100 (101 values), confidence = 0.90:
        low = quantile at 0.05 = 5, high = quantile at 0.95 = 95.

    ValueError if confidence is not strictly between 0 and 1, and for the
    reasons `quantile` gives.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")
    outside = (1.0 - confidence) / 2.0
    return quantile(estimates, outside), quantile(estimates, 1.0 - outside)


def average_ranks(values: Sequence[float]) -> list[float]:
    """The rank of each value, 1 for the smallest; equal values share the mean
    of the ranks they occupy.

    Worked example
        [10, 30, 20, 30] -> [1, 3.5, 2, 3.5]   (the two 30s occupy ranks 3 and 4)

    ValueError if a value is NaN.
    """
    if any(math.isnan(value) for value in values):
        raise ValueError("a NaN has no rank")
    # The positions of the values, smallest value first.
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        # [start, end) is a group of equal values. It occupies the ranks
        # start + 1 .. end, whose mean is (start + 1 + end) / 2.
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for position in range(start, end):
            ranks[order[position]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rank correlation: the ordinary (Pearson) correlation of the
    average ranks of x and of y. +1 if y always rises with x, -1 if it always
    falls, about 0 if the order of one says nothing about the order of the other.

    Used for: research Sharpe against validation Sharpe across the candidates
    of a run. Ranks, not values, because one extreme Sharpe ratio should not
    decide the answer.

    Worked example
        x = [1, 2, 3, 4], y = [10, 20, 40, 30]: ranks [1, 2, 3, 4] and
        [1, 2, 4, 3]; the rank differences are 0, 0, -1, 1, and without ties
        rho = 1 - 6 * sum(d^2) / (n (n^2 - 1)) = 1 - 6 * 2 / 60 = 0.8.

    NaN if there are fewer than 3 pairs, or if x or y has no spread (all
    values equal): a correlation is undefined there. ValueError if the
    lengths differ or a value is NaN.
    """
    if len(x) != len(y):
        raise ValueError(f"x has {len(x)} values and y has {len(y)}")
    ranks_x, ranks_y = average_ranks(x), average_ranks(y)  # raises on a NaN
    n = len(ranks_x)
    if n < 3:
        return math.nan
    # Ranks 1..n always have the mean (n + 1) / 2, ties or not.
    mean = (n + 1) / 2.0
    products = sum((a - mean) * (b - mean) for a, b in zip(ranks_x, ranks_y, strict=True))
    squares_x = sum((a - mean) ** 2 for a in ranks_x)
    squares_y = sum((b - mean) ** 2 for b in ranks_y)
    if squares_x == 0.0 or squares_y == 0.0:  # all values equal: every rank is the mean
        return math.nan
    return products / math.sqrt(squares_x * squares_y)


def binomial_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """The exact (Clopper-Pearson) confidence interval for a rate: (low, high).

    Used for the rates of the control run: with 8 seeds a rate is a count out
    of 8, and the interval says how little that pins down.

    Definition, with a = (1 - confidence) / 2 and X binomial(trials, p):
        low  = 0 if successes = 0,      else the p with P(X >= successes) = a
        high = 1 if successes = trials, else the p with P(X <= successes) = a
    Both are found by bisection on p.

    Worked examples (confidence 0.95, a = 0.025)
        0 of 8:  low = 0;  high solves (1 - p)^8 = 0.025: p = 1 - 0.025^(1/8) = 0.369417
        8 of 8:  high = 1; low solves p^8 = 0.025:        p = 0.025^(1/8)     = 0.630583
        1 of 2:  low solves 1 - (1 - p)^2 = 0.025: p = 1 - sqrt(0.975) = 0.012579
                 high solves 1 - p^2 = 0.025:      p = sqrt(0.975)     = 0.987421

    ValueError if trials < 1, successes is not in 0..trials, or confidence is
    not strictly between 0 and 1.
    """
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError(f"{successes} successes in {trials} trials is not a possible count")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")
    tail = (1.0 - confidence) / 2.0

    def at_least(count: int, p: float) -> float:
        """P(X >= count) for X binomial(trials, p)."""
        return sum(
            math.comb(trials, k) * p**k * (1.0 - p) ** (trials - k)
            for k in range(count, trials + 1)
        )

    def solve(count: int, target: float) -> float:
        """The p at which P(X >= count) = target. That probability rises with p."""
        low, high = 0.0, 1.0
        for _ in range(100):  # each step halves the bracket: far below 1e-15 after 100
            middle = (low + high) / 2.0
            if at_least(count, middle) < target:
                low = middle
            else:
                high = middle
        return (low + high) / 2.0

    # P(X <= successes) = tail is the same as P(X >= successes + 1) = 1 - tail.
    lower = 0.0 if successes == 0 else solve(successes, tail)
    upper = 1.0 if successes == trials else solve(successes + 1, 1.0 - tail)
    return lower, upper


def sharpe_rows(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    """The annualised Sharpe ratio of every row of a (rows, days) array.

    Row by row this is exactly metrics.sharpe(row) with a risk-free rate of 0
    and 252 periods a year: mean / sample standard deviation * sqrt(252), and
    NaN where metrics.sharpe is undefined (fewer than 2 days, a standard
    deviation at or below ZERO_TOLERANCE, a NaN in the row). It exists because
    a bootstrap needs thousands of Sharpe ratios and one call per row is slow;
    a test compares it with metrics.sharpe row by row.

    ValueError if `returns` is not 2-dimensional.
    """
    if returns.ndim != 2:
        raise ValueError(f"returns must be a (rows, days) array, got shape {returns.shape}")
    rows, days = returns.shape
    result = np.full(rows, np.nan)
    if days < 2:
        return result
    mean = returns.mean(axis=1)  # axis=1: along the days, one value per row
    deviation = returns.std(axis=1, ddof=1)  # sample standard deviation, as in the metric
    # A row with a NaN has a NaN deviation, and NaN > anything is False: it stays NaN.
    defined = deviation > ZERO_TOLERANCE
    result[defined] = mean[defined] / deviation[defined] * math.sqrt(TRADING_DAYS)
    return result


def stationary_indices(
    n_days: int, n_resamples: int, mean_block: float, seed: int
) -> NDArray[np.int64]:
    """Day numbers for a stationary block bootstrap: an array (n_resamples, n_days)
    of integers in 0 .. n_days - 1. Row b says which original day stands at
    each position of resample b.

    Each row is built position by position:
        position 0     a day drawn uniformly from 0 .. n_days - 1;
        position t > 0 with probability 1 / mean_block a new block starts: a
                       day drawn uniformly; otherwise the day after the one at
                       position t - 1, and the day after the last is day 0.
    Block lengths are therefore geometric with mean `mean_block`. With
    mean_block = 1 every position is an independent uniform draw, which is the
    plain bootstrap.

    To resample a return series r of n_days days: r[indices] has one resample
    per row. Using the same indices for two series is the paired bootstrap.

    The same arguments give the same array. ValueError if n_days < 1,
    n_resamples < 1 or mean_block < 1.
    """
    if n_days < 1 or n_resamples < 1:
        raise ValueError("n_days and n_resamples must be at least 1")
    if not mean_block >= 1.0:  # written this way so that NaN is refused too
        raise ValueError(f"mean_block must be at least 1 day, got {mean_block}")
    rng = np.random.default_rng(seed)  # a generator of its own; no global state
    shape = (n_resamples, n_days)
    # Where a new block starts: with probability 1 / mean_block, and always at position 0.
    starts_here = rng.random(shape) < 1.0 / mean_block
    starts_here[:, 0] = True
    # The day a block would start on, for every position (used only where one starts).
    # floor(u * n) for a uniform u in [0, 1) is a uniform whole number in 0 .. n - 1.
    first_day = np.floor(rng.random(shape) * n_days).astype(np.int64)

    # For every position, the position at which its block started: the running
    # maximum of "this position if a block starts here, else 0" along the row.
    position = np.arange(n_days, dtype=np.int64)
    block_start = np.maximum.accumulate(np.where(starts_here, position, 0), axis=1)
    # The day at a position is the block's first day plus how far into the
    # block the position is, wrapping from the last day to day 0.
    day_of_block = np.take_along_axis(first_day, block_start, axis=1)
    indices: NDArray[np.int64] = (day_of_block + (position - block_start)) % n_days
    return indices


def resampled_means(values: Sequence[float], n_resamples: int, seed: int) -> NDArray[np.float64]:
    """The plain bootstrap of a mean over a handful of items (seeds).

    Returns n_resamples numbers. Each is the mean of len(values) values drawn
    from `values` uniformly with replacement.

    With 8 seeds this is coarse, and it is conditional on the one market
    history all seeds share: it says how repeatable a system is, not how it
    would do in another decade (PLAN.md section 8.5).

    The same arguments give the same array. ValueError if `values` is empty or
    contains a NaN, or n_resamples < 1.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0 or n_resamples < 1:
        raise ValueError("there must be at least one value and one resample")
    if np.isnan(data).any():
        raise ValueError("a mean over values that contain a NaN is undefined")
    rng = np.random.default_rng(seed)
    picks = np.floor(rng.random((n_resamples, data.size)) * data.size).astype(np.int64)
    means: NDArray[np.float64] = data[picks].mean(axis=1)
    return means
