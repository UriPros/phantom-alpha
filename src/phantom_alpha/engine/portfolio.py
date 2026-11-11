"""From one score per asset to portfolio weights: the top-k rule.

This is the only portfolio rule in the project. The momentum baseline and
every strategy written in the DSL go through it, so they follow one rule by
construction.

The rule, for one day:
  - The portfolio has `k` slots, each worth 1/k of the portfolio.
  - An asset is eligible if it has a score (not NaN), if that score is above
    `min_score` when one is given, and, for inverse-volatility weighting, if
    its volatility is known and positive.
  - The k eligible assets with the highest scores each take a slot. If fewer
    than k are eligible, the unused slots stay in cash.
  - Ties. If several assets have exactly the same score and there are not
    enough slots for all of them, they SHARE the remaining slots equally. They
    are not ranked by their position in the panel.

Why ties are shared (D-39). The strategy language is not allowed to name an
asset. If ties went to "whichever asset comes first", a strategy with a
constant score would hold the first k assets of the panel: a way of naming
assets through the back door. With shared ties the weights depend on the
scores only, so relabelling or reordering the assets just reorders the weights.
A test permutes the assets and requires exactly that.

Sums across assets use math.fsum, which returns the correctly rounded sum and
therefore the same value in whatever order the assets come.

Time: the weights of day t use the scores (and volatilities) of day t only.
"""

import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

MIN_VOLATILITY = 1e-12  # a volatility at or below this cannot be divided by


def slot_shares(scores: FloatArray, k: int) -> FloatArray:
    """The part of a slot each asset gets: 1.0, a fraction (shared tie), or 0.0.

    `scores` has one value per asset; NaN means "not eligible".
    The shares add up to min(k, number of eligible assets).
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    shares = np.zeros(scores.shape[0])
    eligible = ~np.isnan(scores)
    n_eligible = int(eligible.sum())
    if n_eligible <= k:
        shares[eligible] = 1.0  # everyone eligible gets a full slot (possibly nobody)
        return shares

    # The k-th highest score. Sorting the VALUES says nothing about which
    # asset holds which value, so positions cannot influence the outcome.
    cutoff = np.sort(scores[eligible])[-k]
    above = eligible & (scores > cutoff)
    tied = eligible & (scores == cutoff)
    shares[above] = 1.0
    shares[tied] = (k - int(above.sum())) / int(tied.sum())
    return shares


def top_k_weights(
    scores: FloatArray,
    k: int,
    volatility: FloatArray | None = None,
    min_score: float | None = None,
) -> FloatArray:
    """Portfolio weights for ONE day from that day's scores.

    volatility=None gives equal weighting: every full slot is worth 1/k.
    With a volatility per asset, the invested amount is divided in proportion
    to share / volatility, so calmer assets get more. The amount invested is
    the same in both cases: (sum of shares) / k. The rest is cash.
    """
    usable = np.array(scores, dtype=np.float64)  # a copy: the input is not modified
    if min_score is not None:
        # `~(x > m)` is True for x <= m and also for NaN, which stays NaN anyway.
        usable[~(usable > min_score)] = np.nan
    if volatility is not None:
        usable[~(volatility > MIN_VOLATILITY)] = np.nan

    shares = slot_shares(usable, k)
    if volatility is None:
        return shares / k

    chosen = shares > 0.0
    if not bool(chosen.any()):
        return shares  # all zeros: nothing eligible, everything in cash
    raw = np.zeros(shares.shape[0])
    raw[chosen] = shares[chosen] / volatility[chosen]
    invested = math.fsum(shares.tolist()) / k
    return invested * raw / math.fsum(raw.tolist())


def rebalance_targets(
    scores: FloatArray,
    k: int,
    every: int,
    volatility: FloatArray | None = None,
    min_score: float | None = None,
) -> FloatArray:
    """Target weights (T, N) from a (T, N) matrix of scores.

    A decision is taken on every day whose index is divisible by `every`
    (0, every, 2 * every, ...); the other rows are NaN, meaning "no trade".
    On a decision day with no eligible asset the decision is "all cash" (a row
    of zeros), so a position is never kept without a score to justify it.
    Row t uses scores[t] and volatility[t] only.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be a (days, assets) array, got shape {scores.shape}")
    if volatility is not None and volatility.shape != scores.shape:
        raise ValueError("volatility must have the same shape as scores")
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    target = np.full(scores.shape, np.nan)
    for t in range(0, scores.shape[0], every):
        day_volatility = None if volatility is None else volatility[t]
        target[t] = top_k_weights(scores[t], k, day_volatility, min_score)
    return target
