"""Baselines: strategies with no search behind them, to compare everything else with.

Like every strategy, a baseline returns target weights of shape (T, N) whose
row t is the decision after the close of day t. Rows of NaN mean "no trade".
Neither function looks at the calendar or knows which asset is which.

Their parameters are the textbook ones and were not tuned on this data.
"""

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.data.panel import PricePanel
from phantom_alpha.engine.features import feature_ret


def buy_and_hold(panel: PricePanel) -> NDArray[np.float64]:
    """Equal weights in every asset, bought once and never rebalanced.

    The only decision is row 0 (bought at the open of day 1). After that the
    weights drift with prices: what went up becomes a larger part.
    Looks at: nothing but the number of assets.
    """
    target = np.full((panel.n_days, panel.n_assets), np.nan)
    if panel.n_days > 0:
        target[0] = 1.0 / panel.n_assets
    return target


def top_k_equal_weights(scores: NDArray[np.float64], top_k: int) -> NDArray[np.float64]:
    """Weights 1/top_k on the `top_k` highest scores of ONE day, 0 elsewhere.

    An asset with a NaN score cannot be chosen. If fewer than top_k assets
    have a score, the rest stays in cash. Equal scores are broken by position:
    the asset that comes first in the panel wins, so the result never depends
    on how a sorting routine happens to order ties.
    """
    weights = np.zeros(scores.shape[0])
    valid = np.flatnonzero(~np.isnan(scores))  # positions of the assets that have a score
    # A stable sort keeps equal elements in their original order. Sorting the
    # negated scores ascending puts the highest score first.
    order = valid[np.argsort(-scores[valid], kind="stable")]
    weights[order[:top_k]] = 1.0 / top_k
    return weights


def xs_momentum(
    panel: PricePanel, lookback: int = 252, skip: int = 21, top_k: int = 3, every: int = 21
) -> NDArray[np.float64]:
    """Cross-sectional momentum: hold the `top_k` assets with the best past return.

    Score: the return over `lookback` days ending `skip` days ago (the classic
    "12-1 momentum": the last year, leaving out the most recent month).
    On every `every`-th day (day index divisible by `every`) the portfolio is
    rebuilt with equal weights in the top_k assets by score; on other days
    there is no trade. Until the score exists (the first lookback + skip days)
    nothing is bought.
    Looks at: adjusted closes up to day t for the decision in row t.
    """
    if top_k < 1 or top_k > panel.n_assets:
        raise ValueError(f"top_k must be between 1 and {panel.n_assets}, got {top_k}")
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    scores = feature_ret(panel.adj_close, lookback, skip)
    target = np.full((panel.n_days, panel.n_assets), np.nan)
    for t in range(0, panel.n_days, every):  # 0, every, 2 * every, ...
        if not bool(np.isnan(scores[t]).all()):
            target[t] = top_k_equal_weights(scores[t], top_k)
    return target
