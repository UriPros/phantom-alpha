"""Point-in-time features.

Every function takes an array of shape (T, N) and returns one of the same
shape. The contract, enforced by tests/engine/test_lookahead.py:

  1. Row t of the output depends only on rows 0..t of the input. Changing any
     later row changes nothing in row t, bit for bit.
  2. Every feature is a RATIO of prices. Multiplying all prices of an asset by
     a constant changes nothing. This matters because adjusted price levels
     are rewritten by later dividends (data/adjust.py); ratios are not.
  3. Rows without enough history are NaN ("warm-up"), never a guess.

How the rolling windows are computed. A window of W days is accumulated with a
plain loop over the W offsets, each step an element-by-element array operation:

    total = 0;  for k in 0..W-1:  total = total + x[t - k]     (for all t at once)

This adds the same numbers in the same order whatever the length of the array,
so a row's value does not change in its last bit when later rows are added.
Library helpers that pick their own summation order do not promise that.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]  # a type alias: a shorter name for a long type


def _check(values: FloatArray, window: int, minimum_window: int = 1) -> tuple[int, int]:
    if values.ndim != 2:
        raise ValueError(f"expected a (days, assets) array, got shape {values.shape}")
    if window < minimum_window:
        raise ValueError(f"window must be at least {minimum_window}, got {window}")
    return values.shape[0], values.shape[1]


def _rolling_sum(values: FloatArray, window: int) -> FloatArray:
    """out[j] = values[j] + values[j + 1] + ... + values[j + window - 1], newest added first.

    The result has T - window + 1 rows; row j is the window ENDING at day j + window - 1.
    """
    n_out = values.shape[0] - window + 1
    newest = window - 1
    total: FloatArray = values[newest : newest + n_out].copy()
    for back in range(1, window):
        total = total + values[newest - back : newest - back + n_out]
    return total


def feature_ret(adj: FloatArray, window: int, skip: int = 0) -> FloatArray:
    """Total return over `window` days, ending `skip` days ago.

        out[t] = adj[t - skip] / adj[t - skip - window] - 1

    `adj` is the adjusted close. With skip = 0 this is the plain trailing
    return; "12-1 momentum" is window = 252, skip = 21.
    Looks at: adjusted closes of days t - skip - window and t - skip.
    NaN for t < window + skip.
    """
    n_days, n_assets = _check(adj, window)
    if skip < 0:
        raise ValueError(f"skip must not be negative, got {skip}")
    out = np.full((n_days, n_assets), np.nan)
    first = window + skip
    if first < n_days:
        newer = adj[window : n_days - skip]  # rows t - skip, for t = first .. T-1
        older = adj[: n_days - first]  # rows t - skip - window
        out[first:] = newer / older - 1.0
    return out


def feature_vol(r_cc: FloatArray, window: int) -> FloatArray:
    """Sample standard deviation of the last `window` daily returns (not annualised).

        out[t] = std(r_cc[t - window + 1], ..., r_cc[t]),  dividing by window - 1

    `r_cc` is the close-to-close return from engine.returns, whose row 0 is NaN.
    Looks at: returns of days t - window + 1 .. t, that is closes t - window .. t.
    NaN for t < window (the window would include the undefined return of day 0).
    """
    n_days, n_assets = _check(r_cc, window, minimum_window=2)
    out = np.full((n_days, n_assets), np.nan)
    if window < n_days:
        returns = r_cc[1:]  # drop the NaN row; row j is the return of day j + 1
        n_out = returns.shape[0] - window + 1
        newest = window - 1
        mean = _rolling_sum(returns, window) / window
        squares = np.zeros((n_out, n_assets))
        for back in range(window):
            deviation = returns[newest - back : newest - back + n_out] - mean
            squares = squares + deviation * deviation
        out[window:] = np.sqrt(squares / (window - 1))
    return out


def feature_sma_ratio(adj: FloatArray, window: int) -> FloatArray:
    """Price relative to its own moving average.

        out[t] = adj[t] / mean(adj[t - window + 1], ..., adj[t]) - 1

    Positive when the price is above its `window`-day average.
    Looks at: adjusted closes of days t - window + 1 .. t.
    NaN for t < window - 1.
    """
    n_days, n_assets = _check(adj, window)
    out = np.full((n_days, n_assets), np.nan)
    if window <= n_days:
        average = _rolling_sum(adj, window) / window
        out[window - 1 :] = adj[window - 1 :] / average - 1.0
    return out


def feature_drawdown(adj: FloatArray, window: int) -> FloatArray:
    """Price relative to its highest close of the last `window` days.

        out[t] = adj[t] / max(adj[t - window + 1], ..., adj[t]) - 1

    Zero at a `window`-day high, negative below it.
    Looks at: adjusted closes of days t - window + 1 .. t.
    NaN for t < window - 1.
    """
    n_days, n_assets = _check(adj, window)
    out = np.full((n_days, n_assets), np.nan)
    if window <= n_days:
        n_out = n_days - window + 1
        newest = window - 1
        highest: FloatArray = adj[newest : newest + n_out].copy()
        for back in range(1, window):
            highest = np.maximum(highest, adj[newest - back : newest - back + n_out])
        out[window - 1 :] = adj[window - 1 :] / highest - 1.0
    return out
