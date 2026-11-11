"""Derive the dividend-adjusted close from raw closes and cash dividends (D-30).

Why not use the vendor's adjusted close directly: measured on 2026-11-11, two
downloads of the same history a few minutes apart returned identical raw
prices and dividends, but adjusted closes that differed in three cells out of
four, by about one part in a million (the vendor computes them in single
precision). Deriving the column here, in double precision and in a fixed order,
makes the dataset depend only on raw prices and dividends. The vendor's column
is kept in the snapshot as `vendor_adj_close` and compared with ours.

The method is the standard back-adjustment. A dividend D paid on day t (the
ex-dividend day) lowers every EARLIER adjusted price by the fraction of the
previous close that was paid out:

    factor[last day] = 1
    factor[t - 1]    = factor[t] * (1 - D[t] / close[t - 1])
    adj_close[t]     = close[t] * factor[t]

so the adjusted return of an ex-dividend day is close[t] / (close[t-1] - D[t]) - 1:
the shareholder is treated as having reinvested the dividend, with no tax.

Time, and why this needs care: factor[t] depends on dividends paid AFTER day t.
An adjusted price LEVEL is therefore not something anyone could have known on
day t. Ratios of adjusted prices inside a past window are safe, because the
later dividends cancel out of them. That is why every feature in the engine is
a ratio of prices (PLAN.md section 5.5), and a test enforces it.
"""

import numpy as np
from numpy.typing import NDArray


def total_return_close(
    close: NDArray[np.float64], dividend: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Adjusted close of ONE asset, oldest day first.

    close[t]     raw close of day t (already adjusted for splits by the vendor)
    dividend[t]  cash paid per share with ex-dividend day t, 0 if none
                 (dividend[0] is ignored: there is no earlier day to adjust)
    """
    if close.ndim != 1 or close.shape != dividend.shape:
        raise ValueError("close and dividend must be 1-D arrays of the same length")
    n_days = close.shape[0]
    if n_days == 0:
        return close.copy()
    if not bool(np.all(np.isfinite(close))) or not bool(np.all(close > 0.0)):
        raise ValueError("closes must be finite and positive")
    if not bool(np.all(np.isfinite(dividend))) or not bool(np.all(dividend >= 0.0)):
        raise ValueError("dividends must be finite and not negative")
    if not bool(np.all(dividend[1:] < close[:-1])):
        raise ValueError("a dividend is as large as the previous close")

    factor = np.ones(n_days)
    # An explicit backward loop, so the order of the multiplications, and with
    # it the last bit of the result, is the same on every machine.
    for t in range(n_days - 1, 0, -1):
        factor[t - 1] = factor[t] * (1.0 - dividend[t] / close[t - 1])
    return close * factor
