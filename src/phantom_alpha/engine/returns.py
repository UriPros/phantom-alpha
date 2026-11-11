"""Split each day's total return into an overnight part and an intraday part.

The backtester needs the split because it trades at the open: yesterday's
holdings earn the overnight part, today's new holdings earn the intraday part.

With raw open O, raw close C and adjusted close A (PLAN.md section 6.1):

    factor[t]    = A[t] / C[t]                the day's adjustment factor
    adj_open[t]  = O[t] * factor[t]           the open on the adjusted scale
    overnight[t] = adj_open[t] / A[t-1] - 1   close of t-1 -> open of t
    intraday[t]  = C[t] / O[t] - 1            open of t    -> close of t
    close_to_close[t] = A[t] / A[t-1] - 1     = (1 + overnight)(1 + intraday) - 1

The open and the close of one day share that day's factor, so the intraday
return can be taken from raw prices. Overnight, the factor may change (an
ex-dividend day); using adjusted prices on both sides counts the dividend as
part of the return.

Time: row t of every output uses prices of days t - 1 and t only. Row 0 of
`overnight` and `close_to_close` is NaN: there is no day before the first.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.data.panel import PricePanel


@dataclass(frozen=True)
class ReturnParts:
    """Daily simple returns, each of shape (T, N)."""

    overnight: NDArray[np.float64]
    intraday: NDArray[np.float64]
    close_to_close: NDArray[np.float64]


def compute_returns(panel: PricePanel) -> ReturnParts:
    """Overnight, intraday and close-to-close total returns of every asset."""
    shape = (panel.n_days, panel.n_assets)
    factor = panel.adj_close / panel.close
    adj_open = panel.open * factor

    overnight = np.full(shape, np.nan)
    close_to_close = np.full(shape, np.nan)
    # x[1:] is "every row but the first", x[:-1] "every row but the last":
    # dividing them pairs each day with the day before it.
    overnight[1:] = adj_open[1:] / panel.adj_close[:-1] - 1.0
    close_to_close[1:] = panel.adj_close[1:] / panel.adj_close[:-1] - 1.0
    intraday = panel.close / panel.open - 1.0

    for array in (overnight, intraday, close_to_close):
        array.flags.writeable = False
    return ReturnParts(overnight=overnight, intraday=intraday, close_to_close=close_to_close)
