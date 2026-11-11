"""PricePanel: the one data structure the engine works on.

Time convention, used by the whole project: row `t` of every array holds the
prices of trading day `t`. Row `t` contains only information that was known at
the close of day `t`. Nothing in this module looks across rows.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


# A dataclass generates the constructor and comparison methods from the field
# list. frozen=True forbids assigning to a field after construction, like a
# Java record or a C struct declared const.
@dataclass(frozen=True)
class PricePanel:
    """Daily prices for N assets over T trading days.

    dates      shape (T,), datetime64[D], strictly increasing
    assets     N distinct names; column j of every array belongs to assets[j]
    open       shape (T, N), raw opening price
    close      shape (T, N), raw closing price
    adj_close  shape (T, N), closing price adjusted for dividends and splits

    "Raw" means the price as quoted on the day (the source adjusts it for
    splits only). The engine derives total returns from these three arrays
    (PLAN.md section 6.1).

    The arrays are copied and made read-only on construction, so no code
    holding a panel can change a price by accident, and nobody who kept the
    original arrays can change the panel.
    """

    dates: NDArray[np.datetime64]
    assets: tuple[str, ...]
    open: NDArray[np.float64]
    close: NDArray[np.float64]
    adj_close: NDArray[np.float64]

    # __post_init__ runs right after the generated constructor: the place to
    # validate. Because the class is frozen, a field can only be replaced
    # through object.__setattr__, which is the standard idiom for this.
    def __post_init__(self) -> None:
        dates = np.array(self.dates, dtype="datetime64[D]")  # np.array copies
        if dates.ndim != 1:
            raise ValueError(f"dates must be 1-D, got shape {dates.shape}")
        n_days = dates.shape[0]
        n_assets = len(self.assets)
        if len(set(self.assets)) != n_assets:
            raise ValueError("asset names must be distinct")
        if n_days > 1 and not bool(np.all(dates[1:] > dates[:-1])):
            raise ValueError("dates must be strictly increasing")
        dates.flags.writeable = False
        object.__setattr__(self, "dates", dates)

        for name in ("open", "close", "adj_close"):
            values = np.array(getattr(self, name), dtype=np.float64)
            if values.shape != (n_days, n_assets):
                raise ValueError(
                    f"{name} must have shape ({n_days}, {n_assets}), got {values.shape}"
                )
            if not bool(np.all(np.isfinite(values))):
                raise ValueError(f"{name} contains NaN or infinity")
            if not bool(np.all(values > 0.0)):
                raise ValueError(f"{name} contains a price that is not positive")
            values.flags.writeable = False
            object.__setattr__(self, name, values)

    # @property makes a method readable like a field: panel.n_days, no parentheses.
    @property
    def n_days(self) -> int:
        return int(self.dates.shape[0])

    @property
    def n_assets(self) -> int:
        return len(self.assets)


def truncate(panel: PricePanel, end: int) -> PricePanel:
    """The panel restricted to rows [0, end): everything known at the close of day end - 1.

    This is how research code is kept away from later data: it is handed a
    truncated panel, so the later rows are not in its hands at all.
    """
    if not 0 <= end <= panel.n_days:
        raise ValueError(f"end must be between 0 and {panel.n_days}, got {end}")
    return PricePanel(
        dates=panel.dates[:end],
        assets=panel.assets,
        open=panel.open[:end],
        close=panel.close[:end],
        adj_close=panel.adj_close[:end],
    )
