"""Internal consistency checks on a downloaded price table.

These checks need no second data source: they test whether the table agrees
with itself and with what a daily price series must look like. They do not
prove the prices are right (only an independent source could), but they catch
the usual ways a free feed goes wrong: gaps, broken adjustments, bad ticks.

Nothing is ever corrected here. Problems are counted and listed, and the
caller decides. The complete-panel requirement itself (every asset on every
date, positive prices) is enforced earlier, by snapshot.canonical_table.

Time: the checks look at the whole table at once; they are data-quality
diagnostics, not something a strategy ever sees.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

LARGE_MOVE = 0.15  # a daily total return beyond +-15% is listed for a human to look at
MAX_GAP_CALENDAR_DAYS = 4  # a long weekend is 4 days; anything longer is listed
VENDOR_TOLERANCE = 1e-4  # daily return difference (1 basis point) against the vendor's column
OHLC_TOLERANCE = 1e-6  # relative


@dataclass(frozen=True)
class AssetQuality:
    """Counts of suspicious rows for one asset. A count of None means "not checked"
    because the table lacks the column the check needs."""

    asset: str
    n_days: int
    ohlc_violations: int | None  # low above open/close, or high below them
    factor_decreases: int  # days where adj_close / close fell (it should only rise)
    # Our derived adj_close against the vendor's own adjusted close, as daily returns:
    vendor_return_mismatches: int | None  # days differing by more than VENDOR_TOLERANCE
    max_vendor_return_difference: float | None
    zero_volume_days: int | None
    repeated_closes: int  # close identical to the previous day's


@dataclass(frozen=True)
class QualityReport:
    n_dates: int
    assets: tuple[AssetQuality, ...]
    large_moves: tuple[tuple[str, str, float], ...]  # (date, asset, total return)
    calendar_gaps: tuple[tuple[str, str, int], ...]  # (previous date, date, calendar days)


def quality_report(
    frame: pd.DataFrame,
    assets: tuple[str, ...],
    vendor_adj_close: Mapping[str, pd.Series] | None = None,
) -> QualityReport:
    """Run every check on a canonical table (see snapshot.canonical_table).

    `vendor_adj_close` optionally gives, per asset, the vendor's own adjusted
    close indexed by date text. It is compared with the table's derived
    adj_close as daily returns.
    """
    has = set(frame.columns)
    per_asset: list[AssetQuality] = []
    large_moves: list[tuple[str, str, float]] = []

    for asset in assets:
        rows = frame[frame["asset"] == asset]
        dates = rows["date"].tolist()
        close = rows["close"].to_numpy(dtype=np.float64)
        adj = rows["adj_close"].to_numpy(dtype=np.float64)
        open_ = rows["open"].to_numpy(dtype=np.float64)

        # adjustment factor: adjusted close / raw close. A dividend on day t
        # lowers the factor of every EARLIER day, so over time it only rises.
        factor = adj / close
        step = factor[:-1] / factor[1:]  # step[k] compares day k with day k + 1; 1 = no change
        factor_decreases = int(np.sum(step > 1.0 + 1e-9))
        total_return = adj[1:] / adj[:-1] - 1.0

        vendor_mismatches: int | None = None
        max_vendor_difference: float | None = None
        if vendor_adj_close is not None and len(dates) > 1:
            # .loc[dates] picks the vendor's values in this table's date order
            # and raises if a date is missing.
            vendor = vendor_adj_close[asset].loc[dates].to_numpy(dtype=np.float64)
            difference = np.abs(total_return - (vendor[1:] / vendor[:-1] - 1.0))
            vendor_mismatches = int(np.sum(difference > VENDOR_TOLERANCE))
            max_vendor_difference = float(np.max(difference))

        ohlc: int | None = None
        if {"high", "low"} <= has:
            high = rows["high"].to_numpy(dtype=np.float64)
            low = rows["low"].to_numpy(dtype=np.float64)
            top = np.maximum(open_, close)
            bottom = np.minimum(open_, close)
            bad = (high < top * (1.0 - OHLC_TOLERANCE)) | (low > bottom * (1.0 + OHLC_TOLERANCE))
            ohlc = int(np.sum(bad))

        zero_volume: int | None = None
        if "volume" in has:
            zero_volume = int(np.sum(rows["volume"].fillna(0.0).to_numpy(dtype=np.float64) <= 0.0))

        # flatnonzero gives the positions where the condition holds; tolist()
        # turns numpy integers into plain Python ints.
        for index in np.flatnonzero(np.abs(total_return) > LARGE_MOVE).tolist():
            large_moves.append((dates[index + 1], asset, float(total_return[index])))

        per_asset.append(
            AssetQuality(
                asset=asset,
                n_days=len(dates),
                ohlc_violations=ohlc,
                factor_decreases=factor_decreases,
                vendor_return_mismatches=vendor_mismatches,
                max_vendor_return_difference=max_vendor_difference,
                zero_volume_days=zero_volume,
                repeated_closes=int(np.sum(close[1:] == close[:-1])),
            )
        )

    all_dates = np.array(sorted(frame["date"].unique().tolist()), dtype="datetime64[D]")
    gap_days = (all_dates[1:] - all_dates[:-1]).astype(np.int64)
    gaps = [
        (str(all_dates[k]), str(all_dates[k + 1]), int(gap_days[k]))
        for k in np.flatnonzero(gap_days > MAX_GAP_CALENDAR_DAYS).tolist()
    ]
    return QualityReport(
        n_dates=int(all_dates.shape[0]),
        assets=tuple(per_asset),
        large_moves=tuple(sorted(large_moves)),
        calendar_gaps=tuple(gaps),
    )
