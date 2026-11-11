"""Compare a snapshot's daily returns with a second set of prices.

Two uses of the same comparison:
  - an independent cross-check against CSV files from another vendor;
  - a diff between two snapshots of our own source, to see what the vendor
    revised between two downloads.

Returns are compared, not price levels: two vendors that adjust for dividends
differently disagree on every past price level and still agree on returns.

Mismatches are reported, never corrected.

Time: a diagnostic over whole histories; no strategy ever sees its output.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReturnComparison:
    asset: str
    n_primary_days: int
    n_secondary_days: int
    n_common_days: int
    max_abs_difference: float  # largest |return difference| on a common day; nan if none
    n_over_tolerance: int
    worst: tuple[tuple[str, float, float], ...]  # (date, primary return, secondary return)


def compare_prices(
    asset: str, primary: pd.Series, secondary: pd.Series, tolerance: float, n_worst: int = 5
) -> ReturnComparison:
    """Compare two price series indexed by "YYYY-MM-DD" text.

    Only dates present in both are used, and returns are taken between
    consecutive COMMON dates in each series, so a day missing from one side
    does not create a false mismatch on the next day.
    """
    common = sorted(set(primary.index) & set(secondary.index))
    if len(common) < 2:
        return ReturnComparison(
            asset, len(primary), len(secondary), len(common), float("nan"), 0, ()
        )
    a = primary.loc[common].to_numpy(dtype=np.float64)
    b = secondary.loc[common].to_numpy(dtype=np.float64)
    return_a = a[1:] / a[:-1] - 1.0
    return_b = b[1:] / b[:-1] - 1.0
    difference = np.abs(return_a - return_b)
    order = np.argsort(-difference)[:n_worst]  # indices of the largest differences
    worst = tuple(
        (common[int(k) + 1], float(return_a[k]), float(return_b[k]))
        for k in order
        if difference[k] > tolerance
    )
    return ReturnComparison(
        asset=asset,
        n_primary_days=len(primary),
        n_secondary_days=len(secondary),
        n_common_days=len(common),
        max_abs_difference=float(np.max(difference)),
        n_over_tolerance=int(np.sum(difference > tolerance)),
        worst=worst,
    )


def prices_from_table(frame: pd.DataFrame, asset: str, column: str) -> pd.Series:
    """One asset's prices from a canonical snapshot table, indexed by date text."""
    rows = frame[frame["asset"] == asset]
    return pd.Series(rows[column].to_numpy(dtype=np.float64), index=rows["date"].tolist())


def read_secondary_csv(path: Path) -> pd.Series:
    """Read a vendor CSV with a date column and a close column (any letter case).

    The file is one that a person downloaded by hand. It is parsed as data
    only; nothing in it is executed.
    """
    table = pd.read_csv(path)
    by_lower = {str(name).strip().lower(): name for name in table.columns}
    if "date" not in by_lower or "close" not in by_lower:
        raise ValueError(f"{path} needs 'Date' and 'Close' columns, found {list(table.columns)}")
    dates = pd.to_datetime(table[by_lower["date"]]).dt.strftime("%Y-%m-%d").tolist()
    prices = pd.Series(table[by_lower["close"]].to_numpy(dtype=np.float64), index=dates)
    return prices[prices.notna()]


def ticker_from_filename(path: Path) -> str:
    """SPY.csv, spy.csv, spy_us_d.csv and spy.us.csv all mean SPY."""
    stem = path.stem.lower()
    for suffix in ("_us_d", ".us", "_d"):
        stem = stem.removesuffix(suffix)
    return stem.upper()


def compare_with_csv_dir(
    frame: pd.DataFrame, assets: tuple[str, ...], csv_dir: Path, column: str, tolerance: float
) -> tuple[list[ReturnComparison], list[str]]:
    """Compare every asset that has a CSV in `csv_dir`.

    Returns the comparisons and the list of assets for which no file was found.
    """
    files = {ticker_from_filename(path): path for path in sorted(csv_dir.glob("*.csv"))}
    comparisons: list[ReturnComparison] = []
    without_file: list[str] = []
    for asset in assets:
        if asset not in files:
            without_file.append(asset)
            continue
        secondary = read_secondary_csv(files[asset])
        primary = prices_from_table(frame, asset, column)
        comparisons.append(compare_prices(asset, primary, secondary, tolerance))
    return comparisons, without_file


def compare_tables(
    frame_a: pd.DataFrame, frame_b: pd.DataFrame, assets: tuple[str, ...], tolerance: float
) -> list[ReturnComparison]:
    """Diff two snapshots of the same universe on adjusted-close returns."""
    return [
        compare_prices(
            asset,
            prices_from_table(frame_a, asset, "adj_close"),
            prices_from_table(frame_b, asset, "adj_close"),
            tolerance,
        )
        for asset in assets
    ]
