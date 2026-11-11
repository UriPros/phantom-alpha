"""Market data download. The only module in the project that touches the network for data.

Primary source: Yahoo Finance daily bars through the free `yfinance` library
(no account, no key). It is an unofficial interface and can change or break;
that is why every download becomes an immutable snapshot (snapshot.py).

What Yahoo's columns mean:
    Open, High, Low, Close   prices of the day, adjusted for stock splits only
    Adj Close                Close further adjusted for dividends. Returned as
                             `vendor_adj_close` and used only as a cross-check
                             at download time; it is NOT stored. The snapshot's
                             `adj_close` is derived from Close and Dividends
                             (adjust.py, D-30)
    Dividends, Stock Splits  cash paid per share and split ratio on that day

Time: a download returns whole history as it is known TODAY. Past values can be
revised by the vendor, so two downloads of the same range may differ.
"""

from collections.abc import Sequence
from datetime import date, timedelta
from importlib import metadata

import numpy as np
import pandas as pd
import yfinance

from phantom_alpha.data.adjust import total_return_close

# Yahoo's column name -> the snapshot's column name.
_YAHOO_COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "vendor_adj_close",
    "Volume": "volume",
    "Dividends": "dividend",
    "Stock Splits": "split",
}


class DownloadError(Exception):
    """The source returned nothing usable for at least one ticker."""


def tidy_from_yahoo(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Reshape yfinance's wide table into one row per (date, asset).

    `raw` has two header levels, (ticker, field), and one row per date. Rows
    where a ticker has no close are dropped for that ticker, so a gap shows up
    later as a missing row, which the snapshot writer refuses.

    Adds `adj_close`, derived from close and dividend (adjust.py). The
    vendor's own adjusted close stays in the result as `vendor_adj_close`;
    split_vendor_column separates it before the table is stored.
    """
    pieces: list[pd.DataFrame] = []
    for ticker in tickers:
        if ticker not in raw.columns.get_level_values(0):
            raise DownloadError(f"no data returned for {ticker}")
        wide = raw[ticker]
        absent = [name for name in _YAHOO_COLUMNS if name not in wide.columns]
        if absent:
            raise DownloadError(f"{ticker}: the source did not return {absent}")
        piece = pd.DataFrame(
            {target: wide[source].astype("float64") for source, target in _YAHOO_COLUMNS.items()}
        )
        piece = piece[piece["close"].notna()]
        if piece.empty:
            raise DownloadError(f"no data returned for {ticker}")
        try:
            piece["adj_close"] = total_return_close(
                piece["close"].to_numpy(dtype=np.float64),
                piece["dividend"].fillna(0.0).to_numpy(dtype=np.float64),
            )
        except ValueError as error:
            raise DownloadError(f"{ticker}: {error}") from error
        piece.insert(0, "asset", ticker)
        piece.insert(0, "date", pd.DatetimeIndex(piece.index).strftime("%Y-%m-%d"))
        pieces.append(piece.reset_index(drop=True))
    return pd.concat(pieces, ignore_index=True)


def split_vendor_column(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Separate the vendor's adjusted close from the table that will be stored.

    Returns the table without `vendor_adj_close`, and that column per asset as
    a Series indexed by date text, for the quality report.
    """
    vendor = {
        str(asset): pd.Series(
            rows["vendor_adj_close"].to_numpy(dtype=np.float64), index=rows["date"].tolist()
        )
        for asset, rows in table.groupby("asset", sort=False)
    }
    return table.drop(columns="vendor_adj_close"), vendor


def fetch_yahoo(tickers: Sequence[str], start: date, end: date) -> pd.DataFrame:
    """Download daily bars for `tickers` from `start` to `end`, both inclusive.

    auto_adjust=False keeps the raw Close and the Adj Close as separate
    columns; the engine needs both. Returns the tidy table of tidy_from_yahoo.
    """
    raw = yfinance.download(
        list(tickers),
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),  # yfinance's end date is exclusive
        auto_adjust=False,
        actions=True,
        group_by="ticker",
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise DownloadError("the source returned an empty table")
    return tidy_from_yahoo(raw, tickers)


def library_versions() -> dict[str, str]:
    """Versions of the libraries that shape a snapshot, for its manifest."""
    return {name: metadata.version(name) for name in ("numpy", "pandas", "pyarrow", "yfinance")}
