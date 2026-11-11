"""Tests for reshaping a download. No test touches the network.

The frame built here copies the layout yfinance 1.8 returned on 2026-11-11:
two header levels (ticker, field), one row per date, and a "Capital Gains"
field that the project does not use.
"""

import numpy as np
import pandas as pd
import pytest

from phantom_alpha.data.sources import (
    DownloadError,
    library_versions,
    split_vendor_column,
    tidy_from_yahoo,
)

FIELDS = [
    "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits",
    "Capital Gains",
]  # fmt: skip


def yahoo_like(values: dict[str, dict[str, list[float]]], dates: list[str]) -> pd.DataFrame:
    """Build a frame shaped like yfinance's, from {ticker: {field: values}}."""
    columns = pd.MultiIndex.from_product([list(values), FIELDS])
    frame = pd.DataFrame(
        index=pd.DatetimeIndex(dates, name="Date"), columns=columns, dtype="float64"
    )
    for ticker, fields in values.items():
        for field in FIELDS:
            frame[(ticker, field)] = fields.get(field, [0.0] * len(dates))
    return frame


DATES = ["2020-01-02", "2020-01-03", "2020-01-06"]
RAW = yahoo_like(
    {
        "BBB": {
            "Open": [20.0, 19.0, 19.5],
            "High": [20.5, 19.6, 20.2],
            "Low": [19.4, 18.8, 19.3],
            "Close": [19.5, 19.2, 20.0],
            "Adj Close": [19.5, 19.2, 20.0],
            "Volume": [1000.0, 1100.0, 900.0],
        },
        "AAA": {
            "Open": [100.0, 101.0, 98.5],
            "High": [103.0, 102.5, 101.5],
            "Low": [99.5, 98.0, 98.0],
            "Close": [102.0, 99.0, 101.0],
            "Adj Close": [100.0, 99.0, 101.0],
            "Volume": [500.0, 700.0, 600.0],
            "Dividends": [0.0, 2.0, 0.0],
        },
    },
    DATES,
)


def test_tidy_has_one_row_per_date_and_asset_in_the_requested_order() -> None:
    tidy = tidy_from_yahoo(RAW, ["AAA", "BBB"])
    assert tidy["asset"].tolist() == ["AAA"] * 3 + ["BBB"] * 3
    assert tidy["date"].tolist() == DATES * 2
    assert set(tidy.columns) == {
        "date", "asset", "open", "high", "low", "close", "volume", "dividend", "split",
        "vendor_adj_close", "adj_close",
    }  # fmt: skip
    assert tidy.loc[tidy["asset"] == "AAA", "close"].tolist() == [102.0, 99.0, 101.0]


def test_adjusted_close_is_derived_from_close_and_dividend() -> None:
    tidy = tidy_from_yahoo(RAW, ["AAA", "BBB"])
    ours = tidy.loc[tidy["asset"] == "AAA", "adj_close"].to_numpy()
    # A 2.00 dividend on day 1 scales day 0 by (1 - 2/102): 102 * 100/102 = 100.
    np.testing.assert_allclose(ours, [100.0, 99.0, 101.0], rtol=1e-14)
    # BBB pays nothing: adjusted close equals close exactly.
    assert tidy.loc[tidy["asset"] == "BBB", "adj_close"].tolist() == [19.5, 19.2, 20.0]


def test_vendor_column_is_separated_before_storing() -> None:
    table, vendor = split_vendor_column(tidy_from_yahoo(RAW, ["AAA", "BBB"]))
    assert "vendor_adj_close" not in table.columns
    assert list(vendor) == ["AAA", "BBB"]
    assert vendor["AAA"].loc["2020-01-02"] == 100.0
    assert vendor["BBB"].index.tolist() == DATES


def test_days_without_a_close_are_dropped_for_that_ticker_only() -> None:
    raw = RAW.copy()
    raw[("BBB", "Close")] = [19.5, np.nan, 20.0]
    tidy = tidy_from_yahoo(raw, ["AAA", "BBB"])
    assert (tidy["asset"] == "AAA").sum() == 3
    assert tidy.loc[tidy["asset"] == "BBB", "date"].tolist() == ["2020-01-02", "2020-01-06"]


def test_a_ticker_the_source_did_not_return_is_an_error() -> None:
    with pytest.raises(DownloadError, match="CCC"):
        tidy_from_yahoo(RAW, ["AAA", "CCC"])


def test_a_ticker_with_no_prices_at_all_is_an_error() -> None:
    raw = RAW.copy()
    raw[("BBB", "Close")] = np.nan
    with pytest.raises(DownloadError, match="BBB"):
        tidy_from_yahoo(raw, ["AAA", "BBB"])


def test_a_missing_field_is_an_error() -> None:
    with pytest.raises(DownloadError, match="Adj Close"):
        tidy_from_yahoo(RAW.drop(columns=[("AAA", "Adj Close")]), ["AAA", "BBB"])


def test_an_impossible_dividend_is_reported_with_the_ticker() -> None:
    raw = RAW.copy()
    raw[("AAA", "Dividends")] = [0.0, 500.0, 0.0]  # larger than the previous close
    with pytest.raises(DownloadError, match="AAA"):
        tidy_from_yahoo(raw, ["AAA", "BBB"])


def test_library_versions_names_the_libraries_that_shape_a_snapshot() -> None:
    assert set(library_versions()) == {"numpy", "pandas", "pyarrow", "yfinance"}
