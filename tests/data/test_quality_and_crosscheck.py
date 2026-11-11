"""Tests for the quality checks and for the return comparison."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from phantom_alpha.data.crosscheck import (
    compare_prices,
    compare_tables,
    compare_with_csv_dir,
    read_secondary_csv,
    ticker_from_filename,
)
from phantom_alpha.data.quality import quality_report
from phantom_alpha.data.snapshot import canonical_table

DAYS = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-14"]


def one_asset_table(**columns: list[float]) -> pd.DataFrame:
    """A 5-day table for asset AAA. Unspecified columns get harmless values."""
    data: dict[str, list[float] | list[str]] = {
        "date": DAYS,
        "asset": ["AAA"] * 5,
        "open": [100.0, 101.0, 102.0, 103.0, 104.0],
        "high": [102.0, 103.0, 104.0, 105.0, 106.0],
        "low": [99.0, 100.0, 101.0, 102.0, 103.0],
        "close": [101.0, 102.0, 103.0, 104.0, 105.0],
        "adj_close": [101.0, 102.0, 103.0, 104.0, 105.0],
        "volume": [10.0, 10.0, 10.0, 10.0, 10.0],
    }
    data.update(columns)
    return canonical_table(pd.DataFrame(data), ("AAA",))


def test_a_clean_table_has_no_findings_except_the_planted_calendar_gap() -> None:
    report = quality_report(one_asset_table(), ("AAA",))
    asset = report.assets[0]
    assert report.n_dates == 5
    assert (asset.ohlc_violations, asset.factor_decreases) == (0, 0)
    assert (asset.zero_volume_days, asset.repeated_closes) == (0, 0)
    assert asset.vendor_return_mismatches is None  # no vendor column was given
    assert report.large_moves == ()
    # 2020-01-07 -> 2020-01-14 is 7 calendar days: longer than a long weekend.
    assert report.calendar_gaps == (("2020-01-07", "2020-01-14", 7),)


def test_high_and_low_must_enclose_open_and_close() -> None:
    table = one_asset_table(
        high=[102.0, 101.5, 104.0, 105.0, 106.0],  # day 1: high 101.5 below the close 102
        low=[99.0, 100.0, 102.5, 102.0, 103.0],  # day 2: low 102.5 above the open 102
    )
    assert quality_report(table, ("AAA",)).assets[0].ohlc_violations == 2


def test_large_moves_are_listed_with_their_date() -> None:
    table = one_asset_table(adj_close=[101.0, 102.0, 130.0, 104.0, 105.0])
    moves = quality_report(table, ("AAA",)).large_moves
    # 130/102 - 1 = +27.5% on day 2, then 104/130 - 1 = -20% on day 3.
    assert [(day, asset) for day, asset, _ in moves] == [
        ("2020-01-06", "AAA"),
        ("2020-01-07", "AAA"),
    ]
    assert math.isclose(moves[0][2], 130.0 / 102.0 - 1.0)


def test_zero_volume_and_repeated_closes_are_counted() -> None:
    table = one_asset_table(
        volume=[10.0, 0.0, 10.0, 0.0, 10.0], close=[101.0, 101.0, 103.0, 103.0, 103.0]
    )
    asset = quality_report(table, ("AAA",)).assets[0]
    assert (asset.zero_volume_days, asset.repeated_closes) == (2, 3)


def test_a_falling_adjustment_factor_is_counted() -> None:
    # adj_close / close: 1.00, 0.98, 1.00, ... falls once, which a dividend can never cause.
    table = one_asset_table(adj_close=[101.0, 102.0 * 0.98, 103.0, 104.0, 105.0])
    assert quality_report(table, ("AAA",)).assets[0].factor_decreases == 1


def test_checks_that_need_absent_columns_are_marked_as_not_done() -> None:
    table = one_asset_table().drop(columns=["high", "low", "volume"])
    asset = quality_report(table, ("AAA",)).assets[0]
    assert asset.ohlc_violations is None
    assert asset.zero_volume_days is None


def test_our_adjusted_close_is_compared_with_the_vendors() -> None:
    table = one_asset_table()
    vendor_prices = [101.0, 102.0, 103.0, 104.0 * 1.001, 105.0]  # one day off by 0.1%
    vendor = {"AAA": pd.Series(vendor_prices, index=DAYS)}
    asset = quality_report(table, ("AAA",), vendor).assets[0]
    # The odd price changes the return into that day and the return out of it.
    assert asset.vendor_return_mismatches == 2
    assert asset.max_vendor_return_difference is not None
    assert 0.0009 < asset.max_vendor_return_difference < 0.0011


# --- return comparison ------------------------------------------------------------


def test_identical_series_have_no_difference() -> None:
    prices = pd.Series([100.0, 101.0, 99.0], index=DAYS[:3])
    result = compare_prices("AAA", prices, prices * 3.0, tolerance=1e-9)
    # A different price LEVEL (x3) gives the same returns: only returns are compared.
    assert result.n_common_days == 3
    assert result.max_abs_difference < 1e-15
    assert (result.n_over_tolerance, result.worst) == (0, ())


def test_a_differing_day_is_found_and_reported() -> None:
    first = pd.Series([100.0, 101.0, 102.0, 103.0], index=DAYS[:4])
    second = pd.Series([100.0, 101.0, 104.0, 103.0], index=DAYS[:4])  # day 2 differs
    result = compare_prices("AAA", first, second, tolerance=0.002)
    assert result.n_over_tolerance == 2  # the return into day 2 and the return out of it
    assert result.worst[0][0] in ("2020-01-06", "2020-01-07")
    assert math.isclose(result.max_abs_difference, abs((102.0 / 101.0) - (104.0 / 101.0)))


def test_a_day_missing_on_one_side_does_not_create_a_false_mismatch() -> None:
    first = pd.Series([100.0, 101.0, 102.0, 103.0], index=DAYS[:4])
    second = first.drop("2020-01-03")
    result = compare_prices("AAA", first, second, tolerance=1e-9)
    assert (result.n_primary_days, result.n_secondary_days, result.n_common_days) == (4, 3, 3)
    assert result.n_over_tolerance == 0


def test_fewer_than_two_common_days_gives_no_comparison() -> None:
    first = pd.Series([100.0, 101.0], index=DAYS[:2])
    second = pd.Series([100.0, 101.0], index=DAYS[3:5])
    result = compare_prices("AAA", first, second, tolerance=1e-9)
    assert result.n_common_days == 0
    assert math.isnan(result.max_abs_difference)


def test_csv_files_from_another_vendor_are_read_and_matched_by_ticker(tmp_path: Path) -> None:
    (tmp_path / "aaa_us_d.csv").write_text(
        "Date,Open,High,Low,Close,Volume\n"
        "2020-01-02,1,1,1,10.1,5\n2020-01-03,1,1,1,10.2,5\n2020-01-06,1,1,1,10.3,5\n"
        "2020-01-07,1,1,1,10.4,5\n2020-01-14,1,1,1,10.5,5\n"
    )
    prices = read_secondary_csv(tmp_path / "aaa_us_d.csv")
    assert prices.index.tolist() == DAYS
    assert prices.tolist() == [10.1, 10.2, 10.3, 10.4, 10.5]

    table = one_asset_table()  # closes 101..105: the same returns as 10.1..10.5
    comparisons, without_file = compare_with_csv_dir(
        table, ("AAA",), tmp_path, column="adj_close", tolerance=1e-9
    )
    assert without_file == []
    assert comparisons[0].n_common_days == 5
    assert comparisons[0].n_over_tolerance == 0


def test_assets_without_a_csv_file_are_listed(tmp_path: Path) -> None:
    comparisons, without_file = compare_with_csv_dir(
        one_asset_table(), ("AAA",), tmp_path, column="adj_close", tolerance=1e-9
    )
    assert (comparisons, without_file) == ([], ["AAA"])


def test_file_names_map_to_tickers() -> None:
    names = ["SPY.csv", "spy.csv", "spy_us_d.csv", "spy.us.csv"]
    assert [ticker_from_filename(Path(name)) for name in names] == ["SPY"] * 4


def test_two_tables_are_compared_asset_by_asset() -> None:
    first = one_asset_table()
    second = one_asset_table(adj_close=[101.0, 102.0, 103.0, 104.0, 105.0 * 1.01])
    (result,) = compare_tables(first, second, ("AAA",), tolerance=1e-6)  # one asset, one result
    assert result.n_over_tolerance == 1
    assert np.isclose(result.max_abs_difference, 0.01 * 105.0 / 104.0)
