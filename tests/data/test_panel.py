"""Tests for PricePanel and truncate()."""

import dataclasses

import numpy as np
import pytest

from phantom_alpha.data.panel import PricePanel, truncate


def consecutive_days(n_days: int) -> np.ndarray:
    """n_days calendar days starting on 2020-01-01."""
    return np.datetime64("2020-01-01", "D") + np.arange(n_days).astype("timedelta64[D]")


def make_panel(n_days: int = 4) -> PricePanel:
    dates = consecutive_days(n_days)
    base = np.arange(1.0, n_days + 1.0)[:, None] * np.array([[10.0, 20.0]])  # shape (n_days, 2)
    return PricePanel(
        dates=dates, assets=("AAA", "BBB"), open=base, close=base + 1.0, adj_close=base + 0.5
    )


def test_valid_panel_reports_its_size() -> None:
    panel = make_panel()
    assert (panel.n_days, panel.n_assets) == (4, 2)
    assert panel.close.shape == (4, 2)


def test_arrays_are_read_only() -> None:
    panel = make_panel()
    with pytest.raises(ValueError, match="read-only"):
        panel.close[0, 0] = 999.0


def test_fields_cannot_be_reassigned() -> None:
    panel = make_panel()
    with pytest.raises(dataclasses.FrozenInstanceError):
        panel.close = np.ones((4, 2))  # type: ignore[misc]


def test_panel_keeps_its_own_copy_of_the_arrays() -> None:
    prices = np.full((3, 1), 5.0)
    dates = consecutive_days(3)
    panel = PricePanel(dates=dates, assets=("AAA",), open=prices, close=prices, adj_close=prices)
    prices[0, 0] = 999.0  # the caller changes its array afterwards
    assert panel.close[0, 0] == 5.0


@pytest.mark.parametrize(
    "change",
    [
        {"open": np.ones((3, 2))},  # wrong number of days
        {"close": np.ones((4, 3))},  # wrong number of assets
        {"adj_close": np.array([[1.0, np.nan]] * 4)},  # missing price
        {"open": np.array([[1.0, 0.0]] * 4)},  # zero price
        {"close": np.array([[1.0, -2.0]] * 4)},  # negative price
        {"close": np.array([[1.0, np.inf]] * 4)},  # infinite price
        {"assets": ("AAA", "AAA")},  # duplicate name
        {"dates": np.array(["2020-01-01", "2020-01-03", "2020-01-02", "2020-01-04"])},  # not sorted
        {"dates": np.array(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-03"])},  # repeated
    ],
)
def test_invalid_panels_are_rejected(change: dict[str, object]) -> None:
    good = make_panel()
    fields = {
        "dates": good.dates,
        "assets": good.assets,
        "open": good.open,
        "close": good.close,
        "adj_close": good.adj_close,
    }
    fields.update(change)
    with pytest.raises(ValueError):
        PricePanel(**fields)  # type: ignore[arg-type]


def test_truncate_keeps_only_the_first_rows() -> None:
    panel = make_panel(6)
    short = truncate(panel, 4)
    assert short.n_days == 4
    assert short.assets == panel.assets
    np.testing.assert_array_equal(short.dates, panel.dates[:4])
    np.testing.assert_array_equal(short.open, panel.open[:4])
    np.testing.assert_array_equal(short.close, panel.close[:4])
    np.testing.assert_array_equal(short.adj_close, panel.adj_close[:4])


def test_truncate_at_the_full_length_changes_nothing() -> None:
    panel = make_panel(5)
    np.testing.assert_array_equal(truncate(panel, 5).close, panel.close)


def test_truncate_to_zero_days_gives_an_empty_panel() -> None:
    assert truncate(make_panel(), 0).n_days == 0


@pytest.mark.parametrize("end", [-1, 5])
def test_truncate_rejects_an_end_outside_the_panel(end: int) -> None:
    with pytest.raises(ValueError):
        truncate(make_panel(4), end)
