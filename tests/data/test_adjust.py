"""Tests for the dividend adjustment (adjust.py)."""

import numpy as np
import pytest

from phantom_alpha.data.adjust import total_return_close


def test_hand_computed_example() -> None:
    close = np.array([100.0, 102.0, 99.0, 101.0])
    dividend = np.array([0.0, 0.0, 2.0, 0.0])  # 2.00 per share, ex-dividend on day 2
    # factor[3] = 1
    # factor[2] = factor[3] * (1 - dividend[3] / close[2]) = 1
    # factor[1] = factor[2] * (1 - dividend[2] / close[1]) = 1 - 2/102 = 100/102
    # factor[0] = factor[1] * (1 - dividend[1] / close[0]) = 100/102
    # adjusted  = close * factor = [100 * 100/102, 102 * 100/102, 99, 101]
    expected = np.array([100.0 * 100.0 / 102.0, 100.0, 99.0, 101.0])
    np.testing.assert_allclose(total_return_close(close, dividend), expected, rtol=1e-15)


def test_adjusted_returns_treat_the_dividend_as_reinvested() -> None:
    close = np.array([100.0, 102.0, 99.0, 101.0])
    dividend = np.array([0.0, 0.0, 2.0, 0.0])
    adjusted = total_return_close(close, dividend)
    returns = adjusted[1:] / adjusted[:-1] - 1.0
    # day 1: 102 / 100 - 1 = +2%            (no dividend: same as the raw return)
    # day 2: 99 / (102 - 2) - 1 = -1%       (raw: 99/102 - 1 = -2.94%; the 2.00 paid is not a loss)
    # day 3: 101 / 99 - 1                   (no dividend)
    np.testing.assert_allclose(returns, [0.02, -0.01, 101.0 / 99.0 - 1.0], rtol=1e-12)


def test_without_dividends_the_adjusted_close_is_the_close() -> None:
    close = np.array([10.0, 11.0, 10.5])
    np.testing.assert_array_equal(total_return_close(close, np.zeros(3)), close)


def test_the_last_day_is_never_adjusted() -> None:
    close = np.array([50.0, 51.0, 52.0, 53.0])
    dividend = np.array([0.0, 0.5, 0.5, 0.5])
    assert total_return_close(close, dividend)[-1] == 53.0


def test_a_dividend_on_the_first_day_has_nothing_to_adjust() -> None:
    close = np.array([50.0, 51.0])
    with_dividend = total_return_close(close, np.array([1.0, 0.0]))
    np.testing.assert_array_equal(with_dividend, close)


def test_adjusted_levels_depend_on_later_dividends_but_past_ratios_do_not() -> None:
    # The reason every feature must be a ratio of prices (PLAN.md section 5.5).
    close = np.array([100.0, 102.0, 99.0, 101.0, 100.0])
    early = total_return_close(close, np.array([0.0, 0.0, 2.0, 0.0, 0.0]))
    late = total_return_close(close, np.array([0.0, 0.0, 2.0, 0.0, 1.0]))  # one more dividend later
    assert early[0] != late[0]  # the level of day 0 changed after the fact
    np.testing.assert_allclose(early[:4] / early[0], late[:4] / late[0], rtol=1e-14)


def test_input_arrays_are_not_modified() -> None:
    close = np.array([100.0, 102.0, 99.0])
    dividend = np.array([0.0, 1.0, 0.0])
    total_return_close(close, dividend)
    np.testing.assert_array_equal(close, [100.0, 102.0, 99.0])
    np.testing.assert_array_equal(dividend, [0.0, 1.0, 0.0])


def test_empty_input_gives_empty_output() -> None:
    assert total_return_close(np.array([]), np.array([])).shape == (0,)


@pytest.mark.parametrize(
    ("close", "dividend"),
    [
        ([100.0, 101.0], [0.0]),  # different lengths
        ([100.0, np.nan], [0.0, 0.0]),  # missing close
        ([100.0, 0.0], [0.0, 0.0]),  # zero close
        ([100.0, 101.0], [0.0, -1.0]),  # negative dividend
        ([100.0, 101.0], [0.0, np.nan]),  # missing dividend
        ([100.0, 101.0], [0.0, 100.0]),  # dividend as large as the previous close
    ],
)
def test_invalid_inputs_are_rejected(close: list[float], dividend: list[float]) -> None:
    with pytest.raises(ValueError):
        total_return_close(np.array(close), np.array(dividend))
