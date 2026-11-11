"""Tests for the synthetic generator.

Two kinds of test:
  - exact ones (same seed gives the same panel, the dividend arithmetic, ...);
  - statistical ones, which generate a long path and check that the market has
    the properties the design promises and nothing else. They use a fixed
    seed, so they are deterministic: they pass or fail the same way every run.
    The thresholds are a few standard errors wide, stated next to each one.

None of the seeds used here is a seed of the final control datasets
(configs/control.toml); those are never used for tests.
"""

import dataclasses
import math

import numpy as np
import pytest

from phantom_alpha.data.demo import DEMO_PARAMS
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.synthetic import (
    TRADING_DAYS_PER_YEAR,
    generate_panel,
    no_alpha_params,
)

LONG = 20_000  # days in the long paths: about 80 years
TEST_SEED = 12_345


def total_returns(panel: PricePanel) -> np.ndarray:
    """Daily close-to-close total returns, shape (T - 1, N)."""
    return panel.adj_close[1:] / panel.adj_close[:-1] - 1.0


def autocorrelation(series: np.ndarray, lag: int) -> float:
    """Correlation between a series and itself `lag` steps earlier."""
    return float(np.corrcoef(series[lag:], series[:-lag])[0, 1])


def momentum_information_coefficient(panel: PricePanel, lookback: int) -> float:
    """Correlation, across assets and days, between the trailing `lookback`-day
    return known at the close of day t - 1 and the return of day t, both taken
    relative to the cross-sectional average of their day."""
    log_price = np.log(panel.adj_close)
    signal = log_price[lookback:-1] - log_price[: -lookback - 1]  # known at t - 1
    following = total_returns(panel)[lookback:]  # return of day t
    signal = signal - signal.mean(axis=1, keepdims=True)
    following = following - following.mean(axis=1, keepdims=True)
    return float(np.corrcoef(signal.ravel(), following.ravel())[0, 1])


# pytest runs a module-scoped fixture once and shares the result between all
# tests of this file, so each long path is generated a single time.
@pytest.fixture(scope="module")
def control() -> PricePanel:
    return generate_panel(no_alpha_params(10, LONG), TEST_SEED)


@pytest.fixture(scope="module")
def demo_like() -> PricePanel:
    return generate_panel(dataclasses.replace(DEMO_PARAMS, n_days=LONG), TEST_SEED)


# --- exact properties --------------------------------------------------------------


def test_same_seed_same_panel() -> None:
    first = generate_panel(DEMO_PARAMS, 7)
    second = generate_panel(DEMO_PARAMS, 7)
    for name in ("open", "close", "adj_close"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    np.testing.assert_array_equal(first.dates, second.dates)


def test_different_seed_different_panel() -> None:
    first = generate_panel(DEMO_PARAMS, 7)
    second = generate_panel(DEMO_PARAMS, 8)
    assert not np.array_equal(first.adj_close, second.adj_close)


def test_shape_names_and_calendar() -> None:
    panel = generate_panel(no_alpha_params(4, 30), 1)
    assert (panel.n_days, panel.n_assets) == (30, 4)
    assert panel.assets == ("S01", "S02", "S03", "S04")
    assert panel.dates[0] == np.datetime64("2000-01-03")
    assert bool(np.all(np.is_busday(panel.dates)))  # weekdays only


def test_a_longer_panel_starts_with_the_shorter_one() -> None:
    # The market is built forward in time: generating more days must not
    # change the days already generated. (Raw prices are excluded: they are
    # back-adjusted for dividends that only the longer panel contains.)
    short = generate_panel(dataclasses.replace(DEMO_PARAMS, n_days=400), 3)
    long = generate_panel(dataclasses.replace(DEMO_PARAMS, n_days=800), 3)
    np.testing.assert_array_equal(long.adj_close[:400], short.adj_close)


def test_the_planted_effect_cannot_act_before_it_has_enough_history() -> None:
    # Until day `lookback` there is no trailing return to rank on, so a market
    # with the planted effect and one without it must be identical up to there.
    # This also shows the effect does not shift the random stream.
    with_effect = dataclasses.replace(DEMO_PARAMS, n_days=300)
    without_effect = dataclasses.replace(with_effect, momentum_strength=0.0)
    planted = generate_panel(with_effect, 5).adj_close
    plain = generate_panel(without_effect, 5).adj_close
    lookback = DEMO_PARAMS.momentum_lookback
    np.testing.assert_array_equal(planted[: lookback + 1], plain[: lookback + 1])
    assert not np.array_equal(planted[lookback + 1 :], plain[lookback + 1 :])


def test_dividends_step_the_adjustment_factor_on_schedule() -> None:
    params = dataclasses.replace(no_alpha_params(3, 200), dividend_every=63, dividend_yield=0.004)
    panel = generate_panel(params, 2)
    factor = panel.adj_close / panel.close  # 1 on the last day, smaller before each dividend
    np.testing.assert_allclose(factor[-1], 1.0, rtol=1e-12)
    step = factor[:-1] / factor[1:]  # step[k] compares day k with day k + 1
    expected = np.ones(199)
    for ex_dividend_day in (63, 126, 189):
        expected[ex_dividend_day - 1] = 1.0 - 0.004
    np.testing.assert_allclose(step, expected[:, None] * np.ones((1, 3)), rtol=1e-12)


def test_open_and_close_share_the_day_s_adjustment_factor() -> None:
    panel = generate_panel(no_alpha_params(3, 200), 2)
    factor = panel.adj_close / panel.close
    adjusted_open = panel.open * factor
    overnight = adjusted_open[1:] / panel.adj_close[:-1] - 1.0
    intraday = panel.close[1:] / panel.open[1:] - 1.0
    # Overnight and intraday returns compound to the close-to-close total return.
    np.testing.assert_allclose(
        (1.0 + overnight) * (1.0 + intraday) - 1.0, total_returns(panel), rtol=0, atol=1e-12
    )


def test_no_dividends_means_raw_and_adjusted_closes_agree() -> None:
    params = dataclasses.replace(no_alpha_params(3, 100), dividend_every=0)
    panel = generate_panel(params, 2)
    np.testing.assert_array_equal(panel.close, panel.adj_close)


@pytest.mark.parametrize(
    "change",
    [
        {"n_assets": 1},
        {"n_days": 1},
        {"annual_vol": (0.1, 0.1)},  # wrong length for 3 assets
        {"correlation": 1.0},
        {"correlation": -0.1},
        {"overnight_share": 0.0},
        {"overnight_share": 1.0},
        {"regime_persistence": 1.5},
        {"annual_vol": (0.1, 0.0, 0.1)},
        {"momentum_lookback": 0},
        {"dividend_yield": 1.0},
        {"start_price": 0.0},
    ],
)
def test_invalid_parameters_are_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(no_alpha_params(3, 50), **change)  # type: ignore[arg-type]


def test_control_parameters_make_all_assets_identical() -> None:
    params = no_alpha_params(10, 100)
    assert len(set(params.annual_drift)) == 1
    assert len(set(params.annual_vol)) == 1
    assert params.momentum_strength == 0.0
    assert params.regime_vol_multipliers == (1.0, 1.0)


# --- statistical properties of the no-alpha control ----------------------------------


def test_control_assets_have_the_same_mean_return(control: PricePanel) -> None:
    returns = total_returns(control)
    daily_vol = 0.16 / math.sqrt(TRADING_DAYS_PER_YEAR)
    standard_error = daily_vol / math.sqrt(returns.shape[0])  # of one asset's mean: about 7e-5
    means = returns.mean(axis=0)
    # Every asset within 4 standard errors of the designed 6% a year ...
    assert np.max(np.abs(means - 0.06 / TRADING_DAYS_PER_YEAR)) < 4 * standard_error
    # ... and no two assets further apart than that.
    assert means.max() - means.min() < 4 * standard_error


def test_control_assets_have_the_same_volatility(control: PricePanel) -> None:
    annual_vol = total_returns(control).std(axis=0, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)
    # The standard error of a volatility over 20,000 days is 0.5% of its value.
    np.testing.assert_allclose(annual_vol, 0.16, rtol=0.02)


def test_control_assets_are_equally_correlated(control: PricePanel) -> None:
    correlation = np.corrcoef(total_returns(control), rowvar=False)  # 10 x 10 matrix
    off_diagonal = correlation[~np.eye(10, dtype=bool)]
    # Standard error of a correlation of 0.3 over 20,000 days: about 0.0065.
    np.testing.assert_allclose(off_diagonal, 0.3, atol=0.03)


def test_control_returns_are_not_autocorrelated(control: PricePanel) -> None:
    returns = total_returns(control)
    equal_weight = returns.mean(axis=1)
    limit = 4 / math.sqrt(returns.shape[0])  # 4 standard errors of a zero correlation: 0.028
    for lag in (1, 2, 3, 5, 10, 21):
        assert abs(autocorrelation(equal_weight, lag)) < limit
        assert abs(autocorrelation(returns[:, 0], lag)) < limit


def test_control_has_no_volatility_clustering(control: PricePanel) -> None:
    squared = total_returns(control).mean(axis=1) ** 2
    limit = 4 / math.sqrt(squared.shape[0])
    for lag in (1, 2, 5, 21):
        assert abs(autocorrelation(squared, lag)) < limit


def test_control_has_no_momentum(control: PricePanel) -> None:
    observations = (LONG - 127) * 10
    limit = 4 / math.sqrt(observations)  # about 0.009
    for lookback in (21, 126, 252):
        assert abs(momentum_information_coefficient(control, lookback)) < limit


def test_control_overnight_and_intraday_returns_are_unrelated(control: PricePanel) -> None:
    factor = control.adj_close / control.close
    overnight = (control.open * factor)[1:, 0] / control.adj_close[:-1, 0] - 1.0
    intraday = control.close[1:, 0] / control.open[1:, 0] - 1.0
    limit = 4 / math.sqrt(overnight.shape[0])
    assert abs(float(np.corrcoef(overnight, intraday)[0, 1])) < limit  # same day
    assert abs(float(np.corrcoef(intraday[:-1], overnight[1:])[0, 1])) < limit  # day to next night
    # 30% of each day's variance falls overnight, as the parameters say.
    share = overnight.var() / (overnight.var() + intraday.var())
    assert share == pytest.approx(0.3, abs=0.02)


# --- the demo market has what the control lacks ----------------------------------------


def test_demo_market_has_the_planted_momentum_effect(demo_like: PricePanel) -> None:
    coefficient = momentum_information_coefficient(demo_like, DEMO_PARAMS.momentum_lookback)
    noise = 1 / math.sqrt((LONG - 127) * 8)  # standard error if there were no effect: 0.0025
    assert coefficient > 6 * noise


def test_demo_market_has_volatility_clustering(demo_like: PricePanel) -> None:
    squared = total_returns(demo_like).mean(axis=1) ** 2
    assert autocorrelation(squared, 1) > 10 / math.sqrt(squared.shape[0])


def test_demo_market_assets_differ_in_volatility(demo_like: PricePanel) -> None:
    annual_vol = total_returns(demo_like).std(axis=0, ddof=1)
    assert annual_vol[-1] > 3 * annual_vol[0]
