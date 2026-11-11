"""Synthetic price panels: one generator, two uses (PLAN.md sections 5.6 and 5.7).

    demo data        a small market with one weak planted momentum effect, so the
                     offline demo has something to find;
    no-alpha control a market in which, by construction, nothing can be found.

Both come from `generate_panel`, called with different parameters, so the
control cannot differ from the demo by accident: it is the same code with the
planted effect, the volatility regimes and the differences between assets
switched off.

Why the control has no alpha. With `no_alpha_params`:
  - every asset has the same expected return, volatility and correlation with
    every other asset, so no asset is better than another;
  - each day's returns are drawn independently of all earlier days, so the
    past says nothing about the future.
Then no rule based on past prices has a higher expected Sharpe ratio than
holding all assets in equal weights.

Time: the generator builds the panel forward, day by day. The planted effect
for day t is computed from closes up to day t - 1 only, exactly the
information a strategy would have.

Randomness: everything comes from the `seed` argument. Every day draws the
same count of random numbers whatever the parameters, so a parameter change
never shifts the random stream of later days.

Bit-for-bit reproducibility on any machine (D-31). The control datasets are not
stored in git; only their hashes are, and anyone must be able to regenerate
exactly the same numbers. Functions such as exp, log and numpy's normal
sampler may differ in the last bit between processors and system libraries, so
the generator uses none of them. It uses only:
  - uniform random numbers, which numpy builds from integers exactly;
  - addition, subtraction, multiplication, division and square root, which the
    IEEE 754 floating-point standard requires to give the same result everywhere.
A normal shock is therefore the sum of twelve uniforms minus six (the
Irwin-Hall construction): mean 0, variance exactly 1, bell-shaped, bounded at
+-6. Its tails are thinner than a true normal's, which does not matter here:
the control has to be unpredictable, not realistic.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.data.panel import PricePanel

GENERATOR_VERSION = 1
TRADING_DAYS_PER_YEAR = 252
FIRST_SYNTHETIC_DATE = "2000-01-03"  # an arbitrary Monday; synthetic dates carry no meaning


@dataclass(frozen=True)
class SyntheticParams:
    """Everything that defines a synthetic market, apart from the seed."""

    n_assets: int
    n_days: int
    annual_drift: tuple[float, ...]  # expected yearly return of each asset
    annual_vol: tuple[float, ...]  # yearly volatility of each asset
    correlation: float  # correlation between the daily shocks of any two assets
    overnight_share: float  # part of each day's drift and variance that falls overnight
    regime_vol_multipliers: tuple[float, float]  # (calm, turbulent); (1.0, 1.0) = no regimes
    regime_persistence: float  # probability that tomorrow's regime is today's
    momentum_strength: float  # planted effect, in daily return per unit of signal; 0 = none
    momentum_lookback: int  # days of past return the planted signal looks at
    dividend_every: int  # a dividend every this many days; 0 = never
    dividend_yield: float  # fraction of the price paid out at each dividend
    start_price: float

    def __post_init__(self) -> None:
        if self.n_assets < 2 or self.n_days < 2:
            raise ValueError("need at least 2 assets and 2 days")
        if len(self.annual_drift) != self.n_assets or len(self.annual_vol) != self.n_assets:
            raise ValueError("annual_drift and annual_vol need one value per asset")
        if not 0.0 <= self.correlation < 1.0:
            raise ValueError("correlation must be in [0, 1)")
        if not 0.0 < self.overnight_share < 1.0:
            raise ValueError("overnight_share must be strictly between 0 and 1")
        if not 0.0 <= self.regime_persistence <= 1.0:
            raise ValueError("regime_persistence must be a probability")
        if min(self.annual_vol) <= 0.0 or min(self.regime_vol_multipliers) <= 0.0:
            raise ValueError("volatilities and multipliers must be positive")
        if self.momentum_lookback < 1 or self.dividend_every < 0:
            raise ValueError("momentum_lookback must be >= 1 and dividend_every >= 0")
        if not 0.0 <= self.dividend_yield < 1.0 or self.start_price <= 0.0:
            raise ValueError("dividend_yield must be in [0, 1) and start_price positive")

    def as_dict(self) -> dict[str, object]:
        """Plain dict for the snapshot manifest (tuples become lists in JSON)."""
        return asdict(self)


def no_alpha_params(n_assets: int, n_days: int) -> SyntheticParams:
    """Parameters of the no-alpha control: identical assets, independent days."""
    return SyntheticParams(
        n_assets=n_assets,
        n_days=n_days,
        annual_drift=(0.06,) * n_assets,  # (x,) * n repeats the value n times
        annual_vol=(0.16,) * n_assets,
        correlation=0.3,
        overnight_share=0.3,
        regime_vol_multipliers=(1.0, 1.0),
        regime_persistence=1.0,
        momentum_strength=0.0,
        momentum_lookback=126,
        dividend_every=63,
        dividend_yield=0.004,
        start_price=100.0,
    )


def synthetic_assets(n_assets: int) -> tuple[str, ...]:
    """Neutral names: S01, S02, ..."""
    return tuple(f"S{index + 1:02d}" for index in range(n_assets))


UNIFORMS_PER_NORMAL = 12


def _standard_shocks(rng: np.random.Generator, count: int) -> NDArray[np.float64]:
    """`count` shocks with mean 0 and variance 1, each the sum of 12 uniforms minus 6.

    The twelve rows are added one at a time, in a fixed order: floating-point
    addition is not associative, and a fixed order gives fixed bits.
    """
    uniforms = rng.random((UNIFORMS_PER_NORMAL, count))
    total: NDArray[np.float64] = uniforms[0].copy()
    for row in range(1, UNIFORMS_PER_NORMAL):
        total = total + uniforms[row]
    shocks: NDArray[np.float64] = total - 6.0
    return shocks


def generate_panel(params: SyntheticParams, seed: int) -> PricePanel:
    """Generate a synthetic PricePanel. Same parameters and seed, same panel.

    Model, per day t and asset i, in simple returns:

        shock     = sqrt(rho) * market + sqrt(1 - rho) * own        (two unit shocks)
        overnight = share * drift + sqrt(share) * vol * shock_overnight
        intraday  = (1 - share) * drift + sqrt(1 - share) * vol * shock_intraday
        open[t]   = close[t - 1] * (1 + overnight)
        close[t]  = open[t] * (1 + intraday)

    where vol is the asset's daily volatility times the day's regime multiplier
    and drift is the asset's daily drift plus the planted momentum term:

        signal = cross-sectional z-score of the return over the last
                 `momentum_lookback` days, measured at the close of day t - 1,
                 clipped to [-2, 2]
        drift  = base drift + momentum_strength * signal
    """
    rng = np.random.default_rng(seed)  # an independent random stream; no global state
    n_days, n_assets = params.n_days, params.n_assets

    daily_vol = np.array(params.annual_vol) / math.sqrt(TRADING_DAYS_PER_YEAR)
    base_drift = np.array(params.annual_drift) / TRADING_DAYS_PER_YEAR
    common = math.sqrt(params.correlation)
    own = math.sqrt(1.0 - params.correlation)
    share = params.overnight_share
    root_share, root_rest = math.sqrt(share), math.sqrt(1.0 - share)

    adj_open = np.zeros((n_days, n_assets))
    adj_close = np.zeros((n_days, n_assets))
    previous_close = np.full(n_assets, params.start_price)
    regime = 0

    for t in range(n_days):
        # The same draws every day, in the same order, whatever the parameters.
        switch_draw = float(rng.random())
        shocks = _standard_shocks(rng, 2 * n_assets + 2)
        market_overnight, market_intraday = shocks[0], shocks[1]
        own_overnight = shocks[2 : 2 + n_assets]
        own_intraday = shocks[2 + n_assets :]

        if switch_draw > params.regime_persistence:
            regime = 1 - regime
        vol = daily_vol * params.regime_vol_multipliers[regime]

        signal = np.zeros(n_assets)
        if params.momentum_strength != 0.0 and t > params.momentum_lookback:
            # Closes of days t - 1 and t - 1 - lookback: nothing from day t.
            trailing = adj_close[t - 1] / adj_close[t - 1 - params.momentum_lookback] - 1.0
            # math.fsum returns the correctly rounded sum, whatever the order.
            centred = trailing - math.fsum(trailing.tolist()) / n_assets
            spread = math.sqrt(math.fsum((centred * centred).tolist()) / n_assets)
            if spread > 0.0:
                signal = np.clip(centred / spread, -2.0, 2.0)
        drift = base_drift + params.momentum_strength * signal

        shock_overnight = common * market_overnight + own * own_overnight
        shock_intraday = common * market_intraday + own * own_intraday
        overnight = share * drift + root_share * vol * shock_overnight
        intraday = (1.0 - share) * drift + root_rest * vol * shock_intraday

        adj_open[t] = previous_close * (1.0 + overnight)
        adj_close[t] = adj_open[t] * (1.0 + intraday)
        previous_close = adj_close[t]

    if not bool(np.all(adj_open > 0.0)) or not bool(np.all(adj_close > 0.0)):
        raise ValueError("volatility is so high that a price fell to zero; lower annual_vol")

    # Dividends. `factor[t]` is adj_close / raw close on day t: 1 on the last
    # day, and smaller by (1 - yield) before each dividend, which is how a data
    # vendor back-adjusts. Raw prices are the adjusted ones divided by it.
    factor = np.ones(n_days)
    for t in range(n_days - 1, 0, -1):  # walk backwards from the last day
        pays_dividend = params.dividend_every > 0 and t % params.dividend_every == 0
        factor[t - 1] = factor[t] * (1.0 - params.dividend_yield) if pays_dividend else factor[t]
    # factor[:, None] turns shape (T,) into (T, 1) so it divides every column.
    raw_open = adj_open / factor[:, None]
    raw_close = adj_close / factor[:, None]

    first = np.datetime64(FIRST_SYNTHETIC_DATE, "D")
    dates = np.busday_offset(first, np.arange(n_days), roll="forward")  # weekdays only
    return PricePanel(
        dates=dates,
        assets=synthetic_assets(n_assets),
        open=raw_open,
        close=raw_close,
        adj_close=adj_close,
    )
