"""Shared tools for the DSL tests."""

import dataclasses
import random
from functools import cache

import numpy as np

from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.synthetic import generate_panel, no_alpha_params
from phantom_alpha.dsl.sample import sample_strategy
from phantom_alpha.dsl.validate import JsonObject

# The 12-1 momentum baseline, written in the language with every default left out.
MOMENTUM: JsonObject = {
    "signal": {"op": "ret", "window": 252, "skip": 21},
    "portfolio": {"k": 3},
    "rebalance": {"every": 21},
}


# @cache remembers the result for each argument, so a panel is generated once
# however many tests ask for it.
@cache
def dsl_panel(seed: int = 1, n_days: int = 330, n_assets: int = 5) -> PricePanel:
    """A random market long enough for every leaf of the language to have values.

    The longest look-back is 273 days, so a 330-day panel has 57 days on which
    every feature exists. Dividends every 40 days make adj_close differ from close.
    """
    params = dataclasses.replace(
        no_alpha_params(n_assets, n_days), dividend_every=40, dividend_yield=0.01
    )
    return generate_panel(params, seed)


def sampled_strategies(count: int, seed: int) -> list[JsonObject]:
    rng = random.Random(seed)
    return [sample_strategy(rng) for _ in range(count)]


def reordered(panel: PricePanel, order: np.ndarray) -> PricePanel:
    """The same market with its assets in a different order (and renamed accordingly)."""
    return PricePanel(
        dates=panel.dates,
        assets=tuple(panel.assets[i] for i in order),
        open=panel.open[:, order],
        close=panel.close[:, order],
        adj_close=panel.adj_close[:, order],
    )
