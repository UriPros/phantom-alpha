"""Draw random strategies: the search space as random search sees it.

`sample_strategy` returns a strategy that is always valid. The way it draws is
part of the experiment's definition: random search is the baseline every LLM
agent is measured against, so its distribution is fixed here, described in
words below, and versioned. Changing any number in this file means a new
SAMPLER_VERSION.

The distribution, version 1.

Signal, built from the root down. At each position, as long as there is room
(depth and node limits of spec.py):
    35%  an operator with two operands, drawn uniformly from the seven
    35%  an operator with one operand, drawn uniformly from the five
    30%  a leaf
  When there is no room for two operands the choice is between one operand and
  a leaf, and at the depth limit it is always a leaf.
  A leaf is one of the four features, uniformly, with its window drawn
  uniformly from the eight allowed windows and, for `ret`, its skip uniformly
  from the three allowed skips.
  A constant appears only as the second operand of a two-operand operator,
  with probability 25%; its value is uniform over the 81 grid values. So the
  signal always contains at least one feature and is never a bare constant.

Portfolio: k uniform from 1 to 5; weighting "equal" or "inverse_vol" with equal
probability; min_score null with probability 80%, exactly 0 with probability
15%, and uniform over the 81 grid values with probability 5%.

Rebalance: every 1, 5 or 21 days, uniformly.

Why min_score is not simply uniform. A threshold only does something if it
lies inside the range of the scores, and the scores of most signals are far
smaller than the grid: a return is of the order of 0.1, a daily volatility of
0.01, while the grid runs from -2 to 2. Drawn uniformly, a threshold is nearly
always either below every score (it does nothing) or above every score (the
strategy never invests). Zero is the one threshold that means the same for
every signal whatever its scale ("hold an asset only if its score is
positive"), so it gets most of the threshold probability; the full grid keeps
a share so that every valid threshold can still be drawn.

Measured on the synthetic demo data, 6,000 draws: a strategy never holds
anything in 1% of the draws without a threshold, 18% of those with threshold 0
(mostly signals that cannot be positive, such as a drawdown) and 36% of those
with a threshold from the grid. With the shares above about 5% of random
strategies are dead; with a uniform threshold on 30% of the strategies, the
first version, it was 11%.

Nothing in the distribution was tuned on market data. It is uniform wherever
there is no structural reason for anything else, and the reasons given are
about the shape of the language, checked on synthetic data only. A sloppier
sampler would not be neutral: it would waste random search's attempts and
make the LLM agents look better than they are.

Randomness comes only from the `random.Random` object passed in, and only
through its random() method, whose sequence for a given seed Python guarantees
to keep across versions.
"""

import random
from collections.abc import Sequence
from typing import TypeVar

from phantom_alpha.dsl.spec import (
    BINARY_OPS,
    DSL_VERSION,
    FEATURE_OPS,
    K_MAX,
    K_MIN,
    MAX_DEPTH,
    MAX_NODES,
    OPS,
    REBALANCE_EVERY,
    SKIPS,
    UNARY_OPS,
    WEIGHTINGS,
    WINDOWS,
    const_grid,
)
from phantom_alpha.dsl.validate import JsonObject

SAMPLER_VERSION = 1

P_BINARY = 0.35
P_UNARY = 0.35  # the remaining 0.30 is a leaf
P_CONST_OPERAND = 0.25
P_MIN_SCORE_ZERO = 0.15
P_MIN_SCORE_ANY = 0.05  # the remaining 0.80 is no threshold

T = TypeVar("T")  # a placeholder type: _pick returns whatever type the sequence holds


def _pick(rng: random.Random, options: Sequence[T]) -> T:
    """One element of `options`, each equally likely."""
    return options[int(rng.random() * len(options))]


def _feature(rng: random.Random) -> JsonObject:
    name = _pick(rng, FEATURE_OPS)
    node: JsonObject = {"op": name, "window": _pick(rng, WINDOWS)}
    if "skip" in OPS[name].params:
        node["skip"] = _pick(rng, SKIPS)
    return node


def _expression(rng: random.Random, depth_left: int, nodes_left: int) -> tuple[JsonObject, int]:
    """A random expression within the given room. Returns it with its node count."""
    room_for_one = depth_left >= 2 and nodes_left >= 2
    room_for_two = depth_left >= 2 and nodes_left >= 3
    draw = rng.random()

    if room_for_two and draw < P_BINARY:
        name = _pick(rng, BINARY_OPS)
        # The first operand may use everything except this node and one node for the second.
        a, used_a = _expression(rng, depth_left - 1, nodes_left - 2)
        if rng.random() < P_CONST_OPERAND:
            b: JsonObject = {"op": "const", "value": _pick(rng, const_grid())}
            used_b = 1
        else:
            b, used_b = _expression(rng, depth_left - 1, nodes_left - 1 - used_a)
        return {"op": name, "a": a, "b": b}, 1 + used_a + used_b

    if room_for_one and draw < P_BINARY + P_UNARY:
        x, used = _expression(rng, depth_left - 1, nodes_left - 1)
        return {"op": _pick(rng, UNARY_OPS), "x": x}, 1 + used

    return _feature(rng), 1


def sample_strategy(rng: random.Random) -> JsonObject:
    """A random valid strategy, drawn as described at the top of this file."""
    signal, _ = _expression(rng, MAX_DEPTH, MAX_NODES)
    draw = rng.random()
    min_score: float | None = None
    if draw < P_MIN_SCORE_ZERO:
        min_score = 0.0
    elif draw < P_MIN_SCORE_ZERO + P_MIN_SCORE_ANY:
        min_score = _pick(rng, const_grid())
    return {
        "dsl_version": DSL_VERSION,
        "signal": signal,
        "portfolio": {
            "type": "top_k",
            "k": K_MIN + int(rng.random() * (K_MAX - K_MIN + 1)),
            "weighting": _pick(rng, WEIGHTINGS),
            "min_score": min_score,
        },
        "rebalance": {"every": _pick(rng, REBALANCE_EVERY)},
    }
