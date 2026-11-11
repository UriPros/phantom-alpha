"""Turn a strategy into target weights.

    strategy (JSON)  ->  scores (T, N)  ->  target weights (T, N)

The strategy is data and is never executed. `evaluate` walks the validated
expression tree and, for each node, looks its operator up in a fixed
dictionary of numpy functions. There is no eval, no exec, no import and no
attribute access driven by the input: an operator that is not in the
dictionary cannot run.

Time. Each leaf is a point-in-time feature of the engine: row t uses prices up
to the close of day t. Every operator works either element by element or across
the assets of one day, never across days. So row t of the scores, and the
decision in row t of the target weights, depend on days 0..t only. The
look-ahead tests run on hundreds of random strategies to confirm it.

Asset-blindness. Every operation treats the assets alike: reordering the
columns of the panel reorders the columns of the result and changes nothing
else, to the last bit. Sums across assets are taken over the values sorted by
size, so their order in the panel cannot leak in through rounding.

Safe arithmetic. A division by something smaller than 1e-12 in magnitude, and
any result that is not finite, becomes NaN. NaN means "no score": the asset
cannot be held that day. Nothing here can raise on a valid strategy.
"""

import hashlib
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.data.panel import PricePanel
from phantom_alpha.dsl.canonical import canonicalize
from phantom_alpha.dsl.spec import (
    BINARY,
    CONST,
    FEATURE,
    INVERSE_VOL_WINDOW,
    OPS,
    SAFE_DIVISOR,
    UNARY,
)
from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.features import (
    feature_drawdown,
    feature_ret,
    feature_sma_ratio,
    feature_vol,
)
from phantom_alpha.engine.portfolio import rebalance_targets
from phantom_alpha.engine.returns import compute_returns

FloatArray = NDArray[np.float64]

BEHAVIOUR_DECIMALS = 9  # weights are rounded to 1e-9 before the behaviour hash


# --- operators with one operand ----------------------------------------------------------


def _neg(x: FloatArray) -> FloatArray:
    return -x


def _abs(x: FloatArray) -> FloatArray:
    return np.abs(x)


def _sign(x: FloatArray) -> FloatArray:
    return np.sign(x)


def _sum_across_assets(values: FloatArray) -> FloatArray:
    """Sum of each row, ignoring NaN, independent of the order of the columns.

    Each row is sorted first (NaN goes last and is then replaced by 0), and the
    sorted columns are added one by one. The same numbers are therefore added
    in the same order however the assets are arranged in the panel.
    """
    ordered = np.sort(values, axis=1)
    ordered = np.where(np.isnan(ordered), 0.0, ordered)
    total: FloatArray = ordered[:, 0].copy()
    for column in range(1, ordered.shape[1]):
        total = total + ordered[:, column]
    return total


def _cs_rank(x: FloatArray) -> FloatArray:
    """Rank across the assets of each day, scaled to [0, 1]; ties get the average rank.

    For each asset: (number of assets with a smaller value + half the number of
    other assets with the same value) / (number of assets with a value - 1).
    A day with a single value gives it 0.5. Counting is exact, so there is no
    rounding to worry about.
    """
    valid = ~np.isnan(x)
    n_valid = valid.sum(axis=1, keepdims=True)  # shape (T, 1)
    # x[:, :, None] has shape (T, N, 1) and x[:, None, :] has shape (T, 1, N);
    # comparing them compares every asset with every other one on each day.
    # Comparisons with NaN are False, so assets without a value are not counted.
    smaller = (x[:, None, :] < x[:, :, None]).sum(axis=2)
    same = (x[:, None, :] == x[:, :, None]).sum(axis=2)  # includes the asset itself
    position = smaller + 0.5 * (same - 1)
    out = np.full(x.shape, np.nan)
    several = valid & (n_valid >= 2)
    out[several] = (position / np.maximum(n_valid - 1, 1))[several]
    out[valid & (n_valid == 1)] = 0.5
    return out


def _cs_zscore(x: FloatArray) -> FloatArray:
    """(x - mean) / standard deviation, both taken across the assets of each day.

    The standard deviation divides by the number of assets with a value. A day
    with fewer than two values, or on which they do not differ, gives NaN.
    """
    valid = ~np.isnan(x)
    n_valid = valid.sum(axis=1)
    count = np.maximum(n_valid, 1)  # avoids 0/0 on empty days; those are masked below
    mean = _sum_across_assets(x) / count
    centred = x - mean[:, None]
    deviation = np.sqrt(_sum_across_assets(centred * centred) / count)
    usable = (n_valid >= 2) & (deviation > SAFE_DIVISOR)
    out = np.full(x.shape, np.nan)
    np.divide(centred, deviation[:, None], out=out, where=usable[:, None] & valid)
    return out


# --- operators with two operands ---------------------------------------------------------


def _add(a: FloatArray, b: FloatArray) -> FloatArray:
    return a + b


def _sub(a: FloatArray, b: FloatArray) -> FloatArray:
    return a - b


def _mul(a: FloatArray, b: FloatArray) -> FloatArray:
    return a * b


def _div(a: FloatArray, b: FloatArray) -> FloatArray:
    """a / b where |b| >= SAFE_DIVISOR, NaN elsewhere. Never divides by zero."""
    out = np.full(a.shape, np.nan)
    safe = np.abs(b) >= SAFE_DIVISOR  # False where b is NaN
    np.divide(a, b, out=out, where=safe)  # `where` computes only the safe elements
    return out


def _min(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.minimum(a, b)  # NaN if either side is NaN


def _max(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.maximum(a, b)


def _gt(a: FloatArray, b: FloatArray) -> FloatArray:
    out = (a > b).astype(np.float64)  # True -> 1.0, False -> 0.0
    out[np.isnan(a) | np.isnan(b)] = np.nan  # a comparison with "no value" has no answer
    return out


# The whole instruction set of the language: operator name -> function. These
# two dictionaries are the only way a name in a strategy becomes behaviour.
UNARY_FUNCTIONS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "neg": _neg,
    "abs": _abs,
    "sign": _sign,
    "cs_rank": _cs_rank,
    "cs_zscore": _cs_zscore,
}
BINARY_FUNCTIONS: dict[str, Callable[[FloatArray, FloatArray], FloatArray]] = {
    "add": _add,
    "sub": _sub,
    "mul": _mul,
    "div": _div,
    "min": _min,
    "max": _max,
    "gt": _gt,
}


def _only_finite(values: FloatArray) -> FloatArray:
    """Replace infinities by NaN, so that every score is a number or "missing"."""
    return np.where(np.isfinite(values), values, np.nan)


class Interpreter:
    """Evaluates strategies on one panel.

    The leaves (features) are computed on first use and kept, so evaluating
    many strategies on the same panel computes each of the 48 possible
    features at most once. Create one Interpreter per panel.
    """

    def __init__(self, panel: PricePanel) -> None:
        self._panel = panel
        self._returns = compute_returns(panel).close_to_close
        self._features: dict[tuple[str, int, int], FloatArray] = {}

    def _feature(self, name: str, window: int, skip: int = 0) -> FloatArray:
        key = (name, window, skip)
        if key not in self._features:
            adj = self._panel.adj_close
            if name == "ret":
                values = feature_ret(adj, window, skip)
            elif name == "vol":
                values = feature_vol(self._returns, window)
            elif name == "sma_ratio":
                values = feature_sma_ratio(adj, window)
            elif name == "drawdown":
                values = feature_drawdown(adj, window)
            else:  # unreachable for a validated strategy; fail loudly rather than guess
                raise ValueError(f"unknown feature {name!r}")
            values.flags.writeable = False  # shared between strategies: must never change
            self._features[key] = values
        return self._features[key]

    def _evaluate(self, node: JsonObject) -> FloatArray:
        """Scores of one expression node, shape (T, N). Recursion depth <= MAX_DEPTH."""
        op = OPS[node["op"]]
        if op.kind == FEATURE:
            return self._feature(op.name, node["window"], node.get("skip", 0))
        if op.kind == CONST:
            shape = (self._panel.n_days, self._panel.n_assets)
            return np.full(shape, float(node["value"]))
        if op.kind == UNARY:
            return _only_finite(UNARY_FUNCTIONS[op.name](self._evaluate(node["x"])))
        assert op.kind == BINARY
        a = self._evaluate(node["a"])
        b = self._evaluate(node["b"])
        return _only_finite(BINARY_FUNCTIONS[op.name](a, b))

    def scores(self, strategy: JsonObject) -> FloatArray:
        """The signal of a strategy: one score per asset per day, NaN where missing.

        Raises InvalidStrategyError if `strategy` is not valid: nothing that has
        not passed the validator is ever interpreted.
        """
        canonical = canonicalize(strategy)
        # A product of large numbers can overflow to infinity, which numpy
        # reports as a warning. Here it is an expected case, turned into NaN.
        with np.errstate(over="ignore", invalid="ignore"):
            return self._evaluate(canonical["signal"])

    def target_weights(self, strategy: JsonObject) -> FloatArray:
        """Target weights (T, N): row t is the decision after the close of day t."""
        canonical = canonicalize(strategy)
        with np.errstate(over="ignore", invalid="ignore"):
            scores = self._evaluate(canonical["signal"])
        portfolio = canonical["portfolio"]
        volatility = None
        if portfolio["weighting"] == "inverse_vol":
            volatility = self._feature("vol", INVERSE_VOL_WINDOW)
        return rebalance_targets(
            scores,
            k=portfolio["k"],
            every=canonical["rebalance"]["every"],
            volatility=volatility,
            min_score=portfolio["min_score"],
        )


def to_target_weights(strategy: JsonObject, panel: PricePanel) -> FloatArray:
    """Target weights of one strategy on one panel (see Interpreter.target_weights)."""
    return Interpreter(panel).target_weights(strategy)


def behaviour_hash(target_weights: FloatArray, start: int, end: int) -> str:
    """SHA-256 of the decisions in rows [start, end), rounded to 1e-9.

    Two strategies that are written differently but decide exactly the same
    thing every day, such as cs_rank(x) and cs_rank(2 * x), get the same
    behaviour hash, although their canonical hashes differ. The search loop
    uses it to recognise such duplicates.
    """
    rows = np.array(target_weights[start:end], dtype=np.float64)
    rounded = np.round(rows, BEHAVIOUR_DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0
    rounded[np.isnan(rounded)] = np.nan  # one single bit pattern for "no decision"
    hasher = hashlib.sha256()
    hasher.update(f"{rounded.shape[0]}x{rounded.shape[1]}\n".encode())
    hasher.update(rounded.astype("<f8").tobytes())  # "<f8": little-endian 64-bit floats
    return hasher.hexdigest()
