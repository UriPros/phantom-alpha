"""The strategy language, written down as data. Version 1, frozen in milestone M4.

Everything that defines the language is in the tables of this file: which
operators exist, which parameter values are allowed, how large an expression
may be. The validator reads these tables to decide what is valid, the sampler
reads them to draw random strategies, and the text shown to the LLM agents is
generated from them (spec_text below). There is one source, so the grammar
that is described, the grammar that is enforced and the grammar that random
search explores cannot drift apart.

A strategy is a JSON object:

    {
      "dsl_version": "1",
      "signal":    <expression>,         one score per asset per day
      "portfolio": {"type": "top_k", "k": 3, "weighting": "equal", "min_score": null},
      "rebalance": {"every": 21}
    }

The language has no way to name an asset, a date or a price level. The same
expression is applied to every asset, and the portfolio rule depends on the
scores only (engine/portfolio.py). That is the project's main defence against
a model that remembers market history (decision D-10).

Changing anything in this file changes the search space, and so changes what
every experiment means. After M4 it requires a new DSL_VERSION.
"""

from dataclasses import dataclass

DSL_VERSION = "1"

# --- allowed parameter values -------------------------------------------------------
WINDOWS = (5, 10, 21, 42, 63, 126, 189, 252)  # trading days: a week ... a year
SKIPS = (0, 5, 21)  # for `ret`: leave out the most recent days
CONST_MIN = -2.0
CONST_MAX = 2.0
CONST_STEPS_PER_UNIT = 20  # constants lie on a grid of 1/20 = 0.05
K_MIN = 1
K_MAX = 5
REBALANCE_EVERY = (1, 5, 21)  # daily, weekly, monthly, in trading days
WEIGHTINGS = ("equal", "inverse_vol")
PORTFOLIO_TYPES = ("top_k",)
INVERSE_VOL_WINDOW = 63  # the volatility used by "inverse_vol" weighting

# --- size limits ----------------------------------------------------------------------
MAX_DEPTH = 4  # a leaf alone has depth 1
MAX_NODES = 12  # every operator and every leaf counts as one node

# --- safe arithmetic --------------------------------------------------------------------
SAFE_DIVISOR = 1e-12  # dividing by something smaller in magnitude gives "missing"

# The longest look-back any leaf can have: ret(252, skip=21). Equal to the
# warm-up of the datasets, so every leaf has a value on every scored day.
MAX_LOOKBACK = max(WINDOWS) + max(SKIPS)

FEATURE = "feature"
CONST = "const"
UNARY = "unary"
BINARY = "binary"


@dataclass(frozen=True)
class OpSpec:
    """One operator of the language."""

    name: str
    kind: str  # FEATURE, CONST, UNARY or BINARY
    params: tuple[str, ...]  # names of its numeric parameters
    commutative: bool  # True if swapping its two operands changes nothing
    meaning: str  # one line, shown to the agents and in docs/DSL.md


_OPS = (
    OpSpec("ret", FEATURE, ("window", "skip"), False,
           "total return over `window` days, ending `skip` days ago (skip defaults to 0)"),
    OpSpec("vol", FEATURE, ("window",), False,
           "standard deviation of the last `window` daily returns"),
    OpSpec("sma_ratio", FEATURE, ("window",), False,
           "price divided by its `window`-day average, minus 1"),
    OpSpec("drawdown", FEATURE, ("window",), False,
           "price divided by its highest close of the last `window` days, minus 1 (0 or negative)"),
    OpSpec("const", CONST, ("value",), False, "the same number for every asset and day"),
    OpSpec("neg", UNARY, (), False, "minus x"),
    OpSpec("abs", UNARY, (), False, "absolute value of x"),
    OpSpec("sign", UNARY, (), False, "-1, 0 or 1 according to the sign of x"),
    OpSpec("cs_rank", UNARY, (), False,
           "rank of x among the assets on that day, from 0 (lowest) to 1 (highest); "
           "equal values get equal ranks"),
    OpSpec("cs_zscore", UNARY, (), False,
           "x minus its average across the assets on that day, divided by its standard "
           "deviation across them"),
    OpSpec("add", BINARY, (), True, "a + b"),
    OpSpec("sub", BINARY, (), False, "a - b"),
    OpSpec("mul", BINARY, (), True, "a * b"),
    OpSpec("div", BINARY, (), False, "a / b; missing where b is (almost) zero"),
    OpSpec("min", BINARY, (), True, "the smaller of a and b"),
    OpSpec("max", BINARY, (), True, "the larger of a and b"),
    OpSpec("gt", BINARY, (), False, "1 where a is greater than b, otherwise 0"),
)  # fmt: skip
OPS: dict[str, OpSpec] = {op.name: op for op in _OPS}

FEATURE_OPS = tuple(op.name for op in _OPS if op.kind == FEATURE)
UNARY_OPS = tuple(op.name for op in _OPS if op.kind == UNARY)
BINARY_OPS = tuple(op.name for op in _OPS if op.kind == BINARY)

CHILD_KEYS = {FEATURE: (), CONST: (), UNARY: ("x",), BINARY: ("a", "b")}


def const_grid() -> tuple[float, ...]:
    """Every allowed constant, in increasing order: -2.0, -1.95, ..., 2.0."""
    first = round(CONST_MIN * CONST_STEPS_PER_UNIT)
    last = round(CONST_MAX * CONST_STEPS_PER_UNIT)
    return tuple(step / CONST_STEPS_PER_UNIT for step in range(first, last + 1))


def snap_to_grid(value: float) -> float:
    """The grid constant nearest to `value`, written in one canonical way.

    Adding 0.0 turns the floating-point value "-0.0" into "0.0", so that zero
    has a single spelling.
    """
    return round(value * CONST_STEPS_PER_UNIT) / CONST_STEPS_PER_UNIT + 0.0


def _list(values: tuple[object, ...]) -> str:
    return ", ".join(str(value) for value in values)


def spec_text() -> str:
    """The description of the language that is shown to the LLM agents.

    Generated from the tables above. It says what can be written, not what the
    task is: costs, objective and feedback belong to the prompt (milestone M6).
    """
    step = 1 / CONST_STEPS_PER_UNIT
    lines = [
        f"STRATEGY LANGUAGE (version {DSL_VERSION})",
        "",
        "A strategy is one JSON object with these keys:",
        '  "signal":    an expression giving one score per asset per day',
        '  "portfolio": how the scores become a long-only portfolio',
        '  "rebalance": how often the portfolio is rebuilt',
        "",
        'Expressions. Every node is a JSON object with an "op" key.',
        "Leaves, computed separately for each asset from prices up to the close of the day:",
    ]
    for name in FEATURE_OPS:
        params = ",".join(f'"{p}":{p[0].upper()}' for p in OPS[name].params)
        lines.append(f'  {{"op":"{name}",{params}}}  {OPS[name].meaning}')
    lines.append(f'  {{"op":"const","value":C}}  {OPS["const"].meaning}')
    lines.append("One operand:")
    for name in UNARY_OPS:
        lines.append(f'  {{"op":"{name}","x":E}}  {OPS[name].meaning}')
    lines.append("Two operands:")
    for name in BINARY_OPS:
        lines.append(f'  {{"op":"{name}","a":E,"b":E}}  {OPS[name].meaning}')
    lines += [
        "",
        "Allowed values:",
        f"  window W: one of {_list(WINDOWS)} (trading days)",
        f"  skip S: one of {_list(SKIPS)}",
        f"  const C: from {CONST_MIN:g} to {CONST_MAX:g} in steps of {step:g}",
        f"  an expression may be at most {MAX_DEPTH} levels deep and have at most "
        f"{MAX_NODES} nodes in total",
        "  any other key, operator or value makes the strategy invalid",
        "",
        "Missing scores: a division by (almost) zero, or a cross-sectional operator on a day",
        "when the assets do not differ, gives a missing score. An asset with a missing score",
        "is not held.",
        "",
        'Portfolio: {"type":"top_k","k":K,"weighting":WEIGHTING,"min_score":M}',
        f"  K: {K_MIN} to {K_MAX}. The portfolio has K slots of equal size and holds the K "
        "assets with the",
        "  highest scores. Assets with exactly equal scores share slots equally.",
        '  WEIGHTING: "equal" (default), or "inverse_vol": the invested amount is divided in '
        "proportion",
        f"  to 1 / (volatility over {INVERSE_VOL_WINDOW} days), so calmer assets get more.",
        f"  M: null (default), or a number from {CONST_MIN:g} to {CONST_MAX:g} in steps of "
        f"{step:g}: only assets whose",
        "  score is above M can be held; slots left empty stay in cash.",
        "",
        f'Rebalance: {{"every":N}} with N one of {_list(REBALANCE_EVERY)} trading days. '
        "Between rebalancing",
        "  days nothing is traded.",
        "",
        "The language cannot refer to a particular asset, date or price level.",
    ]
    return "\n".join(lines) + "\n"
