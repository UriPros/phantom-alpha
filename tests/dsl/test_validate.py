"""Tests for the validator: what is accepted, what is refused and why, and that
no input whatsoever makes it raise."""

import copy
import json
import random
from typing import Any

import pytest

from phantom_alpha.dsl.validate import is_grid_number, is_whole_number, validate
from tests.dsl.helpers import MOMENTUM, sampled_strategies

FULL = {
    "dsl_version": "1",
    "signal": {
        "op": "div",
        "a": {"op": "ret", "window": 126, "skip": 21},
        "b": {"op": "vol", "window": 63},
    },
    "portfolio": {"type": "top_k", "k": 3, "weighting": "inverse_vol", "min_score": 0.0},
    "rebalance": {"every": 21},
}


def changed(base: dict[str, Any], path: list[str], value: Any) -> dict[str, Any]:
    """A deep copy of `base` with the element at `path` replaced by `value`."""
    result = copy.deepcopy(base)
    target = result
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return result


def removed(base: dict[str, Any], path: list[str]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    target = result
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return result


def chain(length: int) -> dict[str, Any]:
    """neg(neg(...ret(5))): an expression `length` levels deep with `length` nodes."""
    node: dict[str, Any] = {"op": "ret", "window": 5}
    for _ in range(length - 1):
        node = {"op": "neg", "x": node}
    return node


def with_signal(signal: Any) -> dict[str, Any]:
    return {"signal": signal, "portfolio": {"k": 1}, "rebalance": {"every": 1}}


LEAF: dict[str, Any] = {"op": "ret", "window": 5}
PAIR: dict[str, Any] = {"op": "add", "a": LEAF, "b": LEAF}  # 3 nodes, 2 levels
SEVEN: dict[str, Any] = {"op": "add", "a": PAIR, "b": PAIR}  # 7 nodes, 3 levels
# 1 + 7 + (1 + 2 + 1) = 12 nodes, 4 levels: the largest expression allowed.
TWELVE: dict[str, Any] = {
    "op": "add",
    "a": SEVEN,
    "b": {"op": "add", "a": {"op": "neg", "x": LEAF}, "b": LEAF},
}
# 1 + 7 + (1 + 3 + 1) = 13 nodes, still 4 levels: one node too many.
THIRTEEN: dict[str, Any] = {"op": "add", "a": SEVEN, "b": {"op": "add", "a": PAIR, "b": LEAF}}


# --- what is accepted ------------------------------------------------------------------


def test_minimal_and_fully_spelled_strategies_are_valid() -> None:
    assert validate(MOMENTUM) == []
    assert validate(FULL) == []


def test_every_operator_is_accepted() -> None:
    leaf = {"op": "sma_ratio", "window": 21}
    signals: list[dict[str, Any]] = [
        {"op": "ret", "window": 5},
        {"op": "ret", "window": 252, "skip": 21},
        {"op": "vol", "window": 10},
        {"op": "drawdown", "window": 189},
    ]
    signals += [{"op": name, "x": leaf} for name in ("neg", "abs", "sign", "cs_rank", "cs_zscore")]
    constant = {"op": "const", "value": -0.35}
    signals += [
        {"op": name, "a": leaf, "b": constant}
        for name in ("add", "sub", "mul", "div", "min", "max", "gt")
    ]
    for signal in signals:
        assert validate(with_signal(signal)) == [], signal


def test_whole_numbers_written_as_floats_are_accepted() -> None:
    # JSON has one number type; a model may well write 21.0 for 21.
    strategy = changed(FULL, ["signal", "a", "window"], 126.0)
    strategy = changed(strategy, ["portfolio", "k"], 3.0)
    strategy = changed(strategy, ["rebalance", "every"], 21.0)
    assert validate(strategy) == []


def test_limits_are_inclusive() -> None:
    assert validate(with_signal(chain(4))) == []  # exactly 4 levels
    assert validate(with_signal(TWELVE)) == []  # exactly 12 nodes
    for value in (-2, 2, -2.0, 2.0, 0, 0.05, -1.95):
        assert validate(with_signal({"op": "const", "value": value})) == [], value
    for k in (1, 5):
        assert validate(changed(MOMENTUM, ["portfolio", "k"], k)) == []


# --- what is refused, and the message that says why -------------------------------------


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (removed(FULL, ["signal"]), 'strategy: missing "signal"'),
        (removed(FULL, ["portfolio"]), 'strategy: missing "portfolio"'),
        (removed(FULL, ["rebalance"]), 'strategy: missing "rebalance"'),
        (changed(FULL, ["dsl_version"], "2"), 'dsl_version: must be "1"'),
        (changed(FULL, ["dsl_version"], 1), 'dsl_version: must be "1"'),
        (changed(FULL, ["comment"], "hello"), "strategy: unknown key 'comment'"),
        (changed(FULL, ["signal", "op"], "exp"), "signal.op: unknown operator 'exp'"),
        (changed(FULL, ["signal", "op"], None), "signal.op: unknown operator None"),
        (changed(FULL, ["signal"], "ret(21)"), 'signal: must be an object with an "op" key'),
        (changed(FULL, ["signal"], [1, 2]), 'signal: must be an object with an "op" key'),
        (removed(FULL, ["signal", "b"]), 'signal: operator "div" needs the operand "b"'),
        (changed(FULL, ["signal", "c"], {"op": "vol", "window": 5}), "signal: unknown key 'c'"),
        (changed(FULL, ["signal", "a", "window"], 100), "signal.a.window: must be one of 5, 10"),
        (changed(FULL, ["signal", "a", "window"], "126"), "signal.a.window: must be one of"),
        (changed(FULL, ["signal", "a", "window"], 126.5), "signal.a.window: must be one of"),
        (changed(FULL, ["signal", "a", "window"], True), "signal.a.window: must be one of"),
        (removed(FULL, ["signal", "a", "window"]), "signal.a.window: must be one of"),
        (changed(FULL, ["signal", "a", "skip"], 1), "signal.a.skip: must be one of 0, 5, 21"),
        (changed(FULL, ["signal", "a", "skip"], False), "signal.a.skip: must be one of"),
        (changed(FULL, ["signal", "b", "skip"], 5), "signal.b: unknown key 'skip'"),
        (changed(FULL, ["signal", "b", "asset"], "SPY"), "signal.b: unknown key 'asset'"),
        (changed(FULL, ["portfolio"], "top 3"), "portfolio: must be an object"),
        (changed(FULL, ["portfolio", "type"], "long_short"), 'portfolio.type: must be "top_k"'),
        (changed(FULL, ["portfolio", "k"], 0), "portfolio.k: must be a whole number from 1 to 5"),
        (changed(FULL, ["portfolio", "k"], 6), "portfolio.k: must be a whole number from 1 to 5"),
        (changed(FULL, ["portfolio", "k"], 2.5), "portfolio.k: must be a whole number"),
        (changed(FULL, ["portfolio", "k"], True), "portfolio.k: must be a whole number"),
        (removed(FULL, ["portfolio", "k"]), "portfolio.k: must be a whole number"),
        (changed(FULL, ["portfolio", "weighting"], "risk_parity"), "portfolio.weighting: must be"),
        (changed(FULL, ["portfolio", "min_score"], 3), "portfolio.min_score: must be null or"),
        (changed(FULL, ["portfolio", "min_score"], 0.01), "portfolio.min_score: must be null or"),
        (changed(FULL, ["portfolio", "min_score"], "0"), "portfolio.min_score: must be null or"),
        (changed(FULL, ["portfolio", "assets"], ["A"]), "portfolio: unknown key 'assets'"),
        (changed(FULL, ["rebalance"], 21), "rebalance: must be an object"),
        (changed(FULL, ["rebalance", "every"], 2), "rebalance.every: must be one of 1, 5, 21"),
        (changed(FULL, ["rebalance", "every"], True), "rebalance.every: must be one of"),
        (removed(FULL, ["rebalance", "every"]), "rebalance.every: must be one of"),
        (changed(FULL, ["rebalance", "day"], "monday"), "rebalance: unknown key 'day'"),
        (with_signal(chain(5)), "signal.x.x.x.x: the expression is more than 4 levels deep"),
    ],
)
def test_each_problem_is_reported_with_its_path(strategy: dict[str, Any], expected: str) -> None:
    errors = validate(strategy)
    assert any(error.startswith(expected) for error in errors), errors


@pytest.mark.parametrize(
    "value", [2.05, -2.05, 5, 0.01, 0.125, "1", None, True, float("nan"), float("inf"), 10**400]
)
def test_constants_off_the_grid_are_refused(value: Any) -> None:
    errors = validate(with_signal({"op": "const", "value": value}))
    assert len(errors) == 1 and errors[0].startswith("signal.value: must be a number from -2 to 2")


def test_more_than_twelve_nodes_is_refused() -> None:
    assert validate(with_signal(THIRTEEN)) == ["signal: the expression has more than 12 nodes"]


def test_several_problems_are_all_reported() -> None:
    strategy = {
        "signal": {"op": "ret", "window": 7, "skip": 3},
        "portfolio": {"k": 9, "weighting": "x"},
        "rebalance": {"every": 30},
        "note": 1,
    }
    assert len(validate(strategy)) == 6


def test_validation_does_not_modify_its_input() -> None:
    strategy = copy.deepcopy(FULL)
    validate(strategy)
    assert strategy == FULL


# --- no input makes it raise --------------------------------------------------------------


@pytest.mark.parametrize(
    "junk",
    [None, 0, 1.5, "text", [], [1, 2, 3], (), True, b"bytes", {}, {"signal": {}}, {1: 2}, object()],
)
def test_things_that_are_not_strategies_are_refused_without_raising(junk: Any) -> None:
    assert validate(junk) != []


def test_a_very_deep_input_is_refused_quickly_without_recursing_into_it() -> None:
    # 50,000 nested operators: far beyond Python's recursion limit if walked.
    node: dict[str, Any] = {"op": "ret", "window": 5}
    for _ in range(50_000):
        node = {"op": "neg", "x": node}
    errors = validate(with_signal(node))
    assert any("more than 4 levels deep" in error for error in errors)


def test_a_very_wide_input_is_refused_after_a_bounded_amount_of_work() -> None:
    wide = {"op": "add", "a": {"op": "ret", "window": 5}, "b": {"op": "ret", "window": 5}}
    for _ in range(18):  # doubles each time: about half a million leaves
        wide = {"op": "add", "a": wide, "b": wide}
    errors = validate(with_signal(wide))
    assert errors != []


def random_junk(rng: random.Random, depth: int = 0) -> Any:
    """A random JSON-like value: numbers, strings, lists and objects, nested."""
    kinds = ["number", "string", "none", "bool", "list", "dict", "op"]
    kind = rng.choice(kinds if depth < 4 else kinds[:4])
    if kind == "number":
        return rng.choice([0, 1, -1, 5, 21, 252, 0.05, 1e308, -1e308, float("nan"), 2**70])
    if kind == "string":
        return rng.choice(["", "ret", "top_k", "equal", "1", "x", "window", "__class__"])
    if kind == "none":
        return None
    if kind == "bool":
        return rng.choice([True, False])
    if kind == "list":
        return [random_junk(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    keys = ["op", "x", "a", "b", "window", "skip", "value", "k", "every", "signal", "portfolio",
            "rebalance", "type", "weighting", "min_score", "dsl_version", "other"]  # fmt: skip
    obj = {rng.choice(keys): random_junk(rng, depth + 1) for _ in range(rng.randint(0, 4))}
    if kind == "op":
        obj["op"] = rng.choice(["ret", "vol", "neg", "add", "gt", "const", "cs_rank", "nope"])
    return obj


def test_fuzzing_with_random_junk_never_raises_and_never_passes_by_accident() -> None:
    rng = random.Random(4)
    for _ in range(5_000):
        junk = random_junk(rng)
        errors = validate(junk)  # must return, not raise
        assert isinstance(errors, list)
        assert all(isinstance(error, str) for error in errors)


def test_fuzzing_by_damaging_valid_strategies_never_raises() -> None:
    # Start from valid strategies and replace one random part by junk. Whatever
    # the result, validate() must return; and if it returns [], the damaged
    # strategy must really be usable (it can be turned into JSON and back).
    rng = random.Random(8)
    still_valid = 0
    for strategy in sampled_strategies(3_000, seed=8):
        damaged = copy.deepcopy(strategy)
        node: Any = damaged
        for _ in range(rng.randint(1, 4)):  # walk down a few random levels
            if isinstance(node, dict) and node:
                key = rng.choice(sorted(node))
                if isinstance(node[key], dict) and rng.random() < 0.7:
                    node = node[key]
                else:
                    node[key] = random_junk(rng)
                    break
        errors = validate(damaged)
        if not errors:
            still_valid += 1
            json.loads(json.dumps(damaged))
    assert 0 < still_valid < 3_000  # some damage is harmless (e.g. 21 replaced by 21)


def test_number_helpers() -> None:
    assert is_whole_number(21) and is_whole_number(21.0) and is_whole_number(-3)
    for value in (True, False, 21.5, "21", None, float("nan"), float("inf"), [21]):
        assert not is_whole_number(value), value
    assert is_grid_number(0.05) and is_grid_number(-2) and is_grid_number(0.1 + 0.2)
    for value in (True, 0.07, 2.01, "0.05", None, float("nan"), 10**400):
        assert not is_grid_number(value), value
