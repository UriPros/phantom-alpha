"""Decide whether an object is a valid strategy, and say why not.

`validate` is the gate between the outside world and the engine. Its input may
be anything: the reply of a language model, a hand-written file, garbage. So it
makes no assumption about what it is given, never raises, and never evaluates
anything: it only compares the object with the tables in spec.py.

It returns a list of messages, one per problem, each starting with the path of
the offending part ("signal.a.window: ..."). An empty list means valid. The
messages are written to be fed back to an agent, so they say what is allowed.

Bounded work: an expression is abandoned as soon as it is too deep or has too
many nodes, so even a huge or deeply nested input is rejected quickly.
"""

import math
from typing import Any

from phantom_alpha.dsl.spec import (
    CHILD_KEYS,
    CONST,
    CONST_MAX,
    CONST_MIN,
    CONST_STEPS_PER_UNIT,
    DSL_VERSION,
    FEATURE,
    K_MAX,
    K_MIN,
    MAX_DEPTH,
    MAX_NODES,
    OPS,
    PORTFOLIO_TYPES,
    REBALANCE_EVERY,
    SKIPS,
    WEIGHTINGS,
    WINDOWS,
)

# A strategy as parsed from JSON. `Any` means "not checked by mypy": correct
# here, because checking these values is exactly this module's job.
JsonObject = dict[str, Any]

GRID_TOLERANCE = 1e-9


def is_whole_number(value: object) -> bool:
    """True for 21 and for 21.0, false for True, 21.5, "21", NaN and anything else.

    `bool` is excluded explicitly: in Python True is an int equal to 1.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def is_grid_number(value: object) -> bool:
    """True for a number between CONST_MIN and CONST_MAX that lies on the 0.05 grid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if not CONST_MIN <= value <= CONST_MAX:  # also safe for integers too large for a float
        return False
    steps = float(value) * CONST_STEPS_PER_UNIT
    return abs(steps - round(steps)) < GRID_TOLERANCE


def _one_of(values: tuple[object, ...]) -> str:
    return "one of " + ", ".join(str(value) for value in values)


class _Checker:
    """Collects the problems found while walking one strategy."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.nodes = 0

    def unknown_keys(self, obj: dict[Any, Any], allowed: tuple[str, ...], path: str) -> None:
        for key in obj:
            if key not in allowed:
                self.errors.append(f"{path}: unknown key {str(key)!r}; allowed keys: {allowed}")

    def expression(self, node: object, path: str, depth: int) -> None:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            return  # reported once, by validate()
        if depth > MAX_DEPTH:
            self.errors.append(f"{path}: the expression is more than {MAX_DEPTH} levels deep")
            return
        if not isinstance(node, dict):
            self.errors.append(f'{path}: must be an object with an "op" key')
            return
        name = node.get("op")
        if not isinstance(name, str) or name not in OPS:
            self.errors.append(f"{path}.op: unknown operator {name!r}; allowed: {', '.join(OPS)}")
            return
        op = OPS[name]
        children = CHILD_KEYS[op.kind]
        self.unknown_keys(node, ("op", *op.params, *children), path)

        if op.kind == FEATURE:
            if not is_whole_number(node.get("window")) or node["window"] not in WINDOWS:
                self.errors.append(f"{path}.window: must be {_one_of(WINDOWS)}")
            if "skip" in op.params and "skip" in node:
                if not is_whole_number(node["skip"]) or node["skip"] not in SKIPS:
                    self.errors.append(f"{path}.skip: must be {_one_of(SKIPS)}")
        elif op.kind == CONST:
            if not is_grid_number(node.get("value")):
                self.errors.append(
                    f"{path}.value: must be a number from {CONST_MIN:g} to {CONST_MAX:g} "
                    f"in steps of {1 / CONST_STEPS_PER_UNIT:g}"
                )
        for key in children:
            if key not in node:
                self.errors.append(f'{path}: operator "{name}" needs the operand "{key}"')
            else:
                self.expression(node[key], f"{path}.{key}", depth + 1)

    def portfolio(self, obj: object, path: str) -> None:
        if not isinstance(obj, dict):
            self.errors.append(f"{path}: must be an object")
            return
        self.unknown_keys(obj, ("type", "k", "weighting", "min_score"), path)
        if "type" in obj and obj["type"] not in PORTFOLIO_TYPES:
            self.errors.append(f'{path}.type: must be "top_k"')
        if not is_whole_number(obj.get("k")) or not K_MIN <= obj["k"] <= K_MAX:
            self.errors.append(f"{path}.k: must be a whole number from {K_MIN} to {K_MAX}")
        if "weighting" in obj and obj["weighting"] not in WEIGHTINGS:
            self.errors.append(f"{path}.weighting: must be {_one_of(WEIGHTINGS)}")
        if obj.get("min_score") is not None and not is_grid_number(obj["min_score"]):
            self.errors.append(
                f"{path}.min_score: must be null or a number from {CONST_MIN:g} to "
                f"{CONST_MAX:g} in steps of {1 / CONST_STEPS_PER_UNIT:g}"
            )

    def rebalance(self, obj: object, path: str) -> None:
        if not isinstance(obj, dict):
            self.errors.append(f"{path}: must be an object")
            return
        self.unknown_keys(obj, ("every",), path)
        if not is_whole_number(obj.get("every")) or obj["every"] not in REBALANCE_EVERY:
            self.errors.append(f"{path}.every: must be {_one_of(REBALANCE_EVERY)}")


def validate(obj: object) -> list[str]:
    """Problems that stop `obj` from being a valid strategy; [] if there are none.

    Never raises, whatever `obj` is.
    """
    if not isinstance(obj, dict):
        return ["strategy: must be a JSON object"]
    check = _Checker()
    check.unknown_keys(obj, ("dsl_version", "signal", "portfolio", "rebalance"), "strategy")
    if "dsl_version" in obj and obj["dsl_version"] != DSL_VERSION:
        check.errors.append(f'dsl_version: must be "{DSL_VERSION}"')

    if "signal" not in obj:
        check.errors.append('strategy: missing "signal"')
    else:
        check.expression(obj["signal"], "signal", depth=1)
        if check.nodes > MAX_NODES:
            check.errors.append(f"signal: the expression has more than {MAX_NODES} nodes")

    if "portfolio" not in obj:
        check.errors.append('strategy: missing "portfolio"')
    else:
        check.portfolio(obj["portfolio"], "portfolio")

    if "rebalance" not in obj:
        check.errors.append('strategy: missing "rebalance"')
    else:
        check.rebalance(obj["rebalance"], "rebalance")
    return check.errors
