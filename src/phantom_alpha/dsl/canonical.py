"""Canonical form and canonical hash: one spelling per strategy.

Two strategies that differ only in how they are written must be recognised as
the same strategy, so that a system cannot be credited with two discoveries
for one idea. The canonical form removes the differences of spelling:

  - optional keys are filled in with their defaults;
  - numbers get one spelling (21.0 becomes 21; constants are put on the grid);
  - keys are sorted;
  - the two operands of a commutative operator (add, mul, min, max) are put in
    a fixed order, so `a + b` and `b + a` become identical.

The canonical hash is the SHA-256 of the canonical form written as compact
JSON. It catches differences of spelling only. Two formulas that are different
on paper but always hold the same positions are caught by the behaviour hash
(interpret.py). Decision D-13 explains why both exist.
"""

import hashlib
import json

from phantom_alpha.dsl.spec import (
    BINARY,
    CHILD_KEYS,
    CONST,
    DSL_VERSION,
    FEATURE,
    OPS,
    UNARY,
    snap_to_grid,
)
from phantom_alpha.dsl.validate import JsonObject, validate


class InvalidStrategyError(ValueError):
    """Raised when something that is not a valid strategy reaches code that needs one."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("not a valid strategy: " + "; ".join(errors))
        self.errors = errors


def _text(obj: object) -> str:
    """Compact JSON with sorted keys: the text that is hashed and compared."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _canonical_expression(node: JsonObject) -> JsonObject:
    op = OPS[node["op"]]
    if op.kind == FEATURE:
        out: JsonObject = {"op": op.name, "window": int(node["window"])}
        if "skip" in op.params:
            out["skip"] = int(node.get("skip", 0))
        return out
    if op.kind == CONST:
        return {"op": op.name, "value": snap_to_grid(float(node["value"]))}
    if op.kind == UNARY:
        return {"op": op.name, "x": _canonical_expression(node["x"])}
    assert op.kind == BINARY
    a = _canonical_expression(node["a"])
    b = _canonical_expression(node["b"])
    if op.commutative and _text(b) < _text(a):
        a, b = b, a  # swap, so the operand with the "smaller" text always comes first
    return {"op": op.name, "a": a, "b": b}


def canonicalize(strategy: JsonObject) -> JsonObject:
    """The canonical form of a valid strategy. Raises InvalidStrategyError otherwise.

    The result is itself a valid strategy, and canonicalizing it again changes nothing.
    """
    errors = validate(strategy)
    if errors:
        raise InvalidStrategyError(errors)
    portfolio = strategy["portfolio"]
    min_score = portfolio.get("min_score")
    return {
        "dsl_version": DSL_VERSION,
        "signal": _canonical_expression(strategy["signal"]),
        "portfolio": {
            "type": "top_k",
            "k": int(portfolio["k"]),
            "weighting": portfolio.get("weighting", "equal"),
            "min_score": None if min_score is None else snap_to_grid(float(min_score)),
        },
        "rebalance": {"every": int(strategy["rebalance"]["every"])},
    }


def canonical_text(strategy: JsonObject) -> str:
    """The canonical form as compact JSON."""
    return _text(canonicalize(strategy))


def canonical_hash(strategy: JsonObject) -> str:
    """SHA-256 of the canonical text: equal for two spellings of one strategy."""
    return hashlib.sha256(canonical_text(strategy).encode("utf-8")).hexdigest()


def expression_size(node: JsonObject) -> tuple[int, int]:
    """(depth, number of nodes) of a valid expression. A leaf alone is (1, 1)."""
    children = [node[key] for key in CHILD_KEYS[OPS[node["op"]].kind]]
    sizes = [expression_size(child) for child in children]
    depth = 1 + max((d for d, _ in sizes), default=0)
    nodes = 1 + sum(n for _, n in sizes)
    return depth, nodes
