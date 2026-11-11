"""Tests for the canonical form, the hashes, the sampler and the generated description."""

import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.data.config import load_universe
from phantom_alpha.data.demo import DEMO_SPLIT_LENGTHS
from phantom_alpha.dsl.canonical import (
    InvalidStrategyError,
    canonical_hash,
    canonical_text,
    canonicalize,
    expression_size,
)
from phantom_alpha.dsl.reference import reference_markdown
from phantom_alpha.dsl.sample import SAMPLER_VERSION, sample_strategy
from phantom_alpha.dsl.spec import (
    BINARY_OPS,
    FEATURE_OPS,
    MAX_DEPTH,
    MAX_LOOKBACK,
    MAX_NODES,
    OPS,
    REBALANCE_EVERY,
    SKIPS,
    UNARY_OPS,
    WEIGHTINGS,
    WINDOWS,
    const_grid,
    snap_to_grid,
    spec_text,
)
from phantom_alpha.dsl.validate import validate
from tests.dsl.helpers import MOMENTUM, sampled_strategies

REPO = Path(__file__).resolve().parents[2]
RET = {"op": "ret", "window": 126, "skip": 0}
VOL = {"op": "vol", "window": 63}


def strategy(signal: dict[str, Any], **portfolio: Any) -> dict[str, Any]:
    return {"signal": signal, "portfolio": {"k": 2, **portfolio}, "rebalance": {"every": 5}}


# --- canonical form ---------------------------------------------------------------------


def test_canonical_form_fills_in_every_default() -> None:
    assert canonicalize(MOMENTUM) == {
        "dsl_version": "1",
        "signal": {"op": "ret", "window": 252, "skip": 21},
        "portfolio": {"type": "top_k", "k": 3, "weighting": "equal", "min_score": None},
        "rebalance": {"every": 21},
    }
    # skip defaults to 0 and is written out.
    assert canonicalize(strategy({"op": "ret", "window": 5}))["signal"] == {
        "op": "ret",
        "window": 5,
        "skip": 0,
    }


def test_canonical_text_and_hash_are_pinned() -> None:
    # If this test has to change, every canonical hash ever logged changes meaning.
    text = (
        '{"dsl_version":"1","portfolio":{"k":3,"min_score":null,"type":"top_k",'
        '"weighting":"equal"},"rebalance":{"every":21},'
        '"signal":{"op":"ret","skip":21,"window":252}}'
    )
    assert canonical_text(MOMENTUM) == text
    assert canonical_hash(MOMENTUM) == hashlib.sha256(text.encode()).hexdigest()
    assert canonical_hash(MOMENTUM).startswith("6337ae17677f")


def test_spelling_differences_do_not_change_the_hash() -> None:
    spelled_out = {
        "rebalance": {"every": 21.0},
        "portfolio": {"min_score": None, "weighting": "equal", "k": 3.0, "type": "top_k"},
        "signal": {"skip": 21, "window": 252.0, "op": "ret"},
        "dsl_version": "1",
    }
    assert canonical_hash(spelled_out) == canonical_hash(MOMENTUM)
    # The same thing after a trip through JSON text with other spacing.
    reparsed = json.loads(json.dumps(spelled_out, indent=4))
    assert canonical_hash(reparsed) == canonical_hash(MOMENTUM)


@pytest.mark.parametrize("name", ["add", "mul", "min", "max"])
def test_operands_of_commutative_operators_are_ordered(name: str) -> None:
    one = strategy({"op": name, "a": RET, "b": VOL})
    other = strategy({"op": name, "a": VOL, "b": RET})
    assert canonical_hash(one) == canonical_hash(other)
    assert canonicalize(one) == canonicalize(other)


@pytest.mark.parametrize("name", ["sub", "div", "gt"])
def test_operands_of_other_operators_keep_their_order(name: str) -> None:
    one = strategy({"op": name, "a": RET, "b": VOL})
    other = strategy({"op": name, "a": VOL, "b": RET})
    assert canonical_hash(one) != canonical_hash(other)


def test_reordering_is_applied_at_every_level() -> None:
    one = strategy({"op": "sub", "a": {"op": "add", "a": RET, "b": VOL}, "b": VOL})
    other = strategy({"op": "sub", "a": {"op": "add", "a": VOL, "b": RET}, "b": VOL})
    assert canonical_hash(one) == canonical_hash(other)


def test_constants_get_one_spelling() -> None:
    def with_const(value: Any) -> dict[str, Any]:
        return strategy({"op": "gt", "a": RET, "b": {"op": "const", "value": value}})

    assert canonical_hash(with_const(0)) == canonical_hash(with_const(0.0))
    assert canonical_hash(with_const(0)) == canonical_hash(with_const(-0.0))
    assert canonical_hash(with_const(0.3)) == canonical_hash(
        with_const(0.1 + 0.2)
    )  # 0.30000000000000004
    assert canonical_hash(with_const(1)) == canonical_hash(with_const(1.0))
    assert canonical_hash(with_const(0.3)) != canonical_hash(with_const(0.35))
    assert canonicalize(with_const(-0.0))["signal"]["b"]["value"] == 0.0
    assert str(canonicalize(with_const(-0.0))["signal"]["b"]["value"]) == "0.0"
    # The threshold of the portfolio is normalised the same way.
    assert canonical_hash(strategy(RET, min_score=0)) == canonical_hash(
        strategy(RET, min_score=-0.0)
    )


def test_different_strategies_have_different_hashes() -> None:
    variants = [
        strategy(RET),
        strategy(VOL),
        strategy({"op": "ret", "window": 126, "skip": 5}),
        strategy({"op": "neg", "x": RET}),
        strategy(RET, weighting="inverse_vol"),
        strategy(RET, min_score=0.0),
        {"signal": RET, "portfolio": {"k": 3}, "rebalance": {"every": 5}},
        {"signal": RET, "portfolio": {"k": 2}, "rebalance": {"every": 21}},
    ]
    assert len({canonical_hash(v) for v in variants}) == len(variants)


def test_canonicalizing_does_not_modify_its_input_and_is_idempotent() -> None:
    original = strategy({"op": "add", "a": VOL, "b": RET}, min_score=0.5)
    untouched = copy.deepcopy(original)
    canonical = canonicalize(original)
    assert original == untouched
    assert canonicalize(canonical) == canonical
    assert validate(canonical) == []


def test_an_invalid_strategy_cannot_be_canonicalized() -> None:
    with pytest.raises(InvalidStrategyError) as caught:
        canonicalize({"signal": {"op": "ret", "window": 7}, "portfolio": {"k": 1}})
    assert "signal.window" in str(caught.value)
    assert len(caught.value.errors) == 2  # the window, and the missing "rebalance"
    with pytest.raises(InvalidStrategyError):
        canonical_hash("not a strategy")  # type: ignore[arg-type]


def test_expression_size() -> None:
    assert expression_size(RET) == (1, 1)
    assert expression_size({"op": "neg", "x": RET}) == (2, 2)
    nested = {"op": "add", "a": {"op": "neg", "x": {"op": "abs", "x": RET}}, "b": VOL}
    assert expression_size(nested) == (4, 5)


# --- the specification as data ----------------------------------------------------------------


def test_the_tables_are_the_frozen_version_1() -> None:
    assert WINDOWS == (5, 10, 21, 42, 63, 126, 189, 252)
    assert SKIPS == (0, 5, 21)
    assert REBALANCE_EVERY == (1, 5, 21)
    assert WEIGHTINGS == ("equal", "inverse_vol")
    assert (MAX_DEPTH, MAX_NODES) == (4, 12)
    assert FEATURE_OPS == ("ret", "vol", "sma_ratio", "drawdown")
    assert UNARY_OPS == ("neg", "abs", "sign", "cs_rank", "cs_zscore")
    assert BINARY_OPS == ("add", "sub", "mul", "div", "min", "max", "gt")
    assert sorted(OPS) == sorted([*FEATURE_OPS, "const", *UNARY_OPS, *BINARY_OPS])
    assert {name for name, op in OPS.items() if op.commutative} == {"add", "mul", "min", "max"}


def test_the_constant_grid() -> None:
    grid = const_grid()
    assert len(grid) == 81
    assert (grid[0], grid[40], grid[-1]) == (-2.0, 0.0, 2.0)
    assert grid[41] == 0.05 and grid[46] == 0.3
    assert snap_to_grid(0.1 + 0.2) == 0.3
    assert str(snap_to_grid(-0.0)) == "0.0"


def test_the_longest_look_back_equals_the_warm_up_of_the_datasets() -> None:
    # Every leaf has a value on every scored day only if this holds.
    assert MAX_LOOKBACK == 273
    assert load_universe(REPO / "configs" / "universe.toml").warmup_days == MAX_LOOKBACK
    assert DEMO_SPLIT_LENGTHS.warmup_days == MAX_LOOKBACK


def test_the_description_for_agents_names_everything_that_is_allowed() -> None:
    text = spec_text()
    for name in OPS:
        assert f'"op":"{name}"' in text
    assert "5, 10, 21, 42, 63, 126, 189, 252" in text
    assert "0, 5, 21" in text
    assert "at most 4 levels deep" in text and "at most 12 nodes" in text
    assert "from -2 to 2 in steps of 0.05" in text
    assert '"inverse_vol"' in text and "63 days" in text
    # It must not tell an agent anything about the data.
    for forbidden in ("SPY", "2005", "ETF", "Yahoo"):
        assert forbidden not in text


def test_docs_dsl_md_is_the_generated_reference() -> None:
    # docs/DSL.md is produced by `phantom-alpha dsl reference`; it may not be edited by hand.
    assert (REPO / "docs" / "DSL.md").read_text(encoding="utf-8") == reference_markdown()


# --- the sampler ---------------------------------------------------------------------------------


def test_the_sampler_is_deterministic() -> None:
    assert sampled_strategies(50, seed=3) == sampled_strategies(50, seed=3)
    assert sampled_strategies(50, seed=3) != sampled_strategies(50, seed=4)


def test_the_first_strategies_of_seed_zero_are_pinned() -> None:
    # Pins sampler version 1. If the sampler's distribution changes, this test
    # fails; the right fix is a new SAMPLER_VERSION, not a new expected value alone.
    assert SAMPLER_VERSION == 1
    first, second = sampled_strategies(2, seed=0)
    assert first == {
        "dsl_version": "1",
        "signal": {"op": "drawdown", "window": 42},
        "portfolio": {"type": "top_k", "k": 3, "weighting": "equal", "min_score": None},
        "rebalance": {"every": 21},
    }
    assert second["signal"] == {
        "op": "div",
        "a": {"op": "cs_rank", "x": {"op": "sma_ratio", "window": 21}},
        "b": {
            "op": "gt",
            "a": {"op": "drawdown", "window": 252},
            "b": {"op": "drawdown", "window": 126},
        },
    }


def test_the_sampler_does_not_touch_the_global_random_state() -> None:
    random.seed(99)
    expected = random.random()
    random.seed(99)
    sample_strategy(random.Random(5))
    assert random.random() == expected


def collect(node: dict[str, Any], seen: list[tuple[str, dict[str, Any], str]], role: str) -> None:
    """Flatten an expression into (operator, node, role), role being root, x, a or b."""
    seen.append((node["op"], node, role))
    for key in ("x", "a", "b"):
        if key in node:
            collect(node[key], seen, key)


def test_the_sampler_reaches_the_whole_language_within_its_limits() -> None:
    strategies = sampled_strategies(5_000, seed=6)
    nodes: list[tuple[str, dict[str, Any], str]] = []
    depths: Counter[int] = Counter()
    sizes: Counter[int] = Counter()
    for item in strategies:
        collect(item["signal"], nodes, "root")
        depth, size = expression_size(item["signal"])
        depths[depth] += 1
        sizes[size] += 1

    assert {name for name, _, _ in nodes} == set(OPS)
    assert {n["window"] for name, n, _ in nodes if name in FEATURE_OPS} == set(WINDOWS)
    assert {n["skip"] for name, n, _ in nodes if name == "ret"} == set(SKIPS)
    assert {n["value"] for name, n, _ in nodes if name == "const"} == set(const_grid())
    assert set(depths) == {1, 2, 3, 4}
    assert set(sizes) == set(range(1, MAX_NODES + 1))
    assert {s["portfolio"]["k"] for s in strategies} == {1, 2, 3, 4, 5}
    assert {s["portfolio"]["weighting"] for s in strategies} == set(WEIGHTINGS)
    assert {s["rebalance"]["every"] for s in strategies} == set(REBALANCE_EVERY)
    # A constant is only ever the second operand of a two-operand operator.
    assert {role for name, _, role in nodes if name == "const"} == {"b"}


def test_the_sampler_follows_its_documented_shares() -> None:
    strategies = sampled_strategies(20_000, seed=7)
    count = len(strategies)
    thresholds = [s["portfolio"]["min_score"] for s in strategies]
    roots = Counter(OPS[s["signal"]["op"]].kind for s in strategies)

    # Each share within 1.5 percentage points (three standard errors or more).
    assert thresholds.count(None) / count == pytest.approx(0.80, abs=0.015)
    assert thresholds.count(0.0) / count == pytest.approx(0.15 + 0.05 / 81, abs=0.015)
    assert roots["binary"] / count == pytest.approx(0.35, abs=0.015)
    assert roots["unary"] / count == pytest.approx(0.35, abs=0.015)
    assert roots["feature"] / count == pytest.approx(0.30, abs=0.015)
    for value in (1, 5, 21):
        share = sum(s["rebalance"]["every"] == value for s in strategies) / count
        assert share == pytest.approx(1 / 3, abs=0.015)
