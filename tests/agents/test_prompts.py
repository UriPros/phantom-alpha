"""The prompts: what the agents are told, checked against texts written by hand."""

import dataclasses
import hashlib
import json
import math
import re
from typing import Any

import pytest

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.agents.guard import PromptLeakError, check_prompt
from phantom_alpha.agents.llm import Message, prompt_sha256
from phantom_alpha.agents.prompts import (
    ERRORS_SHOWN,
    NOTES_LIMIT,
    PROMPT_VERSION,
    PROPOSED_LIMIT,
    allowed_values,
    allowed_values_block,
    clean_model_text,
    compact_strategy,
    history_entries,
    parse_reply,
    propose_messages,
    reflect_messages,
    system_prompt,
)
from phantom_alpha.agents.types import (
    DUPLICATE_BEHAVIOUR,
    DUPLICATE_CANONICAL,
    EVAL_ERROR,
    INVALID_JSON,
    INVALID_STRATEGY,
    LLM_ERROR,
    OK,
    Feedback,
)
from phantom_alpha.dsl.canonical import canonical_hash, canonicalize
from phantom_alpha.dsl.spec import OPS, spec_text
from phantom_alpha.dsl.validate import validate
from phantom_alpha.engine.scoring import Score
from tests.agents.helpers import MOMENTUM, SHORT_TREND, TASK, TICKERS
from tests.dsl.helpers import sampled_strategies

BIG = 1_000_000  # a size limit that never matters

MOMENTUM_TEXT = (
    '{"signal":{"op":"ret","window":252,"skip":21},"portfolio":{"k":3},"rebalance":{"every":21}}'
)
SHORT_TREND_TEXT = '{"signal":{"op":"ret","window":21},"portfolio":{"k":1},"rebalance":{"every":5}}'
SCORE = Score(
    cagr=0.109,
    volatility=0.147,
    sharpe=0.74,
    sortino=1.02,
    max_drawdown=0.223,
    calmar=0.49,
    turnover=3.1,
    exposure=1.0,
)
METRICS_TEXT = (
    "sharpe 0.74, cagr 10.9%, volatility 14.7%, max drawdown 22.3%, turnover 3.10, exposure 100%"
)


def feedback(attempt: int, status: str = OK, **fields: Any) -> Feedback:
    """A Feedback for MOMENTUM with SCORE, eligible. `fields` replaces individual values."""
    base = Feedback(
        attempt=attempt,
        status=status,
        errors=(),
        proposed=MOMENTUM,
        canonical=canonicalize(MOMENTUM),
        metrics=SCORE if status == OK else None,
        ineligible=(),
        duplicate_of=None,
        notes=None,
    )
    return dataclasses.replace(base, **fields)


def entry(item: Feedback) -> str:
    (text,) = history_entries([item], TICKERS)
    return text


# The mistake of the real model that prompt version 2 answers: a constant above 2.
INVALID_CONSTANT = feedback(
    2,
    INVALID_STRATEGY,
    errors=("signal.a.value: must be a number from -2 to 2 in steps of 0.05",),
    proposed={
        "signal": {
            "op": "mul",
            "a": {"op": "const", "value": 2.8},
            "b": {"op": "ret", "window": 126},
        },
        "portfolio": {"k": 5},
        "rebalance": {"every": 5},
    },
    canonical=None,
)
# Filled in once the text of version 2 existed (see the test that uses them).
PINNED_SYSTEM_PROMPT = "854d8340649fca03b99c989ae86f1841d4b121146530a14075c53bdb8ec33730"
PINNED_PROPOSE = "aa86a07c269ce7a831d375df50eb4e674cfdd6f398a5949873ba8a591a04e47a"
PINNED_REFLECT = "27d703ece0aceace1f5b6ccdbbc6175b13a1564ee386bfdfa09bf8bd6b44f836"
PINNED_SYSTEM_PROMPT_V1 = "d06428c59d4070a8f74f5b54827d796c037136823764bb0d397f68830b363534"


# --- the system prompt -------------------------------------------------------------------


def test_the_prompt_version() -> None:
    # Version 2 is the one revision Oriol allowed before the freeze (D-59):
    # the allowed values stated on their own, restated after an invalid
    # attempt, and the reflecting agent told what its notes may refer to.
    assert PROMPT_VERSION == 2


def test_the_text_of_prompt_version_2_is_pinned() -> None:
    # The wording of the prompt is part of the experiment: it is what the agents
    # are told. These hashes are of the system prompt and of the two requests
    # for the task of these tests. If one changes because the text was changed
    # on purpose, that is a new PROMPT_VERSION and a new experiment: version 2
    # is frozen with the benchmark (milestone M7). The values were filled in
    # after the text existed.
    assert PROMPT_VERSION == 2
    digest = hashlib.sha256(system_prompt(TASK).encode("utf-8")).hexdigest()
    assert digest == PINNED_SYSTEM_PROMPT
    history = [feedback(1), INVALID_CONSTANT]
    assert prompt_sha256(propose_messages(TASK, history, "n", TICKERS, BIG)) == PINNED_PROPOSE
    assert prompt_sha256(reflect_messages(TASK, history, "n", TICKERS, BIG)) == PINNED_REFLECT


def test_the_system_prompt_of_version_2_is_version_1_plus_the_block_of_allowed_values() -> None:
    # Taking the new block out gives back, to the byte, the text whose hash was
    # pinned for version 1: nothing else in the system prompt was touched.
    # Added with the body, once the text existed.
    text = system_prompt(TASK)
    without = text.replace(allowed_values_block() + "\n", "")
    assert len(without) == len(text) - len(allowed_values_block()) - 1
    assert hashlib.sha256(without.encode("utf-8")).hexdigest() == PINNED_SYSTEM_PROMPT_V1


def test_the_system_prompt_states_the_task_from_the_runs_settings() -> None:
    text = system_prompt(TASK)
    assert "8 anonymous liquid assets" in text
    assert "627 trading days" in text
    assert "273 earlier days" in text
    assert "5 basis points" in text
    assert "You have 40 attempts in total." in text
    assert "its maximum drawdown is at most 30%" in text
    assert "its turnover is at most 24 per year" in text
    assert "on average at least 20% of the portfolio is invested" in text
    assert "executed at the open of the next day" in text


def test_the_system_prompt_contains_the_language_exactly_as_the_validator_defines_it() -> None:
    # spec_text() is generated from the tables the validator reads (D-44), so
    # the grammar shown to the model cannot drift from the grammar enforced.
    assert spec_text() in system_prompt(TASK)


# --- version 2: every allowed value, stated on its own --------------------------------------

# Written by hand from the tables of the language (dsl/spec.py), so that a test
# fails if the prompt's list and the validator's tables ever disagree.
ALLOWED_BY_HAND = {
    "op": (
        '"op": ret, vol, sma_ratio, drawdown, const, neg, abs, sign, cs_rank, cs_zscore, '
        "add, sub, mul, div, min, max, gt"
    ),
    "window": '"window": 5, 10, 21, 42, 63, 126, 189 or 252',
    "skip": '"skip": 0, 5 or 21',
    "value": (
        '"value" of a const: a number from -2 to 2 in steps of 0.05 '
        "(-2, -1.95, -1.9, ..., 1.9, 1.95, 2); nothing below -2 and nothing above 2"
    ),
    "k": '"k": 1, 2, 3, 4 or 5',
    "weighting": '"weighting": "equal" or "inverse_vol"',
    "min_score": (
        '"min_score": null, or a number from -2 to 2 in steps of 0.05 '
        "(-2, -1.95, -1.9, ..., 1.9, 1.95, 2); nothing below -2 and nothing above 2"
    ),
    "every": '"every": 1, 5 or 21',
    "type": '"type": "top_k" (may be left out)',
    "dsl_version": '"dsl_version": "1" (may be left out)',
}


def test_every_allowed_value_set_is_written_out() -> None:
    assert allowed_values() == ALLOWED_BY_HAND
    # In the order in which a strategy is written, not in alphabetical order.
    assert list(allowed_values()) == list(ALLOWED_BY_HAND)


def test_the_list_names_every_operator_of_the_language() -> None:
    assert allowed_values()["op"] == '"op": ' + ", ".join(OPS)


def test_the_block_of_allowed_values() -> None:
    assert allowed_values_block() == (
        "EVERY ALLOWED VALUE\n"
        "These are all the values the language has. A strategy that uses any other value "
        "is invalid and uses up an attempt.\n"
        + "".join(f"- {line}\n" for line in ALLOWED_BY_HAND.values())
        + "- an expression: at most 4 levels deep and at most 12 nodes in total\n"
    )


def test_the_system_prompt_states_the_allowed_values_right_after_the_language() -> None:
    # "Prominently in the spec section": the block follows the description of
    # the language directly and comes before the reply format, and the
    # description itself is still there word for word (the language is
    # frozen; only what the prompt says about it changed).
    text = system_prompt(TASK)
    assert spec_text() + "\n" + allowed_values_block() + "\nREPLY FORMAT\n" in text
    assert text.count("EVERY ALLOWED VALUE") == 1
    assert "nothing below -2 and nothing above 2" in text


def test_the_allowed_values_are_the_ones_the_validator_accepts() -> None:
    # One strategy per value the list names must be valid, and the first value
    # beyond each end must not be: the list and the validator agree.
    def strategy(**changes: Any) -> dict[str, Any]:
        leaf = {"op": "ret", "window": changes.get("window", 21), "skip": changes.get("skip", 0)}
        signal: dict[str, Any] = leaf
        if "value" in changes:
            signal = {"op": "add", "a": leaf, "b": {"op": "const", "value": changes["value"]}}
        portfolio = {"k": changes.get("k", 3)}
        for key in ("weighting", "min_score", "type"):
            if key in changes:
                portfolio[key] = changes[key]
        return {
            "signal": signal,
            "portfolio": portfolio,
            "rebalance": {"every": changes.get("every", 21)},
        }

    good: dict[str, tuple[Any, ...]] = {
        "window": (5, 10, 21, 42, 63, 126, 189, 252),
        "skip": (0, 5, 21),
        "value": (-2, -1.95, -1.9, 0, 0.05, 1.9, 1.95, 2),
        "k": (1, 2, 3, 4, 5),
        "weighting": ("equal", "inverse_vol"),
        "min_score": (None, -2, -1.95, 0, 1.95, 2),
        "every": (1, 5, 21),
        "type": ("top_k",),
    }
    bad: dict[str, tuple[Any, ...]] = {
        "window": (4, 20, 253),
        "skip": (1, 10),
        "value": (-2.05, 2.05, 2.5, 2.8, 3.0, 0.03),
        "k": (0, 6),
        "weighting": ("vol",),
        "min_score": (-2.05, 2.05, 0.03),
        "every": (2, 10, 63),
        "type": ("top",),
    }
    for field, values in good.items():
        for value in values:
            assert validate(strategy(**{field: value})) == [], (field, value)
    for field, values in bad.items():
        for value in values:
            errors = validate(strategy(**{field: value}))
            assert len(errors) == 1 and errors[0].split(": ")[0].endswith(field), (field, value)
    # Every field of the list except the operator and the version was exercised above.
    assert set(good) == set(allowed_values()) - {"op", "dsl_version"}


def test_the_block_passes_the_guard() -> None:
    check_prompt(allowed_values_block(), TICKERS)


def test_the_system_prompt_asks_for_the_reply_format_that_parse_reply_reads() -> None:
    text = system_prompt(TASK)
    assert '{"rationale": "<at most 40 words: why this strategy>", "strategy": {' in text
    assert "Reply with one JSON object and nothing else" in text


def test_the_limits_in_the_prompt_are_those_of_the_rule() -> None:
    strict = EligibilityRule(version="s", max_drawdown=0.125, max_turnover=6.0, min_exposure=0.5)
    text = system_prompt(dataclasses.replace(TASK, rule=strict, cost_bps=10.0, n_attempts=7))
    assert "at most 12.5%" in text and "at most 6 per year" in text and "at least 50%" in text
    assert "10 basis points" in text and "You have 7 attempts in total." in text
    assert "30%" not in text


def test_large_day_counts_are_written_with_a_separator() -> None:
    # 2,000 days written "2000" would look like a year to the guard, and to a reader.
    text = system_prompt(dataclasses.replace(TASK, scored_days=2000, n_assets=10))
    assert "2,000 trading days" in text
    check_prompt(text, TICKERS)
    assert "2,748 trading days" in system_prompt(dataclasses.replace(TASK, scored_days=2748))


def test_the_system_prompt_passes_the_guard_and_names_no_asset_date_or_price() -> None:
    text = system_prompt(TASK)
    check_prompt(text, (*TICKERS, "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08"))
    # The frozen language description says "an expression may be at most 4
    # levels deep". That "may" is a verb, and the guard must not take it for
    # the month: only "May" with a capital next to a number counts.
    assert "an expression may be at most" in text
    assert re.search(r"\bMay\b", text) is None
    assert "$" not in text


def test_the_system_prompt_is_the_same_text_every_time() -> None:
    assert system_prompt(TASK) == system_prompt(TASK)
    assert system_prompt(TASK) != system_prompt(dataclasses.replace(TASK, n_attempts=41))


# --- strategies as shown in the history --------------------------------------------------


def test_a_strategy_is_shown_without_its_default_values() -> None:
    assert compact_strategy(canonicalize(MOMENTUM)) == MOMENTUM_TEXT
    assert compact_strategy(canonicalize(SHORT_TREND)) == SHORT_TREND_TEXT


def test_values_that_are_not_defaults_are_kept() -> None:
    strategy = {
        "signal": {
            "op": "div",
            "a": {"op": "ret", "window": 126, "skip": 5},
            "b": {
                "op": "add",
                "a": {"op": "vol", "window": 63},
                "b": {"op": "const", "value": 0.5},
            },
        },
        "portfolio": {"k": 4, "weighting": "inverse_vol", "min_score": 0},
        "rebalance": {"every": 21},
    }
    assert compact_strategy(canonicalize(strategy)) == (
        '{"signal":{"op":"div","a":{"op":"ret","window":126,"skip":5},'
        '"b":{"op":"add","a":{"op":"const","value":0.5},"b":{"op":"vol","window":63}}},'
        '"portfolio":{"k":4,"weighting":"inverse_vol","min_score":0.0},"rebalance":{"every":21}}'
    )


def test_the_short_form_is_still_the_same_strategy() -> None:
    for strategy in sampled_strategies(300, seed=21):
        text = compact_strategy(canonicalize(strategy))
        assert canonical_hash(json.loads(text)) == canonical_hash(strategy)
        assert "dsl_version" not in text and '"type"' not in text


# --- one entry per attempt ---------------------------------------------------------------


def test_an_eligible_strategy() -> None:
    assert entry(feedback(1)) == f"#1 ok, eligible: {METRICS_TEXT}\n   {MOMENTUM_TEXT}"


def test_a_strategy_that_breaks_a_limit() -> None:
    item = feedback(
        2,
        metrics=dataclasses.replace(SCORE, max_drawdown=0.371, turnover=31.2),
        ineligible=(
            "max drawdown 37.10% is above the limit of 30%",
            "turnover 31.20 per year is above the limit of 24",
        ),
    )
    assert entry(item) == (
        "#2 ok, NOT eligible (max drawdown 37.10% is above the limit of 30%; "
        "turnover 31.20 per year is above the limit of 24): "
        "sharpe 0.74, cagr 10.9%, volatility 14.7%, max drawdown 37.1%, turnover 31.20, "
        f"exposure 100%\n   {MOMENTUM_TEXT}"
    )


def test_a_strategy_that_never_invested() -> None:
    cash = Score(
        cagr=0.0,
        volatility=0.0,
        sharpe=math.nan,
        sortino=math.nan,
        max_drawdown=0.0,
        calmar=math.nan,
        turnover=0.0,
        exposure=0.0,
    )
    item = feedback(3, metrics=cash, ineligible=("sharpe is undefined",))
    assert entry(item) == (
        "#3 ok, NOT eligible (sharpe is undefined): sharpe undefined, cagr 0.0%, "
        f"volatility 0.0%, max drawdown 0.0%, turnover 0.00, exposure 0%\n   {MOMENTUM_TEXT}"
    )


def test_the_two_kinds_of_duplicate() -> None:
    respelled = feedback(4, DUPLICATE_CANONICAL, duplicate_of=1)
    assert entry(respelled) == f"#4 duplicate: the same strategy as #1\n   {MOMENTUM_TEXT}"
    same_positions = feedback(5, DUPLICATE_BEHAVIOUR, duplicate_of=2)
    assert entry(same_positions) == (
        f"#5 duplicate: holds the same positions as #2 on every day\n   {MOMENTUM_TEXT}"
    )


def test_an_invalid_strategy_is_shown_with_the_validators_messages() -> None:
    # Version 2: after the messages, one line per offending field restates
    # every value that field can take, then the reply as it was proposed.
    proposed = {"signal": {"op": "ret", "window": 200}, "portfolio": {"k": 12}}
    item = feedback(
        6,
        INVALID_STRATEGY,
        errors=("signal.window: must be one of 5, 10", "portfolio.k: must be from 1 to 5"),
        proposed=proposed,
        canonical=None,
    )
    assert entry(item) == (
        "#6 invalid strategy: signal.window: must be one of 5, 10; "
        "portfolio.k: must be from 1 to 5\n"
        '   allowed: "window": 5, 10, 21, 42, 63, 126, 189 or 252\n'
        '   allowed: "k": 1, 2, 3, 4 or 5\n'
        '   {"signal":{"op":"ret","window":200},"portfolio":{"k":12}}'
    )


def test_a_constant_outside_the_range_is_answered_with_the_range() -> None:
    # The case that made version 2 (D-59): the real model proposed constants
    # of 2.5, 2.8 and 3.0 in ten attempts of one run.
    assert entry(INVALID_CONSTANT) == (
        "#2 invalid strategy: signal.a.value: must be a number from -2 to 2 in steps of 0.05\n"
        '   allowed: "value" of a const: a number from -2 to 2 in steps of 0.05 '
        "(-2, -1.95, -1.9, ..., 1.9, 1.95, 2); nothing below -2 and nothing above 2\n"
        '   {"signal":{"op":"mul","a":{"op":"const","value":2.8},'
        '"b":{"op":"ret","window":126}},"portfolio":{"k":5},"rebalance":{"every":5}}'
    )


def test_the_restated_values_are_those_of_the_real_validator_messages() -> None:
    # Every field the validator can object to by value gets its line, whatever
    # the path in front of it; the field is the last part of the path.
    wrong = {
        "dsl_version": "2",
        "signal": {
            "op": "add",
            "a": {"op": "ret", "window": 100, "skip": 3},
            "b": {"op": "mul", "a": {"op": "const", "value": 7}, "b": {"op": "momentum"}},
        },
        "portfolio": {"type": "best", "k": 9, "weighting": "vol", "min_score": 5},
        "rebalance": {"every": 30},
    }
    errors = tuple(validate(wrong))
    assert len(errors) == 10
    item = feedback(3, INVALID_STRATEGY, errors=errors, proposed=wrong, canonical=None)
    lines = entry(item).split("\n")
    assert lines[0].endswith("(and 7 more)")
    # One line per field, all ten, in the order of the validator's messages:
    # also for the messages that are not among the three shown.
    restated = [line for line in lines if line.startswith("   allowed: ")]
    assert restated == [
        f"   allowed: {allowed_values()[field]}"
        for field in (
            "dsl_version",
            "window",
            "skip",
            "value",
            "op",
            "type",
            "k",
            "weighting",
            "min_score",
            "every",
        )
    ]
    assert lines[-1].startswith("   {")


def test_a_field_that_is_wrong_twice_is_restated_once() -> None:
    errors = (
        "signal.a.value: must be a number from -2 to 2 in steps of 0.05",
        "signal.b.a.value: must be a number from -2 to 2 in steps of 0.05",
    )
    item = feedback(4, INVALID_STRATEGY, errors=errors, proposed={}, canonical=None)
    assert entry(item).count("   allowed: ") == 1


def test_a_mistake_of_structure_has_no_value_set_to_restate() -> None:
    # A missing operand, an unknown key, an expression that is too large: the
    # validator's message already is the rule, and there is no field whose
    # values could be listed. In particular the operand names "a", "b" and "x"
    # and the words "signal", "portfolio" and "strategy" are not fields.
    wrong = {"signal": {"op": "add", "a": {"op": "ret", "window": 21}}, "portfolio": [], "x": 1}
    errors = tuple(validate(wrong))
    assert len(errors) == 4
    item = feedback(5, INVALID_STRATEGY, errors=errors, proposed=wrong, canonical=None)
    assert "allowed: " not in entry(item)


def test_only_an_invalid_strategy_gets_the_allowed_values() -> None:
    # A text that merely looks like a validator message, in an attempt of
    # another kind, is not answered with a value set.
    for status in (INVALID_JSON, LLM_ERROR, EVAL_ERROR):
        item = feedback(6, status, errors=("signal.value: x",), proposed=None, canonical=None)
        assert "allowed: " not in entry(item)


def test_only_the_first_messages_of_a_very_wrong_strategy_are_shown() -> None:
    assert ERRORS_SHOWN == 3
    item = feedback(
        7, INVALID_STRATEGY, errors=("e1", "e2", "e3", "e4", "e5"), proposed=[1], canonical=None
    )
    assert entry(item) == "#7 invalid strategy: e1; e2; e3 (and 2 more)\n   [1]"


def test_what_the_model_wrote_cannot_choose_which_values_are_restated() -> None:
    # The field is read from the part of a message the validator wrote (the
    # path in front of the first colon), and a path never contains text of the
    # model: an unknown key is quoted after the colon. So a reply cannot make
    # the prompt print a line of its choosing.
    wrong = {"signal": {"op": "ret", "window": 21, "portfolio.k: value": 1}, "portfolio": {"k": 1}}
    errors = tuple(validate(wrong))
    item = feedback(8, INVALID_STRATEGY, errors=errors, proposed=wrong, canonical=None)
    text = entry(item)
    assert "unknown key 'portfolio.k: value'" in text
    assert "allowed: " not in text.replace("allowed keys", "")


def test_what_the_model_wrote_is_cleaned_before_it_is_shown_again() -> None:
    # The model named an asset and a year in its invalid reply; the validator's
    # message quotes its key. None of it may come back as written.
    item = feedback(
        8,
        INVALID_STRATEGY,
        errors=("signal: unknown key 'SPY'; allowed keys: ('op', 'window')",),
        proposed={"signal": {"op": "ret", "SPY": 2008}},
        canonical=None,
    )
    text = entry(item)
    assert text == (
        "#8 invalid strategy: signal: unknown key '[removed]'; allowed keys: ('op', 'window')\n"
        '   {"signal":{"op":"ret","[removed]":[removed]}}'
    )
    check_prompt(text, TICKERS)


def test_a_long_invalid_reply_is_cut() -> None:
    item = feedback(9, INVALID_STRATEGY, errors=("e",), proposed={"x": "y" * 5000}, canonical=None)
    shown = entry(item).split("\n")[1]
    assert len(shown) == 3 + PROPOSED_LIMIT == 303
    assert shown.endswith("...")


def test_replies_that_gave_no_candidate() -> None:
    not_json = feedback(
        10,
        INVALID_JSON,
        errors=("the reply is not valid JSON: Expecting value: line 1 column 1 (char 0)",),
        proposed=None,
        canonical=None,
    )
    assert entry(not_json) == (
        "#10 invalid reply: the reply is not valid JSON: Expecting value: line 1 column 1 (char 0)"
    )
    silent = feedback(
        11, LLM_ERROR, errors=("no reply within 180 s",), proposed=None, canonical=None
    )
    assert entry(silent) == "#11 no reply was received: no reply within 180 s"


def test_a_failed_evaluation() -> None:
    item = feedback(12, EVAL_ERROR, errors=("RuntimeError: boom",))
    assert entry(item) == f"#12 evaluation failed: RuntimeError: boom\n   {MOMENTUM_TEXT}"


def test_there_is_one_entry_per_attempt_in_order() -> None:
    history = [feedback(1), feedback(2, DUPLICATE_CANONICAL, duplicate_of=1), feedback(3)]
    entries = history_entries(history, TICKERS)
    assert [text.split(" ")[0] for text in entries] == ["#1", "#2", "#3"]
    assert history_entries([], TICKERS) == []


# --- cleaning what the model wrote -------------------------------------------------------


def test_clean_model_text() -> None:
    assert clean_model_text("a\n\n  b\tc ", TICKERS, 100) == "a b c"
    assert clean_model_text("Like SPY in 2008", TICKERS, 100) == "Like [removed] in [removed]"
    assert clean_model_text("x" * 50, TICKERS, 50) == "x" * 50  # exactly at the limit
    cut = clean_model_text("x" * 51, TICKERS, 50)
    assert cut == "x" * 47 + "..." and len(cut) == 50
    assert clean_model_text("", TICKERS, 50) == ""


def test_cutting_cannot_bring_back_what_was_removed() -> None:
    # Removal comes before cutting, so a cut can never split "[removed]" back
    # into something else, nor expose half a name.
    text = clean_model_text("aaaa SPY bbbb QQQ cccc", TICKERS, 12)
    assert len(text) == 12 and "SPY" not in text and "QQQ" not in text


def test_a_cut_cannot_leave_something_the_guard_objects_to() -> None:
    # "20081" is no year. Cut after its fourth digit it would read "2008...".
    # Added after the bodies: the case was found while writing them.
    text = "x" * 43 + "20081 and more text that is cut away"
    cleaned = clean_model_text(text, TICKERS, 50)
    assert cleaned == "x" * 43 + "[rem..."
    check_prompt(cleaned, TICKERS)


# --- the two user messages ---------------------------------------------------------------


def test_the_first_request_of_a_run() -> None:
    messages = propose_messages(TASK, [], None, TICKERS, BIG)
    assert messages == [
        Message("system", system_prompt(TASK)),
        Message(
            "user",
            "ATTEMPTS SO FAR (research period)\n"
            "None yet.\n"
            "\n"
            "This is attempt 1 of 40. Reply with the JSON object for your next strategy.",
        ),
    ]


def test_a_later_request_lists_every_attempt() -> None:
    history = [feedback(1), feedback(2, DUPLICATE_CANONICAL, duplicate_of=1)]
    (_system, user) = propose_messages(TASK, history, None, TICKERS, BIG)
    assert user == Message(
        "user",
        "ATTEMPTS SO FAR (research period)\n"
        f"#1 ok, eligible: {METRICS_TEXT}\n"
        f"   {MOMENTUM_TEXT}\n"
        "#2 duplicate: the same strategy as #1\n"
        f"   {MOMENTUM_TEXT}\n"
        "\n"
        "This is attempt 3 of 40. Reply with the JSON object for your next strategy.",
    )


def test_the_reflecting_agents_request_carries_its_notes() -> None:
    (_system, user) = propose_messages(TASK, [feedback(1)], "Shorter windows next.", TICKERS, BIG)
    assert user.content == (
        "ATTEMPTS SO FAR (research period)\n"
        f"#1 ok, eligible: {METRICS_TEXT}\n"
        f"   {MOMENTUM_TEXT}\n"
        "\n"
        "YOUR NOTES\n"
        "Shorter windows next.\n"
        "\n"
        "This is attempt 2 of 40. Reply with the JSON object for your next strategy."
    )


def test_the_reflection_request() -> None:
    system, user = reflect_messages(TASK, [feedback(1)], None, TICKERS, BIG)
    assert system == Message("system", system_prompt(TASK))  # the same system message
    assert user.content == (
        "ATTEMPTS SO FAR (research period)\n"
        f"#1 ok, eligible: {METRICS_TEXT}\n"
        f"   {MOMENTUM_TEXT}\n"
        "\n"
        "Before attempt 2 of 40: in at most 100 words of plain text, say what these results "
        "suggest and what you will try next. Do not write a strategy yet.\n"
        'Refer only to attempts marked "ok": only those were evaluated and have results. '
        "An attempt that was invalid, a duplicate or without a reply was not evaluated: it "
        "shows nothing about how a strategy performs, so do not write that it improved or "
        "worsened anything."
    )


def test_only_the_reflection_is_told_what_its_notes_may_refer_to() -> None:
    # The instruction is about the notes, so it is in the request that asks
    # for them and nowhere else: the agent without reflection writes no notes.
    sentence = 'Refer only to attempts marked "ok"'
    (_system, reflect) = reflect_messages(TASK, [feedback(1)], None, TICKERS, BIG)
    system, propose = propose_messages(TASK, [feedback(1)], "notes", TICKERS, BIG)
    assert reflect.content.count(sentence) == 1
    assert sentence not in propose.content and sentence not in system.content


def test_the_reflection_request_shows_the_notes_of_the_previous_round() -> None:
    history = [feedback(1), feedback(2)]
    (_system, user) = reflect_messages(TASK, history, "Momentum works; vary k.", TICKERS, BIG)
    assert (
        "\n\nYOUR NOTES FROM THE PREVIOUS ROUND\nMomentum works; vary k.\n\nBefore attempt 3 of 40:"
        in user.content
    )


def test_a_prompt_that_is_too_long_leaves_out_the_oldest_attempts() -> None:
    history = [feedback(k) for k in range(1, 7)]
    full = propose_messages(TASK, history, None, TICKERS, BIG)
    size = sum(len(message.content) for message in full)
    one_entry = len(f"#1 ok, eligible: {METRICS_TEXT}\n   {MOMENTUM_TEXT}\n")

    # Room for everything: nothing is left out.
    assert propose_messages(TASK, history, None, TICKERS, size) == full

    # One character short: the oldest attempt goes, and a line says so.
    (_system, user) = propose_messages(TASK, history, None, TICKERS, size - 1)
    lines = user.content.split("\n")
    assert lines[1] == "(attempt 1 is not shown: the prompt has a size limit)"
    assert lines[2].startswith("#2 ok")
    assert "#1 ok" not in user.content and "#6 ok" in user.content

    # Room for about half: the most recent attempts are the ones kept.
    (_system, user) = propose_messages(TASK, history, None, TICKERS, size - 3 * one_entry)
    lines = user.content.split("\n")
    assert lines[1] == "(attempts 1 to 4 are not shown: the prompt has a size limit)"
    assert [line.split(" ")[0] for line in lines if line.startswith("#")] == ["#5", "#6"]
    assert (
        sum(
            len(m.content)
            for m in propose_messages(TASK, history, None, TICKERS, size - 3 * one_entry)
        )
        <= size - 3 * one_entry
    )


def test_a_prompt_that_cannot_fit_at_all_is_an_error() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        propose_messages(TASK, [feedback(1)], None, TICKERS, 500)
    with pytest.raises(ValueError, match="does not fit"):
        reflect_messages(TASK, [feedback(1)], None, TICKERS, 500)


def test_every_finished_prompt_goes_through_the_guard() -> None:
    # Notes are cleaned when they are created (llm_proposer.py). Handing the
    # builder notes that were not cleaned stands for any bug that lets a name
    # into a prompt: the guard must stop it.
    with pytest.raises(PromptLeakError, match="SPY"):
        propose_messages(TASK, [], "hold SPY", TICKERS, BIG)
    with pytest.raises(PromptLeakError, match="2008"):
        reflect_messages(TASK, [feedback(1)], "as in 2008", TICKERS, BIG)
    propose_messages(TASK, [], "hold [removed]", TICKERS, BIG)  # cleaned notes pass


def test_the_same_inputs_give_the_same_prompt_and_the_same_hash() -> None:
    history = [feedback(1), feedback(2)]
    first = propose_messages(TASK, history, "notes", TICKERS, BIG)
    second = propose_messages(TASK, history, "notes", TICKERS, BIG)
    assert first == second and prompt_sha256(first) == prompt_sha256(second)
    other = propose_messages(TASK, history, "other notes", TICKERS, BIG)
    assert prompt_sha256(other) != prompt_sha256(first)
    assert len(prompt_sha256(first)) == 64


def test_the_limits_on_model_text() -> None:
    assert (NOTES_LIMIT, PROPOSED_LIMIT) == (800, 300)


# --- reading a reply ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "candidate"),
    [
        ('{"rationale": "x", "strategy": {"signal": 1}}', {"signal": 1}),
        ('  {"strategy": {"signal": 1}}\n', {"signal": 1}),  # white space around is fine
        ('{"signal": 1, "portfolio": {"k": 1}}', {"signal": 1, "portfolio": {"k": 1}}),  # bare
        ('{"strategy": null}', None),  # JSON, but no strategy: the validator will say so
        ('{"strategy": "momentum"}', "momentum"),
        ("[1, 2]", [1, 2]),
        ("3", 3),
        ("{}", {}),
    ],
)
def test_a_json_reply_gives_a_candidate(text: str, candidate: object) -> None:
    assert parse_reply(text) == (candidate, None)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        '{"rationale": "x", "strategy": {"signal": ',  # cut off
        'Here is my strategy: {"strategy": {}}',  # text around the JSON
        '{"strategy": {}} I hope this helps',
        "{'strategy': {}}",  # single quotes are not JSON
        '{"strategy": NaN}',
        '{"strategy": {"value": Infinity}}',
        '{"strategy": {"value": -Infinity}}',
        "[" * 100_000,  # nested far too deep
    ],
)
def test_anything_else_is_reported_not_raised(text: str) -> None:
    candidate, error = parse_reply(text)
    assert candidate is None
    assert error is not None and error.startswith("the reply is not valid JSON")
