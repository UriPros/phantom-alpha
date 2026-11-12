"""The anonymization guard, on texts written by hand."""

import pytest

from phantom_alpha.agents.guard import PromptLeakError, check_prompt, find_leaks, redact
from tests.agents.helpers import TICKERS

NAMES = (*TICKERS, "S01", "S02")  # the universe's tickers and two synthetic asset names


@pytest.mark.parametrize(
    "text",
    [
        "You design strategies for 10 anonymous liquid assets.",
        "The research period: 2,748 trading days, after 273 earlier days.",
        "#1 ok, eligible: sharpe 0.74, cagr 10.9%, volatility 14.7%, max drawdown 22.3%",
        '{"signal":{"op":"ret","window":252,"skip":21},"portfolio":{"k":3},"rebalance":{"every":21}}',
        "window W: one of 5, 10, 21, 42, 63, 126, 189, 252 (trading days)",
        "briefly, by default, a spyglass",  # IEF, EFA and SPY inside other words
        "It may work. That may be so.",  # "may" the verb
        "3021 days, 1899, 2100, 12008, 20081",  # numbers that are not years 1900-2099
        "",
    ],
)
def test_ordinary_prompt_text_passes(text: str) -> None:
    assert find_leaks(text, NAMES) == []
    check_prompt(text, NAMES)  # does not raise


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("hold SPY when it rises", ["SPY"]),
        ("like qqq or Gld", ["qqq", "Gld"]),  # in any case
        ("(TLT)", ["TLT"]),
        ("SPY,QQQ;IWM", ["SPY", "QQQ", "IWM"]),
        ("asset S01 beat S02", ["S01", "S02"]),  # asset names of the panel in use
        ("the crisis of 2008", ["2008"]),
        ("from 1999 to 2020.", ["1999", "2020"]),
        ("2005-01-03", ["2005"]),  # a date
        ("31/12/2016", ["2016"]),
        ("sharpe 0.2015", ["2015"]),  # strict on purpose: four decimals are never printed
        ("in January and in february", ["January", "february"]),
        ("SEPTEMBER effect", ["SEPTEMBER"]),
        ("prices march upwards", ["march"]),  # a false alarm the guard accepts
        ("May 5 was bad", ["May"]),
        ("on 5 May it fell", ["May"]),
        ("the 5th May rally", ["May"]),
        ("May, 12 and after", ["May"]),
        ("SPY in December 2008", ["SPY", "December", "2008"]),  # in order of appearance
    ],
)
def test_what_the_guard_objects_to(text: str, found: list[str]) -> None:
    assert find_leaks(text, NAMES) == found
    with pytest.raises(PromptLeakError):
        check_prompt(text, NAMES)


def test_may_without_a_number_next_to_it_is_an_ordinary_word() -> None:
    assert find_leaks("May the best strategy win. It May or may not.", NAMES) == []


def test_the_error_says_what_was_found() -> None:
    with pytest.raises(PromptLeakError, match="SPY.*2008"):
        check_prompt("buy SPY as in 2008", NAMES)


def test_names_are_matched_as_written_not_as_patterns() -> None:
    # "BRK.B" must not match "BRKxB": the dot is a dot.
    assert find_leaks("BRKxB and BRK.B", ("BRK.B",)) == ["BRK.B"]
    assert find_leaks("a+b", ("a+b",)) == ["a+b"]


def test_without_names_years_and_months_are_still_caught() -> None:
    assert find_leaks("SPY in 2008", ()) == ["2008"]


def test_redact_replaces_exactly_what_the_guard_objects_to() -> None:
    text = "Like SPY in 2008, try January effects; it may work on S01."
    assert redact(text, NAMES) == (
        "Like [removed] in [removed], try [removed] effects; it may work on [removed].",
        4,
    )
    assert redact("nothing to remove here", NAMES) == ("nothing to remove here", 0)


@pytest.mark.parametrize(
    "text",
    [
        "SPY QQQ 2008 2009 January May 5",
        "2008200920102011",
        "S01S02 S01 s02",
        "spy" * 10 + " SPY",
        "December 31, 1999",
    ],
)
def test_redacted_text_always_passes_the_guard(text: str) -> None:
    cleaned, _count = redact(text, NAMES)
    assert find_leaks(cleaned, NAMES) == []
    check_prompt(cleaned, NAMES)
