"""The numbers of the report, on results written by hand.

The first part hands the functions of bench/analysis.py small results whose
answers can be worked out on paper: the control's three quantities (the
acceptance test of milestone M8), the tables of what was selected, the paired
comparison. The second part runs a real small benchmark and checks that
`analyse` reports what is in its files.
"""

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phantom_alpha.agents.log import read_log
from phantom_alpha.agents.types import INVALID_STRATEGY
from phantom_alpha.bench.analysis import (
    BOOTSTRAP,
    DayResampler,
    analyse,
    attempts_summary,
    comparisons,
    control_summary,
    curves_summary,
    decay_summary,
    difference,
    find_logs,
    rank_correlation,
    reference_summary,
    seed_spread,
    selected_table,
    sharpe_interval,
    time_matched_label,
)
from phantom_alpha.bench.protocol import (
    Benchmark,
    ProtocolError,
    freeze_stage,
    holdout_stage,
    research_stage,
    validation_stage,
)
from phantom_alpha.bench.stats import binomial_interval, percentile_interval, resampled_means
from phantom_alpha.bench.summary import status_counts
from phantom_alpha.metrics import sharpe
from tests.bench.helpers import logged, make_bench, make_config, mock_llm

COST = "5"
FAST = dataclasses.replace(BOOTSTRAP, n_resamples=300)

# --- results written by hand -------------------------------------------------------------


def periods(research: float | None, validation: float | None, holdout: float | None) -> dict:
    """The stored metrics of one strategy at one cost: only the Sharpe ratio matters here."""
    values = {"research": research, "validation": validation, "holdout": holdout}
    return {
        COST: {
            period: {"metrics": {"sharpe": value}, "eligible": True, "ineligible": []}
            for period, value in values.items()
        }
    }


def strategy(
    name: str,
    research: float,
    validation: float,
    holdout: float,
    returns: list[float] | None = None,
) -> dict[str, Any]:
    """The holdout entry of a run that selected the strategy called `name`."""
    return {
        "selected": 7,
        "canonical_hash": name,
        "canonical": {"name": name},
        "metrics": periods(research, validation, holdout),
        "holdout_returns": returns if returns is not None else [0.01, -0.01, 0.02],
    }


def nothing() -> dict[str, Any]:
    """The holdout entry of a run that selected nothing: cash, no Sharpe ratio."""
    return {
        "selected": None,
        "canonical_hash": None,
        "canonical": None,
        "metrics": periods(None, None, None),
        "holdout_returns": [0.0, 0.0, 0.0],
    }


def baseline(research: float, holdout: float, returns: list[float] | None = None) -> dict:
    return {
        "metrics": periods(research, 0.0, holdout),
        "holdout_returns": returns if returns is not None else [0.0, 0.01, -0.01],
    }


def seed(number: int, hold: dict, systems: dict[str, dict], matched: dict | None = None) -> dict:
    entry = {
        "seed": number,
        "baselines": {"buy_and_hold": hold, "momentum_12_1": baseline(0.0, 0.0)},
        "systems": systems,
    }
    if matched is not None:
        entry["time_matched"] = matched
    return entry


# The control run of the acceptance test. Sharpe ratios, research / holdout:
#
#   seed  buy and hold     random search: selected        llm: selected
#                          research holdout  true         research holdout  true
#   0     0.50 /  0.40     0.90     0.30     0.45         0.60     0.50     0.50
#   1     0.20 /  0.10     0.70     0.20     0.30         (selected nothing)
#   2     0.80 /  0.60     0.75     0.65     0.55         0.85     0.55     0.40
#   3     0.10 / -0.20     0.40    -0.30     0.35         0.10    -0.10     0.60
#
# The true Sharpe ratio of buy and hold is 0.50.
CONTROL = [
    seed(
        0,
        baseline(0.50, 0.40),
        {"random": strategy("r0", 0.90, 0.0, 0.30), "llm": strategy("l0", 0.60, 0.0, 0.50)},
    ),
    seed(1, baseline(0.20, 0.10), {"random": strategy("r1", 0.70, 0.0, 0.20), "llm": nothing()}),
    seed(
        2,
        baseline(0.80, 0.60),
        {"random": strategy("r2", 0.75, 0.0, 0.65), "llm": strategy("l2", 0.85, 0.0, 0.55)},
    ),
    seed(
        3,
        baseline(0.10, -0.20),
        {"random": strategy("r3", 0.40, 0.0, -0.30), "llm": strategy("l3", 0.10, 0.0, -0.10)},
    ),
]
TRUE = {
    name: {"mean": value}
    for name, value in {
        "r0": 0.45,
        "r1": 0.30,
        "r2": 0.55,
        "r3": 0.35,
        "l0": 0.50,
        "l2": 0.40,
        "l3": 0.60,
    }.items()
}


# --- the control's quantities (acceptance test of M8) ------------------------------------


def test_the_phantom_alpha_rate_counts_seeds_that_beat_buy_and_hold_on_research() -> None:
    summary = control_summary(CONTROL, COST, TRUE, 0.50, 0.95)
    # random: 0.90 > 0.50 yes, 0.70 > 0.20 yes, 0.75 > 0.80 no, 0.40 > 0.10 yes: 3 of 4.
    low, high = binomial_interval(3, 4)
    assert summary["random"]["phantom_alpha"] == {
        "successes": 3,
        "trials": 4,
        "rate": 0.75,
        "low": low,
        "high": high,
    }
    # llm: 0.60 > 0.50 yes; nothing selected: no; 0.85 > 0.80 yes; 0.10 > 0.10 no: 2 of 4.
    assert summary["llm"]["phantom_alpha"]["successes"] == 2
    assert summary["llm"]["phantom_alpha"]["trials"] == 4  # the empty seed stays in the count


def test_the_false_pass_rate_counts_seeds_that_also_beat_it_on_the_holdout() -> None:
    summary = control_summary(CONTROL, COST, TRUE, 0.50, 0.95)
    # random: 0.30 > 0.40 no, 0.20 > 0.10 yes, 0.65 > 0.60 yes, -0.30 > -0.20 no: 2 of 4.
    low, high = binomial_interval(2, 4)
    assert summary["random"]["false_pass"] == {
        "successes": 2,
        "trials": 4,
        "rate": 0.5,
        "low": low,
        "high": high,
    }
    # llm: 0.50 > 0.40 yes; nothing: no; 0.55 > 0.60 no; -0.10 > -0.20 yes: 2 of 4.
    assert summary["llm"]["false_pass"]["successes"] == 2


def test_the_sharpe_inflation_is_research_minus_true_over_the_seeds_that_selected() -> None:
    summary = control_summary(CONTROL, COST, TRUE, 0.50, 0.95)
    # random: 0.90 - 0.45 = 0.45, 0.70 - 0.30 = 0.40, 0.75 - 0.55 = 0.20, 0.40 - 0.35 = 0.05.
    # Sorted 0.05, 0.20, 0.40, 0.45: median (0.20 + 0.40) / 2 = 0.30.
    random = summary["random"]["inflation"]
    assert random["seeds"] == 4
    assert random["median"] == pytest.approx(0.30)
    assert (random["min"], random["max"]) == (pytest.approx(0.05), pytest.approx(0.45))
    # llm: 0.60 - 0.50 = 0.10; (nothing); 0.85 - 0.40 = 0.45; 0.10 - 0.60 = -0.50.
    llm = summary["llm"]["inflation"]
    assert llm["seeds"] == 3 and summary["llm"]["selected"] == 3
    assert llm["median"] == pytest.approx(0.10)
    assert (llm["min"], llm["max"]) == (pytest.approx(-0.50), pytest.approx(0.45))


def test_the_edge_inflation_takes_out_the_luck_of_the_market() -> None:
    summary = control_summary(CONTROL, COST, TRUE, 0.50, 0.95)
    # (research - buy and hold's research) - (true - buy and hold's true, 0.50):
    # random: (0.90 - 0.50) - (0.45 - 0.50) = 0.45;  (0.70 - 0.20) - (0.30 - 0.50) = 0.70;
    #         (0.75 - 0.80) - (0.55 - 0.50) = -0.10; (0.40 - 0.10) - (0.35 - 0.50) = 0.45.
    # Sorted -0.10, 0.45, 0.45, 0.70: median 0.45.
    random = summary["random"]["edge_inflation"]
    assert random["median"] == pytest.approx(0.45)
    assert (random["min"], random["max"]) == (pytest.approx(-0.10), pytest.approx(0.70))
    # llm: (0.60 - 0.50) - 0 = 0.10; (0.85 - 0.80) - (0.40 - 0.50) = 0.15;
    #      (0.10 - 0.10) - (0.60 - 0.50) = -0.10. Median 0.10.
    llm = summary["llm"]["edge_inflation"]
    assert llm["seeds"] == 3 and llm["median"] == pytest.approx(0.10)
    assert (llm["min"], llm["max"]) == (pytest.approx(-0.10), pytest.approx(0.15))


def test_every_rate_of_the_control_says_how_many_seeds_are_behind_it() -> None:
    summary = control_summary(CONTROL, COST, TRUE, 0.50, 0.95)
    assert set(summary) == {"random", "llm"}  # the baselines are not systems
    for label in summary:
        assert summary[label]["seeds"] == 4
        for name in ("phantom_alpha", "false_pass"):
            entry = summary[label][name]
            assert entry["trials"] == 4 and entry["low"] <= entry["rate"] <= entry["high"]


def test_a_strategy_whose_true_sharpe_was_not_measured_has_no_inflation() -> None:
    summary = control_summary(CONTROL, COST, {}, None, 0.95)
    assert summary["random"]["inflation"] == {"seeds": 0, "median": None, "min": None, "max": None}
    assert summary["random"]["phantom_alpha"]["successes"] == 3  # the rates need no true Sharpe


def test_the_cuts_of_the_long_run_are_measured_like_the_systems() -> None:
    entries = [
        seed(
            0,
            baseline(0.50, 0.40),
            {"llm": strategy("l0", 0.60, 0.0, 0.50)},
            matched={"llm": strategy("m0", 1.20, 0.0, 0.10)},
        )
    ]
    summary = control_summary(entries, COST, {"m0": {"mean": 0.4}, "l0": {"mean": 0.5}}, 0.5, 0.95)
    label = time_matched_label("llm")
    assert label == "random@llm" and set(summary) == {"llm", label}
    assert summary[label]["phantom_alpha"]["successes"] == 1  # 1.20 > 0.50
    assert summary[label]["false_pass"]["successes"] == 0  # 0.10 > 0.40 is false
    assert summary[label]["inflation"]["median"] == pytest.approx(0.80)


# --- the reference -----------------------------------------------------------------------


def market(research: tuple[float | None, float], holdout: tuple[float | None, float]) -> dict:
    return {
        "selected": None if research[0] is None else 3,
        "research": {"selected": research[0], "buy_and_hold": research[1]},
        "holdout": {"selected": holdout[0], "buy_and_hold": holdout[1]},
    }


def test_the_reference_gives_the_rates_over_all_markets_and_their_range_between_groups() -> None:
    # phantom alpha on six markets: yes yes | no yes | no no  -> 3 of 6;
    # in groups of two the shares are 1.0, 0.5, 0.0.
    # false pass:                    no yes | no no  | no no  -> 1 of 6; shares 0.5, 0, 0.
    markets = [
        market((0.9, 0.5), (0.1, 0.2)),
        market((0.8, 0.5), (0.3, 0.2)),
        market((0.4, 0.5), (0.1, 0.2)),
        market((0.7, 0.5), (0.1, 0.2)),
        market((None, 0.5), (None, 0.2)),  # selected nothing: no discovery
        market((0.5, 0.5), (0.2, 0.2)),  # equal is not beating
    ]
    summary = reference_summary(markets, group=2, confidence=0.95)
    assert (summary["markets"], summary["selected"], summary["group_size"]) == (6, 5, 2)
    phantom = summary["phantom_alpha"]
    assert (phantom["successes"], phantom["trials"]) == (3, 6)
    assert (phantom["low"], phantom["high"]) == binomial_interval(3, 6)
    assert phantom["by_group"] == {"groups": 3, "min": 0.0, "median": 0.5, "max": 1.0}
    passed = summary["false_pass"]
    assert (passed["successes"], passed["rate"]) == (1, pytest.approx(1 / 6))
    assert passed["by_group"] == {"groups": 3, "min": 0.0, "median": 0.0, "max": 0.5}


def test_markets_left_over_after_the_last_full_group_count_in_the_overall_rate_only() -> None:
    markets = [market((0.9, 0.5), (0.3, 0.2))] * 5
    summary = reference_summary(markets, group=2, confidence=0.95)
    assert summary["phantom_alpha"]["successes"] == 5
    assert summary["phantom_alpha"]["by_group"]["groups"] == 2
    # Fewer markets than one group: no group at all.
    small = reference_summary(markets[:1], group=2, confidence=0.95)
    assert small["phantom_alpha"]["by_group"] == {
        "groups": 0,
        "min": None,
        "median": None,
        "max": None,
    }


# --- what was selected, the decay, the spread across seeds -------------------------------


def test_the_table_of_what_was_selected_has_one_row_per_seed_and_label() -> None:
    table = selected_table(CONTROL, COST)
    assert list(table) == ["random", "llm", "buy_and_hold", "momentum_12_1"]
    assert table["random"][0] == {
        "seed": 0,
        "attempt": 7,
        "selected": True,
        "research": 0.90,
        "validation": 0.0,
        "holdout": 0.30,
    }
    assert table["llm"][1] == {
        "seed": 1,
        "attempt": None,
        "selected": False,
        "research": None,
        "validation": None,
        "holdout": None,
    }
    # A baseline is always held: it has no attempt and counts as selected.
    assert table["buy_and_hold"][3] == {
        "seed": 3,
        "attempt": None,
        "selected": True,
        "research": 0.10,
        "validation": 0.0,
        "holdout": -0.20,
    }


def test_the_decay_is_the_median_over_the_seeds_that_selected() -> None:
    table = selected_table(CONTROL, COST)
    # random research 0.90, 0.70, 0.75, 0.40: sorted 0.40, 0.70, 0.75, 0.90, median 0.725;
    # holdout 0.30, 0.20, 0.65, -0.30: sorted -0.30, 0.20, 0.30, 0.65, median 0.25.
    random = decay_summary(table["random"])
    assert (random["seeds"], random["selected"]) == (4, 4)
    assert random["research"] == pytest.approx(0.725) and random["holdout"] == pytest.approx(0.25)
    # llm selected on three seeds: research 0.60, 0.85, 0.10 -> median 0.60;
    # holdout 0.50, 0.55, -0.10 -> median 0.50.
    llm = decay_summary(table["llm"])
    assert (llm["seeds"], llm["selected"]) == (4, 3)
    assert llm["research"] == pytest.approx(0.60) and llm["holdout"] == pytest.approx(0.50)


def test_the_decay_of_a_system_that_never_selected_is_empty() -> None:
    rows = selected_table([seed(0, baseline(0.1, 0.1), {"llm": nothing()})], COST)["llm"]
    assert decay_summary(rows) == {
        "seeds": 1,
        "selected": 0,
        "research": None,
        "validation": None,
        "holdout": None,
    }


def test_the_spread_across_seeds_counts_a_run_in_cash_as_zero() -> None:
    table = selected_table(CONTROL, COST)
    # llm holdout: 0.50, cash = 0, 0.55, -0.10. Sorted -0.10, 0, 0.50, 0.55.
    # q1: h = 0.75 -> -0.10 + 0.75 * 0.10 = -0.025; median 0.25;
    # q3: h = 2.25 -> 0.50 + 0.25 * 0.05 = 0.5125; mean 0.95 / 4 = 0.2375.
    spread = seed_spread(table["llm"], FAST)
    assert (spread["seeds"], spread["selected"]) == (4, 3)
    assert (spread["min"], spread["max"]) == (-0.10, 0.55)
    assert spread["q1"] == pytest.approx(-0.025)
    assert spread["median"] == pytest.approx(0.25)
    assert spread["q3"] == pytest.approx(0.5125)
    assert spread["mean"] == pytest.approx(0.2375)
    # The interval of the mean is the bootstrap over the four seeds.
    means = resampled_means([0.50, 0.0, 0.55, -0.10], FAST.n_resamples, FAST.seed)
    assert (spread["mean_low"], spread["mean_high"]) == percentile_interval(means.tolist(), 0.95)
    assert (
        spread["min"] <= spread["mean_low"] < spread["mean"] < spread["mean_high"] <= spread["max"]
    )


# --- resampling days: intervals and the paired comparison --------------------------------

RNG = np.random.default_rng(42)
NOISE = RNG.normal(0.0004, 0.01, size=400)  # 400 days of made-up daily returns
OTHER = RNG.normal(0.0004, 0.01, size=400)


def pair(first: np.ndarray, second: np.ndarray, number: int = 0) -> dict:
    return seed(
        number,
        baseline(0.0, 0.0),
        {
            "llm": strategy("a", 0.0, 0.0, sharpe(first), first.tolist()),
            "random": strategy("b", 0.0, 0.0, sharpe(second), second.tolist()),
        },
    )


def test_the_interval_of_a_strategy_contains_its_sharpe_ratio_at_every_block_length() -> None:
    value = sharpe(NOISE)
    result = sharpe_interval(NOISE.tolist(), value, DayResampler(FAST), FAST)
    assert result["sharpe"] == value
    assert set(result["blocks"]) == {"21", "10", "42"}
    for low, high in result["blocks"].values():
        assert low < value < high


def test_the_same_days_are_used_for_every_series_of_one_length() -> None:
    resampler = DayResampler(FAST)
    first = resampler.sharpes(NOISE.tolist(), 21)
    assert np.array_equal(first, resampler.sharpes(NOISE.tolist(), 21))
    # A series of zeros (a run in cash) has no Sharpe ratio: it is resampled as 0.
    assert np.array_equal(resampler.sharpes([0.0] * 400, 21), np.zeros(FAST.n_resamples))


def test_a_strategy_compared_with_itself_differs_by_exactly_nothing() -> None:
    # The same days are drawn for both sides, so identical returns give
    # identical resampled Sharpe ratios: the difference is 0 in every resample.
    result = difference("llm", "random", [pair(NOISE, NOISE)], COST, DayResampler(FAST), FAST)
    assert result["mean"] == 0.0
    assert result["days_interval"] == {"21": [0.0, 0.0], "10": [0.0, 0.0], "42": [0.0, 0.0]}
    assert result["seeds_interval"] == [0.0, 0.0]
    assert not result["distinguishable"]


def test_the_difference_is_the_mean_over_seeds_of_the_difference_in_holdout_sharpe() -> None:
    seeds = [pair(NOISE, OTHER, 0), pair(OTHER, NOISE, 1), pair(NOISE + 0.001, OTHER, 2)]
    result = difference("llm", "random", seeds, COST, DayResampler(FAST), FAST)
    per_seed = [
        sharpe(NOISE) - sharpe(OTHER),
        sharpe(OTHER) - sharpe(NOISE),
        sharpe(NOISE + 0.001) - sharpe(OTHER),
    ]
    assert result["per_seed"] == pytest.approx(per_seed)
    assert result["mean"] == pytest.approx(sum(per_seed) / 3)
    assert (result["first"], result["second"], result["seeds"]) == ("llm", "random", 3)
    means = resampled_means(per_seed, FAST.n_resamples, FAST.seed)
    assert result["seeds_interval"] == list(percentile_interval(means.tolist(), 0.95))


def test_pairing_removes_what_the_two_sides_have_in_common() -> None:
    # The second strategy is the first plus a small steady extra return. Each
    # Sharpe ratio alone is very uncertain over 400 days (an interval about 3
    # wide), but their difference hardly depends on which days are drawn.
    better = NOISE + 0.0005
    resampler = DayResampler(FAST)
    result = difference("llm", "random", [pair(better, NOISE)], COST, resampler, FAST)
    low, high = result["days_interval"]["21"]
    alone = sharpe_interval(NOISE.tolist(), sharpe(NOISE), resampler, FAST)["blocks"]["21"]
    assert high - low < 0.25 * (alone[1] - alone[0])
    assert low > 0.0  # the extra return is found, although neither Sharpe is known well
    # One seed has no spread across seeds, so both intervals exclude zero.
    assert result["distinguishable"]


def test_unrelated_strategies_of_similar_quality_are_not_distinguishable() -> None:
    seeds = [pair(NOISE, OTHER, 0), pair(OTHER, NOISE, 1)]
    result = difference("llm", "random", seeds, COST, DayResampler(FAST), FAST)
    assert result["mean"] == pytest.approx(0.0, abs=1e-12)  # the two seeds mirror each other
    assert not result["distinguishable"]


def test_a_difference_needs_both_intervals_to_exclude_zero() -> None:
    # (Added after a planted bug: calling a difference distinguishable on the
    # days interval alone passed every other test.)
    #
    # Days say yes, seeds say no. Seed 0: the first strategy is the second
    # plus a large steady extra return (about +3 in Sharpe). Seed 1: the
    # second is the first plus a small one (about -0.2). Both differences
    # hardly depend on the days drawn, so the days interval of their mean is
    # narrow and well above zero. But the two seeds disagree in sign, and a
    # resample of the seeds that draws seed 1 twice is negative.
    seeds = [pair(NOISE + 0.002, NOISE, 0), pair(NOISE, NOISE + 0.00012, 1)]
    result = difference("llm", "random", seeds, COST, DayResampler(FAST), FAST)
    assert result["per_seed"][0] > 2.0 and -0.5 < result["per_seed"][1] < 0.0
    assert result["days_interval"]["21"][0] > 0.0  # the days interval excludes zero
    assert result["seeds_interval"][0] < 0.0 < result["seeds_interval"][1]
    assert not result["distinguishable"]
    # Seeds say yes, days say no. Twice the same pair of unrelated strategies:
    # the seeds agree exactly, so their interval is one point away from zero,
    # but over other days the difference could have either sign.
    seeds = [pair(NOISE, OTHER, 0), pair(NOISE, OTHER, 1)]
    result = difference("llm", "random", seeds, COST, DayResampler(FAST), FAST)
    gap = sharpe(NOISE) - sharpe(OTHER)
    assert gap != 0.0 and result["seeds_interval"] == [pytest.approx(gap), pytest.approx(gap)]
    assert result["days_interval"]["21"][0] < 0.0 < result["days_interval"]["21"][1]
    assert not result["distinguishable"]


def test_a_run_that_selected_nothing_enters_a_comparison_as_zero_and_is_counted() -> None:
    entry = seed(
        0,
        baseline(0.0, 0.3, NOISE.tolist()),
        {"llm": nothing() | {"holdout_returns": [0.0] * 400}},
    )
    result = difference("llm", "buy_and_hold", [entry], COST, DayResampler(FAST), FAST)
    assert result["per_seed"] == [pytest.approx(-0.3)]
    assert (result["first_selected_nothing"], result["second_selected_nothing"]) == (1, 0)


def test_the_comparisons_are_fixed_before_any_result() -> None:
    systems = ["random", "llm", "llm_reflect"]
    assert comparisons(systems, ["llm", "llm_reflect"]) == [
        ("llm", "random", False),
        ("llm_reflect", "random", False),
        ("llm_reflect", "llm", False),
        ("random", "buy_and_hold", False),
        ("random", "momentum_12_1", False),
        ("llm", "buy_and_hold", False),
        ("llm", "momentum_12_1", False),
        ("llm_reflect", "buy_and_hold", False),
        ("llm_reflect", "momentum_12_1", False),
        ("llm", "random@llm", True),
        ("llm_reflect", "random@llm_reflect", True),
    ]
    assert len(comparisons(systems, [])) == 9  # no long run: no secondary comparison
    assert comparisons(["random"], []) == [
        ("random", "buy_and_hold", False),
        ("random", "momentum_12_1", False),
    ]
    assert len(comparisons(["random", "llm"], ["llm"])) == 1 + 4 + 1


# --- research against validation ---------------------------------------------------------


def candidate(research: float | None, validation: float | None) -> dict:
    return {
        "research": {"metrics": {"sharpe": research}},
        "validation": {"metrics": {"sharpe": validation}},
    }


def test_the_rank_correlation_is_computed_per_run_and_summarised_by_its_median() -> None:
    # Run 1: ranks [1, 2, 3, 4] against [1, 2, 4, 3]: 0.8 (see test_stats.py).
    first = [candidate(r, v) for r, v in [(1.0, 10.0), (2.0, 20.0), (3.0, 40.0), (4.0, 30.0)]]
    # Run 2: validation falls as research rises: -1.
    second = [candidate(r, v) for r, v in [(0.1, 0.9), (0.2, 0.5), (0.3, 0.1)]]
    # Run 3: only two candidates with both numbers: undefined.
    third = [candidate(0.1, 0.2), candidate(0.3, 0.1), candidate(0.5, None)]
    result = rank_correlation([first, second, third])
    assert result["per_seed"] == [pytest.approx(0.8), pytest.approx(-1.0), None]
    assert result["candidates"] == [4, 3, 2]
    assert result["median"] == pytest.approx(-0.1)  # of 0.8 and -1.0


# --- attempts and curves -----------------------------------------------------------------

RUN_A = [
    logged(1, status=INVALID_STRATEGY, elapsed_s=1.0),
    logged(2, 0.40, elapsed_s=2.0),
    logged(3, 0.60, elapsed_s=4.0),
]
RUN_B = [
    logged(1, 0.20, elapsed_s=0.5),
    logged(2, 0.10, elapsed_s=3.0),
    logged(3, 0.90, elapsed_s=8.0),
]


def test_the_attempts_of_a_system_are_counted_per_seed_and_in_total() -> None:
    summary = attempts_summary([RUN_A, RUN_B])
    assert (summary["runs"], summary["attempts"]) == (2, 6)
    assert summary["per_seed"] == [status_counts(RUN_A), status_counts(RUN_B)]
    assert summary["total"]["ok"] == 5 and summary["total"]["invalid_strategy"] == 1
    assert summary["total"]["eligible"] == 5


def test_the_curve_by_attempt_is_the_median_over_the_seeds_and_never_falls() -> None:
    curves = curves_summary([RUN_A, RUN_B])
    # After attempt 1: A has nothing yet, B has 0.20. A seed without a value
    # counts as the lowest, and with two seeds both middle values are needed:
    # no median yet. After 2: 0.40 and 0.20 -> 0.30. After 3: 0.60 and 0.90 -> 0.75.
    # (As first written this test expected 0.20 after attempt 1, the median of
    # the seeds that have a value. Drawn, that definition gave a best-so-far
    # curve that fell when a seed found its first strategy, so it was changed.)
    assert curves["by_attempt"]["median"] == [None, pytest.approx(0.30), pytest.approx(0.75)]
    assert curves["by_attempt"]["seeds"] == [[None, 0.40, 0.60], [0.20, 0.20, 0.90]]
    assert curves["run_seconds"] == [4.0, 8.0] and curves["median_run_seconds"] == 6.0


def test_the_curve_by_time_runs_from_the_first_finished_attempt_to_the_end_of_the_longest_run() -> (
    None
):
    by_time = curves_summary([RUN_A, RUN_B])["by_time"]
    grid, median = by_time["grid"], by_time["median"]
    assert grid[0] == pytest.approx(0.5) and grid[-1] == 8.0
    assert all(earlier < later for earlier, later in zip(grid, grid[1:], strict=False))
    assert len(grid) == len(median)
    # At 0.5 s only B has finished an attempt: one of two seeds, no median yet.
    # At the end both have a value: 0.60 and 0.90.
    assert median[0] is None and median[-1] == pytest.approx(0.75)
    # From 2 s on A has 0.40 and B 0.20: the median is 0.30.
    at_two = next(value for at, value in zip(grid, median, strict=True) if at >= 2.0)
    assert at_two == pytest.approx(0.30)
    # A median of curves that never fall never falls.
    drawn = [value for value in median if value is not None]
    assert all(earlier <= later for earlier, later in zip(drawn, drawn[1:], strict=False))


def test_with_three_seeds_the_median_is_the_middle_seed_once_it_has_a_value() -> None:
    # Best so far after each attempt:   attempt 1   2      3
    #   seed a                          0.50        0.50   0.50
    #   seed b                          None        None   0.10
    #   seed c                          None        0.30   0.30
    # Ordered with "no value" lowest, the middle of three is: None, 0.30, 0.30.
    # (The median of only the seeds that have a value would be 0.50, 0.40, 0.30:
    # a best-so-far curve that falls.)
    runs = [
        [logged(1, 0.50), logged(2, 0.10), logged(3, 0.20)],
        [logged(1, status=INVALID_STRATEGY), logged(2, status=INVALID_STRATEGY), logged(3, 0.10)],
        [logged(1, status=INVALID_STRATEGY), logged(2, 0.30), logged(3, 0.05)],
    ]
    assert curves_summary(runs)["by_attempt"]["median"] == [
        None,
        pytest.approx(0.30),
        pytest.approx(0.30),
    ]


def test_a_system_whose_runs_found_nothing_has_an_empty_curve() -> None:
    curves = curves_summary([[logged(1, status=INVALID_STRATEGY, elapsed_s=1.0)]])
    assert curves["by_attempt"]["median"] == [None]
    assert set(curves["by_time"]["median"]) == {None}


# --- a real small benchmark --------------------------------------------------------------


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Benchmark:
    """A benchmark with a long random run, taken through all four stages once."""
    directory = tmp_path_factory.mktemp("finished")
    bench = make_bench(directory, config=make_config(time_matched_attempts=30))
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    holdout_stage(bench)
    return bench


def stored(bench: Benchmark, name: str) -> dict[str, Any]:
    content: dict[str, Any] = json.loads((bench.directory / name).read_text(encoding="utf-8"))
    return content


def test_the_logs_of_a_run_are_found_by_their_place(finished: Benchmark) -> None:
    logs = find_logs(finished.directory)
    assert list(logs) == ["market"]
    assert set(logs["market"]) == {"random", "llm", "llm_reflect", "random_long"}
    assert [path.parent.name for path in logs["market"]["llm"]] == ["seed-0", "seed-1"]


def test_the_report_names_the_run_and_what_was_frozen(finished: Benchmark) -> None:
    report = analyse(finished.directory, FAST)
    manifest = stored(finished, "freeze_manifest.json")
    run = report["run"]
    assert run["name"] == "t" and run["kind"] == "exploratory"
    assert run["frozen"] and run["evaluated"]
    assert run["freeze_sha256"] == manifest["freeze_sha256"]
    assert run["selection_rule"] == manifest["selection_rule"]
    assert run["config"] == manifest["config"]
    assert run["model"]["model"] == "mock" and run["model"]["prompt_version"] == 2
    assert "system_prompt" not in run["model"]  # identified by its hash, not printed
    assert len(run["model"]["system_prompt_sha256"]) == 64
    assert report["settings"]["n_resamples"] == 300 and report["settings"]["mean_block"] == 21
    assert report["control"] is None  # this benchmark has no control part


def test_the_report_counts_the_attempts_that_are_in_the_logs(finished: Benchmark) -> None:
    part = analyse(finished.directory, FAST)["parts"][0]
    assert part["name"] == "market" and part["seeds"] == [0, 1]
    for system, budget in (("random", 12), ("llm", 12), ("llm_reflect", 12), ("random_long", 30)):
        records = [read_log(finished.log_path("market", system, number))[1] for number in (0, 1)]
        assert part["attempts"][system]["attempts"] == 2 * budget
        assert part["attempts"][system]["per_seed"] == [status_counts(run) for run in records]
        # The long run is drawn against time only: its attempts are not the
        # attempts the systems share, and there are tens of thousands of them.
        by_attempt = 0 if system == "random_long" else budget
        assert len(part["curves"][system]["by_attempt"]["median"]) == by_attempt
        assert len(part["curves"][system]["by_time"]["median"]) == 60
    # The mock model produces invalid replies and duplicates: the report lists them.
    total = part["attempts"]["llm"]["total"]
    assert total["invalid_json"] + total["invalid_strategy"] + total["llm_error"] > 0


def test_the_report_shows_the_selection_that_is_in_the_result_files(finished: Benchmark) -> None:
    part = analyse(finished.directory, FAST)["parts"][0]
    holdout = stored(finished, "holdout.json")
    assert list(part["selected"]) == [
        "random",
        "llm",
        "llm_reflect",
        "random@llm",
        "random@llm_reflect",
        "buy_and_hold",
        "momentum_12_1",
    ]
    for index, entry in enumerate(holdout["parts"]["market"]["seeds"]):
        for system in ("random", "llm", "llm_reflect"):
            row = part["selected"][system][index]
            assert row["attempt"] == entry["systems"][system]["selected"]
            for period in ("research", "validation", "holdout"):
                assert (
                    row[period]
                    == entry["systems"][system]["metrics"]["5"][period]["metrics"]["sharpe"]
                )
        row = part["selected"]["random@llm"][index]
        assert row["attempt"] == entry["time_matched"]["llm"]["selected"]
    assert part["time_matched"]["llm"]["budget"] == 30
    assert len(part["time_matched"]["llm"]["attempts"]) == 2


def test_the_report_makes_the_comparisons_it_says_it_makes(finished: Benchmark) -> None:
    report = analyse(finished.directory, FAST)
    part = report["parts"][0]
    made = [(d["first"], d["second"], d["secondary"]) for d in part["differences"]]
    assert made == comparisons(["random", "llm", "llm_reflect"], ["llm", "llm_reflect"])
    assert report["comparisons"] == 11
    for item in part["differences"]:
        low, high = item["days_interval"]["21"]
        assert low <= high and item["seeds_interval"][0] <= item["seeds_interval"][1]
        assert math.isfinite(item["mean"]) and len(item["per_seed"]) == 2
    # Every label has an interval per seed, a spread (systems only) and costs.
    assert set(part["sharpe_intervals"]) == set(part["selected"])
    assert set(part["seed_spread"]) == set(part["selected"]) - {"buy_and_hold", "momentum_12_1"}
    assert set(part["costs"]["random"]) == {"5", "0", "10"}
    assert set(part["rank_correlation"]) == {"random", "llm", "llm_reflect"}


def test_the_same_directory_gives_the_same_report(finished: Benchmark) -> None:
    first = json.dumps(analyse(finished.directory, FAST), sort_keys=True)
    assert first == json.dumps(analyse(finished.directory, FAST), sort_keys=True)
    json.loads(first)  # and it is plain JSON: no NaN, nothing that is not a JSON value
    assert "NaN" not in first


def test_a_run_that_stopped_after_research_gets_the_research_part_only(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    report = analyse(tmp_path, FAST)
    assert not report["run"]["frozen"] and not report["run"]["evaluated"]
    assert report["run"]["freeze_sha256"] is None and report["comparisons"] == 0
    part = report["parts"][0]
    assert set(part["attempts"]) == {"random", "llm", "llm_reflect"}
    assert "selected" not in part and "differences" not in part
    # Frozen but not evaluated: still the research part only.
    freeze_stage(bench)
    report = analyse(tmp_path, FAST)
    assert report["run"]["frozen"] and not report["run"]["evaluated"]
    assert "selected" not in report["parts"][0]


def test_a_directory_without_logs_is_not_a_run(tmp_path: Path) -> None:
    with pytest.raises(ProtocolError, match="no attempt log"):
        analyse(tmp_path, FAST)


def test_a_log_changed_after_the_freeze_is_not_reported(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    path = bench.log_path("market", "random", 1)
    # One space more inside a line: the same attempts to any reader, another file.
    original = path.read_bytes()
    changed = original.replace(b'"record"', b' "record"', 1)
    assert changed != original
    path.write_bytes(changed)
    with pytest.raises(ProtocolError, match="not the log that was frozen"):
        analyse(tmp_path, FAST)


def test_results_of_another_freeze_are_not_reported(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    holdout_stage(bench)
    path = tmp_path / "holdout.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["freeze_sha256"] = "0" * 64
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ProtocolError, match="another freeze"):
        analyse(tmp_path, FAST)
