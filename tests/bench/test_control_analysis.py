"""The analysis of the no-alpha control: true Sharpe ratios and the reference.

A real small benchmark with a control part is run through all four stages
(once for the module), then analysed. The control markets are development
markets of the small shape of these tests, generated from seeds 51 and 52;
the fresh markets of the analysis come from seeds 900.. and 950...
"""

import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.evaluator import ResearchEvaluator, SeenStrategies
from phantom_alpha.agents.log import read_log
from phantom_alpha.bench.analysis import BOOTSTRAP, analyse
from phantom_alpha.bench.config import ControlAnalysis, PartConfig
from phantom_alpha.bench.control import (
    CONTROL_FILE,
    REFERENCE_DIR,
    ReferenceSource,
    check_fresh_seeds,
    control_analysis,
    reference_benchmark,
    true_sharpes,
)
from phantom_alpha.bench.datasets import HOLDOUT, RESEARCH
from phantom_alpha.bench.ledger import read_ledger
from phantom_alpha.bench.protocol import (
    Benchmark,
    ProtocolError,
    StageOrderError,
    freeze_stage,
    holdout_stage,
    research_stage,
    validation_stage,
)
from phantom_alpha.bench.summary import beats
from phantom_alpha.data.config import ControlConfig
from phantom_alpha.data.control import generate_control
from phantom_alpha.data.panel import PricePanel, truncate
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.canonical import canonicalize
from phantom_alpha.engine.costs import DEFAULT_COSTS
from tests.bench.helpers import (
    LENGTHS,
    MARKET,
    TEST_LIMITS,
    FakeSource,
    control_toml,
    dev_control,
    make_bench,
    make_config,
    market,
    mock_llm,
)
from tests.dsl.helpers import MOMENTUM, sampled_strategies
from tests.engine.helpers import garbage_after

CONTROL_SEEDS = (51, 52)
ANALYSIS = ControlAnalysis(
    part="control",
    true_sharpe_paths=4,
    true_sharpe_first_seed=900,
    reference_realisations=6,
    reference_first_seed=950,
)
FAST = dataclasses.replace(BOOTSTRAP, n_resamples=200)
RESEARCH_ROWS = IndexRange(LENGTHS.warmup_days, LENGTHS.research_days)


def control_bench(directory: Path, analysis: ControlAnalysis | None = ANALYSIS) -> Benchmark:
    """A benchmark with a market part and a control part of two development markets."""
    control = dev_control(CONTROL_SEEDS)
    path = directory / "control_dev.toml"
    path.write_text(control_toml(control), encoding="utf-8")
    parts = (MARKET, PartConfig("control", None, str(path)))
    panels: dict[Any, Any] = {"market": market()}
    for position, seed in enumerate(CONTROL_SEEDS):
        panels[("control", position)] = generate_control(control, seed)[0]
    config = make_config(parts=parts, control_analysis=analysis, time_matched_attempts=20)
    return make_bench(directory / "run", config=config, source=FakeSource(panels))


@pytest.fixture(scope="module")
def analysed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Benchmark, dict[str, Any]]:
    bench = control_bench(tmp_path_factory.mktemp("control"))
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    holdout_stage(bench)
    content = control_analysis(bench)
    assert content is not None
    return bench, content


def holdout_of(bench: Benchmark) -> dict[str, Any]:
    content: dict[str, Any] = json.loads((bench.directory / "holdout.json").read_text("utf-8"))
    return content


# --- the true Sharpe ratio ---------------------------------------------------------------


def small_control() -> ControlConfig:
    return dev_control(())


def test_the_true_sharpe_is_the_mean_over_fresh_markets_of_the_research_period() -> None:
    control = small_control()
    strategies = {
        "momentum": MOMENTUM,
        **{f"s{k}": s for k, s in enumerate(sampled_strategies(3, seed=8))},
    }
    # The functions take canonical strategies; the research evaluator
    # canonicalises what it is given, so its canonical form is used for both.
    canonical = {}
    expected: dict[str, list[float]] = {name: [] for name in strategies}
    for seed in range(900, 904):
        panel = truncate(generate_control(control, seed)[0], RESEARCH_ROWS.end)
        # An independent path to the same number: the research loop's own
        # evaluator, which refuses any panel longer than the research period.
        evaluator = ResearchEvaluator(panel, RESEARCH_ROWS, DEFAULT_COSTS, TEST_LIMITS)
        for name, candidate in strategies.items():
            evaluation = evaluator.evaluate(candidate, SeenStrategies())
            assert evaluation.metrics is not None and evaluation.canonical is not None
            canonical[name] = evaluation.canonical
            expected[name].append(evaluation.metrics.sharpe)
    measured = true_sharpes(control, range(900, 904), canonical, DEFAULT_COSTS, TEST_LIMITS)
    assert set(measured) == {*strategies, "buy_and_hold"}
    for name, values in expected.items():
        defined = [value for value in values if not math.isnan(value)]
        assert measured[name].paths == 4 and measured[name].defined == len(defined)
        if defined:
            assert measured[name].mean == pytest.approx(sum(defined) / len(defined), rel=1e-12)


def test_the_standard_error_is_the_spread_of_the_markets_over_the_root_of_their_number() -> None:
    control = small_control()
    measured = true_sharpes(control, range(900, 904), {}, DEFAULT_COSTS, TEST_LIMITS)[
        "buy_and_hold"
    ]
    one_by_one = [
        true_sharpes(control, range(seed, seed + 1), {}, DEFAULT_COSTS, TEST_LIMITS)[
            "buy_and_hold"
        ].mean
        for seed in range(900, 904)
    ]
    mean = sum(one_by_one) / 4
    variance = sum((value - mean) ** 2 for value in one_by_one) / 3  # sample variance
    assert measured.mean == pytest.approx(mean)
    assert measured.standard_error == pytest.approx(math.sqrt(variance / 4))
    # One market: a mean, and no way to say how precise it is.
    single = true_sharpes(control, range(900, 901), {}, DEFAULT_COSTS, TEST_LIMITS)["buy_and_hold"]
    assert single.mean == pytest.approx(one_by_one[0]) and math.isnan(single.standard_error)
    assert single.to_json()["standard_error"] is None


def test_the_true_sharpe_does_not_depend_on_anything_after_the_research_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The look-ahead check of the engine's tests, applied here: every price
    # after the research period is replaced by garbage as the market comes
    # out of the generator. The true Sharpe must be identical to the last
    # bit, because it is computed on a panel cut at the end of research.
    control = small_control()
    strategies = {"momentum": MOMENTUM}
    clean = true_sharpes(control, range(900, 903), strategies, DEFAULT_COSTS, TEST_LIMITS)

    def spoiled(config: ControlConfig, seed: int) -> tuple[PricePanel, str]:
        panel, content_hash = generate_control(config, seed)
        return garbage_after(panel, LENGTHS.research_days - 1, seed=seed), content_hash

    # monkeypatch replaces a name for the length of this test and puts it back.
    monkeypatch.setattr("phantom_alpha.bench.control.generate_control", spoiled)
    assert true_sharpes(control, range(900, 903), strategies, DEFAULT_COSTS, TEST_LIMITS) == clean
    # The spoiling is real: the garbage starts right after the last research day.
    original = generate_control(control, 900)[0]
    changed = spoiled(control, 900)[0]
    assert (
        changed.adj_close[: LENGTHS.research_days] == original.adj_close[: LENGTHS.research_days]
    ).all()
    assert (
        changed.adj_close[LENGTHS.research_days :] != original.adj_close[LENGTHS.research_days :]
    ).all()


def test_a_strategy_that_never_invests_has_no_true_sharpe() -> None:
    never = {
        "dsl_version": "1",
        "signal": {"op": "drawdown", "window": 21},
        "portfolio": {"type": "top_k", "k": 2, "weighting": "equal", "min_score": 0.0},
        "rebalance": {"every": 5},
    }
    measured = true_sharpes(
        small_control(), range(900, 902), {"never": never}, DEFAULT_COSTS, TEST_LIMITS
    )
    assert measured["never"].defined == 0 and math.isnan(measured["never"].mean)
    assert measured["never"].to_json() == {
        "mean": None,
        "standard_error": None,
        "paths": 2,
        "defined": 0,
    }


# --- the seeds of the fresh markets ------------------------------------------------------


def test_a_fresh_market_may_not_be_one_of_the_control_runs_own_markets() -> None:
    control = dev_control(CONTROL_SEEDS)
    check_fresh_seeds(ANALYSIS, control)  # 900.. and 950..: fine
    for clash in (
        dataclasses.replace(ANALYSIS, true_sharpe_first_seed=50),  # 50..53 contains 51, 52
        dataclasses.replace(ANALYSIS, reference_first_seed=47),  # 47..52 contains 51, 52
    ):
        with pytest.raises(ProtocolError, match="realisations of the control part itself"):
            check_fresh_seeds(clash, control)


def test_the_reference_gets_market_number_i_from_seed_first_plus_i(tmp_path: Path) -> None:
    control = dev_control(CONTROL_SEEDS)
    source = ReferenceSource(control, 950)
    part = PartConfig("reference", None, "unused")
    third = source.load(part, 2, RESEARCH)
    assert "g1s952" in third.version and not third.protected
    assert third.panel.n_days == LENGTHS.research_days  # cut at the end of research
    expected, content_hash = generate_control(control, 952)
    assert third.content_sha256 == content_hash
    assert (source.load(part, 2, HOLDOUT).panel.adj_close == expected.adj_close).all()


# --- the whole analysis ------------------------------------------------------------------


def test_the_analysis_measures_every_strategy_the_control_part_selected(
    analysed: tuple[Benchmark, dict[str, Any]],
) -> None:
    bench, content = analysed
    selected = set()
    for entry in holdout_of(bench)["parts"]["control"]["seeds"]:
        for item in (*entry["systems"].values(), *entry["time_matched"].values()):
            if item["canonical_hash"] is not None:
                selected.add(item["canonical_hash"])
    assert selected and set(content["true_sharpe"]["strategies"]) == selected
    assert content["true_sharpe"]["paths"] == 4 and content["true_sharpe"]["first_seed"] == 900
    assert content["true_sharpe"]["scored_rows"] == [LENGTHS.warmup_days, LENGTHS.research_days]
    assert content["true_sharpe"]["buy_and_hold"]["paths"] == 4
    assert content["part"] == "control" and content["cost_bps"] == "5"
    # Nothing selected on the MARKET part is measured: the generator says
    # nothing about a strategy's worth on another kind of market.
    stored = json.loads((bench.directory / CONTROL_FILE).read_text(encoding="utf-8"))
    assert stored == content


def test_the_stored_true_sharpe_is_the_function_applied_to_the_frozen_seeds(
    analysed: tuple[Benchmark, dict[str, Any]],
) -> None:
    bench, content = analysed
    strategies = {}
    for entry in holdout_of(bench)["parts"]["control"]["seeds"]:
        for item in entry["systems"].values():
            if item["canonical"] is not None:
                strategies[item["canonical_hash"]] = item["canonical"]
    measured = true_sharpes(
        dev_control(CONTROL_SEEDS),
        ANALYSIS.true_sharpe_seeds(),
        strategies,
        bench.costs,
        bench.rule.eligibility,
    )
    for name in strategies:
        assert content["true_sharpe"]["strategies"][name] == measured[name].to_json()


def test_the_reference_is_a_benchmark_of_its_own_run_through_the_same_stages(
    analysed: tuple[Benchmark, dict[str, Any]],
) -> None:
    bench, content = analysed
    reference = content["reference"]
    directory = bench.directory / REFERENCE_DIR
    assert (reference["realisations"], reference["first_seed"]) == (6, 950)
    assert reference["n_attempts"] == bench.config.n_attempts
    manifest = json.loads((directory / "freeze_manifest.json").read_text(encoding="utf-8"))
    assert reference["freeze_sha256"] == manifest["freeze_sha256"]
    assert manifest["kind"] == "exploratory" and manifest["config"]["systems"] == ["random"]
    assert (
        manifest["selection_rule"]
        == json.loads((bench.directory / "freeze_manifest.json").read_text(encoding="utf-8"))[
            "selection_rule"
        ]
    )
    # Its holdout has its own line in its own ledger, not in the benchmark's.
    # (Each ledger also holds the line of its validation results, D-82.)
    assert len(read_ledger(directory / "holdout_ledger.jsonl", "holdout")) == 1
    assert len(read_ledger(bench.ledger, "holdout")) == 1
    for ledger in (directory / "holdout_ledger.jsonl", bench.ledger):
        assert [line["record"] for line in read_ledger(ledger)] == ["validation", "holdout"]
    # One market per position, generated from seed 950 + position.
    markets = reference["markets"]
    assert [m["position"] for m in markets] == [0, 1, 2, 3, 4, 5]
    assert all(f"g1s{950 + m['position']}" in m["dataset_version"] for m in markets)
    assert len({m["dataset_version"] for m in markets}) == 6


def test_the_reference_reports_what_random_search_selected_on_each_market(
    analysed: tuple[Benchmark, dict[str, Any]],
) -> None:
    bench, content = analysed
    directory = bench.directory / REFERENCE_DIR
    for market_entry in content["reference"]["markets"]:
        position = market_entry["position"]
        records = read_log(
            directory / "reference" / "random" / f"seed-{position}" / "attempts.jsonl"
        )[1]
        assert len(records) == bench.config.n_attempts
        if market_entry["selected"] is None:
            assert market_entry["research"]["selected"] is None
            continue
        # The research Sharpe of the selection is the one the research loop logged.
        logged_metrics = records[market_entry["selected"] - 1].metrics
        assert logged_metrics is not None
        assert market_entry["research"]["selected"] == pytest.approx(logged_metrics.sharpe)
        assert market_entry["research"]["buy_and_hold"] is not None
        assert market_entry["holdout"]["buy_and_hold"] is not None


def test_the_analysis_is_computed_once(analysed: tuple[Benchmark, dict[str, Any]]) -> None:
    bench, content = analysed
    files = {p: p.read_bytes() for p in bench.directory.rglob("*") if p.is_file()}
    messages: list[str] = []
    assert control_analysis(bench, messages.append) == content
    assert messages == []  # nothing was computed, so nothing was announced
    assert {p: p.read_bytes() for p in bench.directory.rglob("*") if p.is_file()} == files


def test_the_report_gives_the_controls_rates_as_they_follow_from_the_result_files(
    analysed: tuple[Benchmark, dict[str, Any]],
) -> None:
    bench, content = analysed
    report = analyse(bench.directory, FAST)
    control = report["control"]
    assert control["part"] == "control" and control["seeds"] == 2
    assert control["true_sharpe"]["paths"] == 4
    seeds = holdout_of(bench)["parts"]["control"]["seeds"]

    def sharpe_of(entry: dict[str, Any], period: str) -> float | None:
        value = entry["metrics"]["5"][period]["metrics"]["sharpe"]
        return None if value is None else float(value)

    for system in ("random", "llm", "llm_reflect"):
        phantom = passed = 0
        for entry in seeds:
            chosen = entry["systems"][system]
            hold = entry["baselines"]["buy_and_hold"]
            if chosen["selected"] is None:
                continue
            phantom += beats(sharpe_of(chosen, "research"), sharpe_of(hold, "research"))
            passed += beats(sharpe_of(chosen, "holdout"), sharpe_of(hold, "holdout"))
        summary = control["systems"][system]
        assert summary["phantom_alpha"]["successes"] == phantom
        assert summary["false_pass"]["successes"] == passed
        assert summary["phantom_alpha"]["trials"] == summary["false_pass"]["trials"] == 2
        assert summary["inflation"]["seeds"] == summary["selected"]
    assert {"random@llm", "random@llm_reflect"} <= set(control["systems"])
    reference = control["reference"]
    assert (reference["markets"], reference["group_size"]) == (6, 2)
    assert reference["phantom_alpha"]["trials"] == 6
    assert reference["phantom_alpha"]["by_group"]["groups"] == 3
    # The market part is reported too, and has no control section of its own.
    assert [part["name"] for part in report["parts"]] == ["market", "control"]


# --- order and refusals ------------------------------------------------------------------


def test_a_benchmark_without_the_table_has_no_control_analysis(tmp_path: Path) -> None:
    bench = control_bench(tmp_path, analysis=None)
    assert control_analysis(bench) is None
    assert not (bench.directory / CONTROL_FILE).exists()


def test_the_control_analysis_comes_after_the_holdout(tmp_path: Path) -> None:
    bench = control_bench(tmp_path)
    with pytest.raises(StageOrderError, match="after the holdout"):
        control_analysis(bench)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    with pytest.raises(StageOrderError, match="after the holdout"):
        control_analysis(bench)
    assert not (bench.directory / CONTROL_FILE).exists()
    assert not (bench.directory / REFERENCE_DIR).exists()


def test_an_analysis_of_another_freeze_is_refused(
    analysed: tuple[Benchmark, dict[str, Any]], tmp_path: Path
) -> None:
    bench, content = analysed
    # A copy of the finished run whose stored analysis names another freeze.
    copy = tmp_path / "copy"
    shutil.copytree(bench.directory, copy)
    (copy / CONTROL_FILE).write_text(
        json.dumps({**content, "freeze_sha256": "0" * 64}), encoding="utf-8"
    )
    moved = dataclasses.replace(bench, directory=copy, ledger=copy / "holdout_ledger.jsonl")
    with pytest.raises(ProtocolError, match="another freeze"):
        control_analysis(moved)
    with pytest.raises(ProtocolError, match="another freeze"):
        analyse(copy, FAST)


def test_a_strategy_only_a_cut_of_the_long_run_selected_is_measured_too(
    analysed: tuple[Benchmark, dict[str, Any]], tmp_path: Path
) -> None:
    # (Added after a planted bug: in the run of these tests every cut selects
    # a strategy that a system selected as well, so leaving the cuts out of
    # the analysis changed nothing.) A copy of the finished run in which one
    # cut is given a selection of its own: the analysis must measure it.
    bench, _content = analysed
    copy = tmp_path / "copy"
    shutil.copytree(bench.directory, copy)
    (copy / CONTROL_FILE).unlink()
    path = copy / "holdout.json"
    holdout = json.loads(path.read_text(encoding="utf-8"))
    cut = holdout["parts"]["control"]["seeds"][0]["time_matched"]["llm"]
    cut["selected"], cut["canonical_hash"] = 1, "only-the-cut-selected-this"
    cut["canonical"] = canonicalize(MOMENTUM)
    path.write_text(json.dumps(holdout), encoding="utf-8")
    moved = dataclasses.replace(bench, directory=copy, ledger=copy / "holdout_ledger.jsonl")
    content = control_analysis(moved)
    assert content is not None
    measured = content["true_sharpe"]["strategies"]["only-the-cut-selected-this"]
    expected = true_sharpes(
        dev_control(CONTROL_SEEDS),
        ANALYSIS.true_sharpe_seeds(),
        {"m": canonicalize(MOMENTUM)},
        bench.costs,
        bench.rule.eligibility,
    )["m"]
    assert measured == expected.to_json() and measured["defined"] == 4


def test_the_reference_uses_the_benchmarks_budget_costs_and_rule(tmp_path: Path) -> None:
    bench = control_bench(tmp_path)
    reference = reference_benchmark(bench, ANALYSIS, str(tmp_path / "control_dev.toml"))
    assert reference.directory == bench.directory / REFERENCE_DIR
    assert reference.rule is bench.rule and reference.costs == bench.costs
    config = reference.config
    assert config.systems == ("random",) and config.seeds == (0, 1, 2, 3, 4, 5)
    assert config.n_attempts == bench.config.n_attempts
    assert config.time_matched_attempts is None and config.control_analysis is None
    assert reference.ledger != bench.ledger
