"""The four stages: their order, what they refuse, and what never reaches the research loop."""

import dataclasses
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.agents.llm import LLMUnavailableError
from phantom_alpha.agents.log import read_log, without_timing
from phantom_alpha.agents.mock_llm import DEMO_FAULTS, MockLLM
from phantom_alpha.bench.config import SYSTEM_RANDOM, SYSTEMS, PartConfig
from phantom_alpha.bench.datasets import HOLDOUT, RESEARCH, VALIDATION
from phantom_alpha.bench.evaluate import BASELINES, BUY_AND_HOLD, PeriodEvaluator
from phantom_alpha.bench.freeze import FREEZE_FILE, HASH_KEY
from phantom_alpha.bench.ledger import (
    HOLDOUT_RECORD,
    RESEARCH_RECORD,
    VALIDATION_RECORD,
    read_ledger,
)
from phantom_alpha.bench.protocol import (
    FINAL,
    HOLDOUT_FILE,
    VALIDATION_FILE,
    Benchmark,
    FreezeMismatchError,
    ProtectedDataError,
    ProtocolError,
    StageOrderError,
    expected_runs,
    freeze_stage,
    holdout_stage,
    research_stage,
    same_code,
    validation_stage,
)
from phantom_alpha.bench.selection import SelectionRule, select, shortlist
from phantom_alpha.bench.systems import LLMSettings
from phantom_alpha.data.panel import truncate
from phantom_alpha.data.splits import make_splits_from_lengths
from phantom_alpha.engine.costs import DEFAULT_COSTS, CostModel
from tests.agents.helpers import RecordingLLM, log_lines
from tests.bench.helpers import (
    LENGTHS,
    MARKET,
    PROVISIONAL_SELECTION,
    TEST_RULE,
    FakeSource,
    make_bench,
    make_config,
    market,
    mock_llm,
)
from tests.engine.helpers import garbage_after

SPLITS = make_splits_from_lengths(LENGTHS.total_days, LENGTHS)


def run_all(bench: Benchmark) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    research_stage(bench, mock_llm())
    return freeze_stage(bench), validation_stage(bench), holdout_stage(bench)


def logs(bench: Benchmark) -> dict[Path, bytes]:
    """Every attempt log of a benchmark, byte for byte."""
    paths = [bench.log_path(k.part.name, k.system, k.seed) for k in expected_runs(bench.config)]
    return {path: path.read_bytes() for path in paths}


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> tuple[Benchmark, dict[str, Any]]:
    """One benchmark run through all four stages, shared by the tests that only read it."""
    bench = make_bench(tmp_path_factory.mktemp("finished"))
    manifest, validation, holdout = run_all(bench)
    return bench, {"freeze": manifest, "validation": validation, "holdout": holdout}


# --- the stages run in order and produce their files -----------------------------------------


def test_the_four_stages_run_in_order(finished: tuple[Benchmark, dict[str, Any]]) -> None:
    bench, out = finished
    for key in expected_runs(bench.config):
        header, records = read_log(bench.log_path(key.part.name, key.system, key.seed))
        assert len(records) == 12
        assert (header.system, header.seed, header.kind) == (key.system, key.seed, "exploratory")
        assert header.run_id == f"t/market/{key.system}/seed-{key.seed}"
        assert header.panel_days == SPLITS.research.end  # the run held research rows only
    assert len(expected_runs(bench.config)) == 6  # 1 part x 2 seeds x 3 systems
    for name in (FREEZE_FILE, VALIDATION_FILE, HOLDOUT_FILE):
        assert (bench.directory / name).exists()
    freeze_hash = out["freeze"][HASH_KEY]
    assert out["validation"][HASH_KEY] == freeze_hash == out["holdout"][HASH_KEY]
    assert len(freeze_hash) == 64


def test_the_selection_in_the_file_is_the_rule_applied_to_the_logs(
    finished: tuple[Benchmark, dict[str, Any]],
) -> None:
    # Recomputed here from the logs and the engine, without the stage's code.
    bench, out = finished
    panel = truncate(market(), SPLITS.validation.end)
    evaluator = PeriodEvaluator(panel, SPLITS.validation, DEFAULT_COSTS, bench.rule.eligibility)
    some_selected = 0
    for index, seed in enumerate(bench.config.seeds):
        stored = out["validation"]["parts"]["market"]["seeds"][index]
        assert stored["seed"] == seed
        for system in SYSTEMS:
            _header, records = read_log(bench.log_path("market", system, seed))
            listed = shortlist(records, 5)
            results = {a: evaluator.strategy(records[a - 1].canonical).period for a in listed}
            assert stored["systems"][system]["shortlist"] == listed
            assert stored["systems"][system]["selected"] == select(listed, results)
            some_selected += stored["systems"][system]["selected"] is not None
            # Every evaluated strategy has its validation numbers, for the report.
            attempts = [c["attempt"] for c in stored["systems"][system]["candidates"]]
            assert attempts == [r.attempt for r in records if r.status == "ok"]
            for candidate in stored["systems"][system]["candidates"]:
                if candidate["attempt"] in results:
                    expected = results[candidate["attempt"]]
                    assert candidate["validation"]["eligible"] == expected.eligible
                    assert candidate["validation"]["metrics"]["cagr"] == expected.score.cagr
    assert some_selected > 0  # the test would prove little if no run selected anything


def test_the_holdout_file_holds_each_selected_strategy_and_each_baseline(
    finished: tuple[Benchmark, dict[str, Any]],
) -> None:
    bench, out = finished
    panel = market()
    evaluator = PeriodEvaluator(panel, SPLITS.holdout, DEFAULT_COSTS, bench.rule.eligibility)
    assert out["holdout"]["cost_bps"] == "5"
    for index, seed in enumerate(bench.config.seeds):
        stored = out["holdout"]["parts"]["market"]["seeds"][index]
        assert stored["holdout_rows"] == [SPLITS.holdout.start, SPLITS.holdout.end]
        assert set(stored["baselines"]) == set(BASELINES)
        hold = stored["baselines"][BUY_AND_HOLD]
        expected = evaluator.baseline(BUY_AND_HOLD)
        assert hold["holdout_returns"] == [float(v) for v in expected.returns]
        assert hold["metrics"]["5"][HOLDOUT]["metrics"]["cagr"] == expected.period.score.cagr
        # Three cost levels, three periods each, and no re-selection between them.
        assert set(hold["metrics"]) == {"5", "0", "10"}
        assert set(hold["metrics"]["0"]) == {RESEARCH, VALIDATION, HOLDOUT}
        selected_before = out["validation"]["parts"]["market"]["seeds"][index]["systems"]
        for system in SYSTEMS:
            entry = stored["systems"][system]
            assert entry["selected"] == selected_before[system]["selected"]
            _header, records = read_log(bench.log_path("market", system, seed))
            if entry["selected"] is None:
                assert entry["canonical"] is None
                assert entry["holdout_returns"] == [0.0] * SPLITS.holdout.n_days  # cash
                continue
            record = records[entry["selected"] - 1]
            assert entry["canonical_hash"] == record.canonical_hash
            result = evaluator.strategy(record.canonical)
            assert entry["holdout_returns"] == [float(v) for v in result.returns]
            # Higher costs can only lower what the same strategy earned.
            cagr = {c: entry["metrics"][c][HOLDOUT]["metrics"]["cagr"] for c in ("0", "5", "10")}
            assert cagr["0"] >= cagr["5"] >= cagr["10"]
            # The research numbers in the file are the ones in the log.
            assert entry["metrics"]["5"][RESEARCH]["metrics"]["sharpe"] == record.metrics.sharpe


def test_the_validation_file_holds_the_baselines_on_research_and_validation(
    finished: tuple[Benchmark, dict[str, Any]],
) -> None:
    # Added after a planted bug survived: the baselines' research numbers
    # were replaced by their validation numbers and no test noticed.
    bench, out = finished
    full = market()
    for index in range(len(bench.config.seeds)):
        stored = out["validation"]["parts"]["market"]["seeds"][index]["baselines"]
        assert set(stored) == set(BASELINES)
        for name in BASELINES:
            for period, rows in ((RESEARCH, SPLITS.research), (VALIDATION, SPLITS.validation)):
                evaluator = PeriodEvaluator(
                    truncate(full, rows.end), rows, DEFAULT_COSTS, bench.rule.eligibility
                )
                expected = evaluator.baseline(name).period
                assert stored[name][period]["metrics"]["cagr"] == expected.score.cagr
                assert stored[name][period]["metrics"]["max_drawdown"] == (
                    expected.score.max_drawdown
                )
                assert stored[name][period]["eligible"] == expected.eligible
            assert stored[name][RESEARCH] != stored[name][VALIDATION]
            assert HOLDOUT not in stored[name]  # no holdout number before the holdout stage


def test_the_other_cost_levels_are_really_other_costs(
    finished: tuple[Benchmark, dict[str, Any]],
) -> None:
    # Added after a planted bug survived: every cost level was computed at the
    # benchmark's own cost, and "higher costs earn no more" still held.
    bench, out = finished
    full = market()
    stored = out["holdout"]["parts"]["market"]["seeds"][0]["baselines"]["momentum_12_1"]
    for bps in (0.0, 5.0, 10.0):
        costs = CostModel(commission_bps=0.0, slippage_bps=bps)
        for period, rows in (
            (RESEARCH, SPLITS.research),
            (VALIDATION, SPLITS.validation),
            (HOLDOUT, SPLITS.holdout),
        ):
            evaluator = PeriodEvaluator(
                truncate(full, rows.end), rows, costs, bench.rule.eligibility
            )
            expected = evaluator.baseline("momentum_12_1").period.score
            assert stored["metrics"][f"{bps:g}"][period]["metrics"]["cagr"] == expected.cagr
    # A strategy that trades earns strictly less at a higher cost.
    assert stored["metrics"]["5"][HOLDOUT]["metrics"]["turnover"] > 0.0
    cagr = [stored["metrics"][cost][HOLDOUT]["metrics"]["cagr"] for cost in ("0", "5", "10")]
    assert cagr[0] > cagr[1] > cagr[2]


def test_the_stage_selects_from_the_shortlist_and_from_nowhere_else(tmp_path: Path) -> None:
    # Added after a planted bug survived: the stage selected among all
    # evaluated strategies, and on the shared run the answer was the same.
    # With a shortlist of one, a run can only select its best research
    # strategy or nothing, and here other strategies did better on validation.
    rule = SelectionRule("one", TEST_RULE.eligibility, 1)
    config = make_config(selection_version="one", n_attempts=20, seeds=(0, 1, 2))
    bench = make_bench(tmp_path, rule=rule, config=config)
    _manifest, validation, _holdout = run_all(bench)
    better_outside = 0
    for entry in validation["parts"]["market"]["seeds"]:
        for system in SYSTEMS:
            stored = entry["systems"][system]
            listed = stored["shortlist"]
            assert len(listed) <= 1
            if not listed:
                assert stored["selected"] is None
                continue
            by_attempt = {c["attempt"]: c["validation"] for c in stored["candidates"]}
            top = by_attempt[listed[0]]
            assert stored["selected"] == (listed[0] if top["eligible"] else None)
            bar = top["metrics"]["sharpe"] if top["eligible"] else float("-inf")
            better_outside += any(
                result["eligible"] and result["metrics"]["sharpe"] > bar
                for attempt, result in by_attempt.items()
                if attempt != listed[0]
            )
    assert better_outside > 0  # otherwise this test could not tell the difference


def test_a_run_that_selects_nothing_holds_cash_and_is_reported_as_such(tmp_path: Path) -> None:
    # Limits nothing can meet: no strategy is eligible, the shortlists are empty.
    impossible = EligibilityRule(
        version="none", max_drawdown=1e-9, max_turnover=1e-9, min_exposure=1.0
    )
    rule = SelectionRule("none", impossible, 5)
    config = make_config(selection_version="none", systems=(SYSTEM_RANDOM,), seeds=(0,))
    bench = make_bench(tmp_path, rule=rule, config=config)
    _manifest, validation, holdout = run_all(bench)
    assert validation["parts"]["market"]["seeds"][0]["systems"]["random"] == {
        "shortlist": [],
        "selected": None,
        "candidates": validation["parts"]["market"]["seeds"][0]["systems"]["random"]["candidates"],
    }
    entry = holdout["parts"]["market"]["seeds"][0]["systems"]["random"]
    assert entry["selected"] is None and entry["canonical_hash"] is None
    assert entry["holdout_returns"] == [0.0] * SPLITS.holdout.n_days
    assert entry["metrics"]["5"][HOLDOUT]["metrics"]["sharpe"] is None  # undefined, not zero
    assert entry["metrics"]["5"][HOLDOUT]["metrics"]["exposure"] == 0.0


# --- the order is enforced ---------------------------------------------------------------------


def test_nothing_can_be_frozen_before_every_run_is_complete(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    with pytest.raises(StageOrderError, match="research is not complete"):
        freeze_stage(bench)
    # One part done out of two is not complete either.
    other = PartConfig(name="second", dataset="test-market", control=None)
    two_parts = make_bench(
        tmp_path,
        config=make_config(parts=(MARKET, other)),
        source=FakeSource({"market": market(), "second": market(seed=4)}),
    )
    research_stage(two_parts, mock_llm(), parts=["market"])
    with pytest.raises(StageOrderError, match="second"):
        freeze_stage(two_parts)
    research_stage(two_parts, mock_llm(), parts=["second"])
    assert freeze_stage(two_parts)["run_id"] == "t"


def test_a_run_that_stopped_half_way_cannot_be_frozen(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    path = bench.log_path("market", "llm", 1)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-3]), encoding="utf-8")  # as if it was killed at attempt 9
    with pytest.raises(StageOrderError, match="holds 9 of 12 attempts"):
        freeze_stage(bench)
    research_stage(bench, mock_llm())  # the same command continues it
    freeze_stage(bench)


def test_validation_and_holdout_refuse_to_run_out_of_order(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    with pytest.raises(StageOrderError, match="validation comes after the freeze"):
        validation_stage(bench)
    with pytest.raises(StageOrderError, match="holdout comes after the freeze"):
        holdout_stage(bench)
    research_stage(bench, mock_llm())
    with pytest.raises(StageOrderError, match="validation comes after the freeze"):
        validation_stage(bench)
    freeze_stage(bench)
    with pytest.raises(StageOrderError, match="holdout comes after validation"):
        holdout_stage(bench)
    assert not (bench.directory / HOLDOUT_FILE).exists()
    assert read_ledger(bench.ledger) == []
    validation_stage(bench)
    holdout_stage(bench)


def test_after_the_freeze_no_research_run_is_made_or_continued(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    before = logs(bench)
    freeze_stage(bench)
    with pytest.raises(StageOrderError, match="is frozen"):
        research_stage(bench, mock_llm())
    assert logs(bench) == before


def test_an_unknown_part_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ProtocolError, match="unknown parts"):
        research_stage(make_bench(tmp_path), mock_llm(), parts=["control"])


# --- nothing changes after the freeze ----------------------------------------------------------


def test_a_log_changed_after_the_freeze_stops_the_later_stages(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    path = bench.log_path("market", "random", 0)
    original = path.read_bytes()
    # A better Sharpe for one attempt: the edit a cheat would make. The file
    # is still a well-formed log.
    edited = re.sub(rb'"sharpe":[^,}]+', b'"sharpe":9.5', original, count=1)
    assert edited != original
    path.write_bytes(edited)
    read_log(path)
    with pytest.raises(FreezeMismatchError, match="market/random/seed-0"):
        validation_stage(bench)
    # Bytes after the last complete line change no attempt, and are noticed too.
    path.write_bytes(original + b'{"record"')
    with pytest.raises(FreezeMismatchError, match="changed since it was frozen"):
        validation_stage(bench)
    assert not (bench.directory / VALIDATION_FILE).exists()
    path.write_bytes(original)
    validation_stage(bench)
    path.write_bytes(edited)
    with pytest.raises(FreezeMismatchError, match="market/random/seed-0"):
        holdout_stage(bench)
    assert read_ledger(bench.ledger, HOLDOUT_RECORD) == []


@pytest.mark.parametrize(
    "change",
    [
        {"git_commit": "fffffff"},
        {"code_version": "9.9.9"},
        {"config": make_config(sensitivity_bps=(0.0, 20.0))},
        {"config": make_config(llm="configs/llm.toml")},
    ],
)
def test_a_setting_changed_after_the_freeze_stops_the_later_stages(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    changed = dataclasses.replace(bench, **change)
    with pytest.raises(FreezeMismatchError, match="changed since it was frozen"):
        validation_stage(changed)
    with pytest.raises(FreezeMismatchError, match="changed since it was frozen"):
        freeze_stage(changed)  # a second freeze of something else is refused too
    assert freeze_stage(bench)[HASH_KEY] == validation_stage(bench)[HASH_KEY]


def test_a_rule_changed_after_the_research_cannot_be_frozen(tmp_path: Path) -> None:
    # The runs told their agents the limits and recorded eligibility under
    # them. Selecting under other limits would be another experiment.
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    stricter = EligibilityRule(
        version="1-provisional", max_drawdown=0.20, max_turnover=24.0, min_exposure=0.20
    )
    changed = dataclasses.replace(bench, rule=SelectionRule("1-provisional", stricter, 5))
    with pytest.raises(FreezeMismatchError, match="eligibility"):
        freeze_stage(changed)


def test_data_changed_after_the_freeze_is_noticed(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    other_data = dataclasses.replace(bench, source=FakeSource({"market": market(seed=9)}))
    with pytest.raises(FreezeMismatchError, match="content hash"):
        validation_stage(other_data)


def test_validation_results_of_another_freeze_are_not_used(tmp_path: Path) -> None:
    # Someone removes the manifest after validation and freezes again as
    # another experiment. The validation results on the disk belong to the
    # first freeze: they are neither returned nor used for the holdout.
    # (Until D-81 the second freeze of this test was made "with other code",
    # by another commit. That is now refused at the freeze itself, which the
    # next test checks; another cost level still gives another freeze.)
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    (bench.directory / FREEZE_FILE).unlink()
    refrozen = dataclasses.replace(bench, config=make_config(sensitivity_bps=(0.0, 20.0)))
    freeze_stage(refrozen)
    with pytest.raises(FreezeMismatchError, match="belongs to another freeze"):
        validation_stage(refrozen)
    with pytest.raises(FreezeMismatchError, match="belongs to another freeze"):
        holdout_stage(refrozen)
    assert read_ledger(bench.ledger, HOLDOUT_RECORD) == []


@pytest.mark.parametrize(
    "change", [{"git_commit": "fffffff"}, {"git_commit": None}, {"code_version": "9.9.9"}]
)
def test_runs_are_frozen_by_the_code_that_made_them_and_by_no_other(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    # A freeze names one commit. If it could be another commit than the one
    # in the headers of the runs, the code could change between the research
    # and the freeze and the manifest would not show it (D-81).
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    other_code = dataclasses.replace(bench, **change)
    with pytest.raises(FreezeMismatchError, match="by this code"):
        freeze_stage(other_code)
    assert not (bench.directory / FREEZE_FILE).exists()
    freeze_stage(bench)


def test_the_parts_of_one_freeze_were_made_by_one_commit(tmp_path: Path) -> None:
    # The research of two parts is run in two sessions. A commit between them
    # that changes the code gives the second part another commit, and then
    # neither commit can freeze both.
    other = PartConfig(name="control", dataset="test-market", control=None)
    source = FakeSource({"market": market(), "control": market(seed=4)})
    first = make_bench(tmp_path, source=source, config=make_config(parts=(MARKET, other)))
    research_stage(first, mock_llm(), ["market"])
    second = dataclasses.replace(first, git_commit="fffffff")
    research_stage(second, mock_llm(), ["control"])
    for bench in (first, second):
        with pytest.raises(FreezeMismatchError, match="git_commit"):
            freeze_stage(bench)


def test_the_freeze_manifest_itself_cannot_be_edited(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    path = bench.directory / FREEZE_FILE
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"shortlist_size": 5', '"shortlist_size": 6'), encoding="utf-8")
    with pytest.raises(Exception, match="does not match its own hash"):
        validation_stage(bench)


# --- every stage can be run again and computes nothing twice ---------------------------------


def test_running_a_stage_again_returns_what_is_stored(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    manifest, validation, holdout = run_all(bench)
    files = {
        name: (bench.directory / name).read_bytes()
        for name in (FREEZE_FILE, VALIDATION_FILE, HOLDOUT_FILE)
    }
    source = FakeSource()
    again = dataclasses.replace(bench, source=source)
    assert freeze_stage(again) == manifest
    assert validation_stage(again) == validation
    assert holdout_stage(again) == holdout
    for name, content in files.items():
        assert (bench.directory / name).read_bytes() == content
    # Nothing beyond the research period was loaded for the second pass.
    assert {upto for _part, _index, upto in source.loads} == {RESEARCH}


def test_the_holdout_is_evaluated_once_and_the_ledger_says_so(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    manifest, _validation, holdout = run_all(bench)
    (entry,) = read_ledger(bench.ledger, HOLDOUT_RECORD)
    assert entry["record"] == "holdout"
    assert entry[HASH_KEY] == manifest[HASH_KEY]
    assert (entry["run_id"], entry["kind"]) == ("t", "exploratory")
    # What was evaluated: per seed, two baselines and one entry per system.
    assert len(entry["evaluated"]) == 2 * (2 + 3)
    assert {item.get("system") or item["baseline"] for item in entry["evaluated"]} == {
        *SYSTEMS,
        *BASELINES,
    }
    assert "utc" in entry["timing"]
    assert holdout_stage(bench) == holdout
    assert holdout_stage(bench) == holdout
    assert len(read_ledger(bench.ledger, HOLDOUT_RECORD)) == 1


def test_a_second_experiment_is_a_second_line_in_the_same_ledger(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    first = make_bench(tmp_path / "a", ledger=ledger)
    second = make_bench(tmp_path / "b", ledger=ledger, config=make_config(n_attempts=11))
    run_all(first)
    run_all(second)
    hashes = [entry[HASH_KEY] for entry in read_ledger(ledger, HOLDOUT_RECORD)]
    assert len(hashes) == 2 and hashes[0] != hashes[1]


def test_a_holdout_result_that_was_lost_or_altered_is_not_computed_again(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    run_all(bench)
    path = bench.directory / HOLDOUT_FILE
    stored = path.read_bytes()
    path.write_bytes(stored.replace(b"0.0", b"0.1", 1))
    with pytest.raises(ProtocolError, match="not evaluated a second time"):
        holdout_stage(bench)
    path.unlink()
    with pytest.raises(ProtocolError, match="not evaluated a second time"):
        holdout_stage(bench)
    assert len(read_ledger(bench.ledger, HOLDOUT_RECORD)) == 1
    path.write_bytes(stored)
    holdout_stage(bench)


# --- the ledger also records validations and searches on protected data (D-82) ---------------


def test_validation_results_are_a_line_in_the_ledger_with_the_hash_of_their_file(
    tmp_path: Path,
) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    manifest = freeze_stage(bench)
    assert read_ledger(bench.ledger) == []
    validation_stage(bench)
    (line,) = read_ledger(bench.ledger)
    assert line["record"] == "validation" and line[HASH_KEY] == manifest[HASH_KEY]
    assert (line["run_id"], line["kind"]) == ("t", "exploratory") and "utc" in line["timing"]
    stored = (bench.directory / VALIDATION_FILE).read_bytes()
    assert line["results_sha256"] == hashlib.sha256(stored).hexdigest()
    validation_stage(bench)  # asking again is not a second validation
    assert len(read_ledger(bench.ledger)) == 1
    holdout_stage(bench)
    assert [entry["record"] for entry in read_ledger(bench.ledger)] == ["validation", "holdout"]
    assert len(read_ledger(bench.ledger, VALIDATION_RECORD)) == 1


def test_a_selection_edited_after_validation_is_not_evaluated(tmp_path: Path) -> None:
    # The holdout stage reads what each run selected from validation.json.
    # Someone who edits that file after seeing the validation numbers would
    # choose what the holdout evaluates. The ledger line holds the hash of
    # the file as it was written.
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation = validation_stage(bench)
    path = bench.directory / VALIDATION_FILE
    original = path.read_bytes()
    chosen = validation["parts"]["market"]["seeds"][0]["systems"][SYSTEM_RANDOM]
    other = next(attempt for attempt in chosen["shortlist"] if attempt != chosen["selected"])
    chosen["selected"] = other
    path.write_text(json.dumps(validation, indent=1) + "\n", encoding="utf-8")
    assert path.read_bytes() != original
    with pytest.raises(ProtocolError, match="not the validation result recorded"):
        holdout_stage(bench)
    with pytest.raises(ProtocolError, match="not the validation result recorded"):
        validation_stage(bench)
    assert not (bench.directory / HOLDOUT_FILE).exists()
    assert read_ledger(bench.ledger, HOLDOUT_RECORD) == []
    path.write_bytes(original)
    holdout_stage(bench)


def test_validation_results_without_their_line_are_not_used(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    bench.ledger.unlink()
    with pytest.raises(ProtocolError, match="no line for this freeze"):
        validation_stage(bench)
    with pytest.raises(ProtocolError, match="no line for this freeze"):
        holdout_stage(bench)
    assert not bench.ledger.exists() and not (bench.directory / HOLDOUT_FILE).exists()


def test_a_validation_interrupted_after_its_line_writes_the_recorded_file_or_nothing(
    tmp_path: Path,
) -> None:
    # The line is written before the file. A process that dies in between
    # leaves a line without a file: the file is then computed again, and it
    # must be the file the line recorded.
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    path = bench.directory / VALIDATION_FILE
    original = path.read_bytes()
    path.unlink()
    validation_stage(bench)
    assert path.read_bytes() == original and len(read_ledger(bench.ledger)) == 1
    path.unlink()
    line = bench.ledger.read_text(encoding="utf-8")
    recorded = hashlib.sha256(original).hexdigest()
    bench.ledger.write_text(line.replace(recorded, "0" * 64), encoding="utf-8")
    with pytest.raises(ProtocolError, match="records other validation results"):
        validation_stage(bench)
    assert not path.exists()


def final_bench(directory: Path, **changes: Any) -> Benchmark:
    """A final run on a market that counts as protected."""
    settings: dict[str, Any] = {
        "kind": FINAL,
        "rule": TEST_RULE,
        "config": make_config(selection_version="test"),
        "source": FakeSource(protected=("market",)),
    }
    settings.update(changes)
    return make_bench(directory, **settings)


class ServerDown:
    """A model client whose server is not running."""

    def settings(self) -> dict[str, object]:
        raise LLMUnavailableError("the server cannot be reached")


def test_a_final_run_says_in_the_ledger_that_it_begins_a_search_on_protected_data(
    tmp_path: Path,
) -> None:
    bench = final_bench(tmp_path)
    # The server is down: the research stops at the first LLM run. The line
    # is there all the same, because it is written before the first log.
    down = LLMSettings(ServerDown(), 0.7, 400, 300)  # type: ignore[arg-type]
    with pytest.raises(LLMUnavailableError):
        research_stage(bench, down)
    (line,) = read_ledger(bench.ledger)
    assert line["record"] == "research"
    assert (line["run_id"], line["kind"], line["part"]) == ("t", "final", "market")
    assert [version[:10] for version in line["datasets"]] == ["market-t0-", "market-t1-"]
    assert line["config_sha256"] == bench.config.sha256()
    assert (line["code_version"], line["git_commit"]) == ("0.1.0", "0123abc")
    assert "utc" in line["timing"]
    # Continuing the interrupted research is the same search: no second line.
    research_stage(bench, mock_llm())
    research_stage(bench, mock_llm())
    assert len(read_ledger(bench.ledger)) == 1
    freeze_stage(bench)
    validation_stage(bench)
    holdout_stage(bench)
    records = [entry["record"] for entry in read_ledger(bench.ledger)]
    assert records == ["research", "validation", "holdout"]


def test_a_search_that_is_thrown_away_and_started_again_is_a_second_line(tmp_path: Path) -> None:
    # What the line is for: a search on protected data that was looked at,
    # removed and repeated must not look like one search.
    bench = final_bench(tmp_path / "run", ledger=tmp_path / "ledger.jsonl")
    research_stage(bench, mock_llm())
    shutil.rmtree(bench.directory)
    research_stage(bench, mock_llm())
    renamed = final_bench(
        tmp_path / "other",
        ledger=tmp_path / "ledger.jsonl",
        config=make_config(selection_version="test", name="again"),
    )
    research_stage(renamed, mock_llm())
    lines = read_ledger(tmp_path / "ledger.jsonl", RESEARCH_RECORD)
    assert [line["run_id"] for line in lines] == ["t", "t", "again"]


def test_only_a_final_run_on_protected_data_records_its_search(tmp_path: Path) -> None:
    protected = FakeSource(protected=("market",))
    exploratory = make_bench(tmp_path / "exploratory", source=protected)
    research_stage(exploratory, mock_llm())
    assert not exploratory.ledger.exists()
    unprotected = final_bench(tmp_path / "open", source=FakeSource())
    research_stage(unprotected, mock_llm())
    assert not unprotected.ledger.exists()
    # Two parts, one of them protected, run part by part: one line, for that part.
    other = PartConfig(name="control", dataset="test-market", control=None)
    source = FakeSource({"market": market(), "control": market(seed=4)}, protected=("control",))
    config = make_config(selection_version="test", parts=(MARKET, other))
    bench = final_bench(tmp_path / "two", source=source, config=config)
    research_stage(bench, mock_llm(), ["market"])
    assert not bench.ledger.exists()
    research_stage(bench, mock_llm(), ["control"])
    (line,) = read_ledger(bench.ledger)
    assert (line["record"], line["part"]) == ("research", "control")
    # The line was written without loading a row after the research period.
    assert {upto for _part, _index, upto in source.loads} == {RESEARCH}


# --- exploratory and final ---------------------------------------------------------------------


def test_an_exploratory_run_stops_after_research_on_protected_data(tmp_path: Path) -> None:
    # "Protected" is real data and the final control realisations. Research
    # and the freeze are allowed; no validation or holdout number is computed.
    source = FakeSource(protected=("market",))
    bench = make_bench(tmp_path, source=source)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    with pytest.raises(ProtectedDataError, match="validation numbers may only be computed"):
        validation_stage(bench)
    with pytest.raises((ProtectedDataError, StageOrderError)):
        holdout_stage(bench)
    assert not (bench.directory / VALIDATION_FILE).exists()
    assert not (bench.directory / HOLDOUT_FILE).exists()
    assert read_ledger(bench.ledger) == []
    # The refusal came before any later row was loaded.
    assert {upto for _part, _index, upto in source.loads} == {RESEARCH}


def test_the_holdout_of_protected_data_is_refused_even_with_validation_results(
    tmp_path: Path,
) -> None:
    # Validation results made while the data counted as open do not unlock the
    # holdout once it is protected.
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    protected = dataclasses.replace(bench, source=FakeSource(protected=("market",)))
    with pytest.raises(ProtectedDataError, match="holdout numbers may only be computed"):
        holdout_stage(protected)
    assert read_ledger(bench.ledger, HOLDOUT_RECORD) == []


def test_one_protected_part_is_enough_to_refuse(tmp_path: Path) -> None:
    other = PartConfig(name="control", dataset="test-market", control=None)
    source = FakeSource({"market": market(), "control": market(seed=4)}, protected=("control",))
    bench = make_bench(tmp_path, source=source, config=make_config(parts=(MARKET, other)))
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    with pytest.raises(ProtectedDataError, match="part 'control'"):
        validation_stage(bench)


def test_a_final_run_may_evaluate_protected_data(tmp_path: Path) -> None:
    config = make_config(selection_version="test")
    bench = make_bench(
        tmp_path,
        kind=FINAL,
        rule=TEST_RULE,
        config=config,
        source=FakeSource(protected=("market",)),
    )
    manifest, _validation, holdout = run_all(bench)
    assert manifest["kind"] == "final"
    (entry,) = read_ledger(bench.ledger, HOLDOUT_RECORD)
    assert entry["kind"] == "final" and holdout[HASH_KEY] == entry[HASH_KEY]
    header, _records = read_log(bench.log_path("market", "random", 0))
    assert header.kind == "final"


def test_a_final_run_refuses_a_provisional_selection_rule(tmp_path: Path) -> None:
    # Until Oriol freezes the limits there can be no final run.
    assert PROVISIONAL_SELECTION.provisional
    with pytest.raises(ProtocolError, match="provisional"):
        make_bench(tmp_path, kind=FINAL)


@pytest.mark.parametrize("commit", [None, "0123abc-dirty"])
def test_a_final_run_refuses_code_that_is_not_committed(tmp_path: Path, commit: str | None) -> None:
    # The result of a final run has to be traceable to its code. Without a
    # commit, or with uncommitted changes, it is not: "0123abc-dirty" names
    # every possible set of changes on top of 0123abc (D-81).
    settings: dict[str, Any] = {
        "rule": TEST_RULE,
        "config": make_config(selection_version="test"),
        "git_commit": commit,
    }
    with pytest.raises(ProtocolError, match="committed code"):
        make_bench(tmp_path, kind=FINAL, **settings)
    make_bench(tmp_path, **settings)  # an exploratory run may: it says so in its headers
    assert not any(tmp_path.iterdir())


def test_same_code_means_the_same_commit_without_uncommitted_changes() -> None:
    assert same_code("abc", "abc") is True
    assert same_code("abc", "def") is False
    assert same_code("abc", None) is False
    # Two sets of uncommitted changes have one name and need not be one code.
    assert same_code("abc-dirty", "abc-dirty") is False
    assert same_code("abc", "abc-dirty") is False
    # A run that recorded no commit (the demo) cannot be compared with anything.
    assert same_code(None, "abc") is None and same_code(None, None) is None


def test_the_rule_of_the_code_must_be_the_rule_the_configuration_names(tmp_path: Path) -> None:
    with pytest.raises(ProtocolError, match="asks for selection rule '2'"):
        make_bench(tmp_path, config=make_config(selection_version="2"))
    with pytest.raises(ProtocolError, match="exploratory"):
        make_bench(tmp_path, kind="pilot")


def test_runs_of_one_kind_cannot_be_frozen_as_the_other(tmp_path: Path) -> None:
    config = make_config(selection_version="test")
    exploratory = make_bench(tmp_path, rule=TEST_RULE, config=config)
    research_stage(exploratory, mock_llm())
    with pytest.raises(FreezeMismatchError, match="kind"):
        freeze_stage(dataclasses.replace(exploratory, kind=FINAL))


# --- no validation or holdout number reaches the research loop ------------------------------


def test_the_research_stage_is_never_handed_a_later_row(tmp_path: Path) -> None:
    source = FakeSource()
    bench = make_bench(tmp_path, source=source)
    research_stage(bench, mock_llm())
    assert {upto for _part, _index, upto in source.loads} == {RESEARCH}
    assert source.load(MARKET, 0, RESEARCH).panel.n_days == SPLITS.research.end
    assert source.load(MARKET, 0, VALIDATION).panel.n_days == SPLITS.validation.end
    assert source.load(MARKET, 0, HOLDOUT).panel.n_days == SPLITS.holdout.end


def test_prompts_and_logs_do_not_depend_on_what_comes_after_research(tmp_path: Path) -> None:
    # Two markets that are identical up to the last research day and unrelated
    # afterwards. If any validation or holdout number could reach a prompt or
    # a log, the two benchmarks would differ somewhere. They must not: every
    # prompt sent and every logged attempt is identical. (Only the dataset's
    # name and hash differ, in the header line.)
    clean = market()
    spoiled = garbage_after(clean, SPLITS.research.end - 1, seed=5)
    assert not np.array_equal(clean.adj_close, spoiled.adj_close)

    def research(directory: Path, panel: Any) -> tuple[list[str], list[Any]]:
        recorder = RecordingLLM(MockLLM(DEMO_FAULTS))
        bench = make_bench(directory, source=FakeSource({"market": panel}))
        research_stage(bench, mock_llm(recorder))
        attempts = [
            without_timing(line)
            for path in logs(bench)
            for line in log_lines(path)
            if line["record"] == "attempt"
        ]
        return recorder.prompts, attempts

    prompts_a, attempts_a = research(tmp_path / "a", clean)
    prompts_b, attempts_b = research(tmp_path / "b", spoiled)
    assert len(prompts_a) > 40 and len(attempts_a) == 6 * 12
    assert prompts_a == prompts_b
    assert attempts_a == attempts_b


def test_the_later_stages_do_not_touch_the_files_of_the_research_loop(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    before = logs(bench)
    freeze_stage(bench)
    validation_stage(bench)
    holdout_stage(bench)
    assert logs(bench) == before
    # And what they wrote is outside every run's directory: the research loop
    # reads its own attempts.jsonl and nothing else.
    written = {path.name for path in bench.directory.iterdir() if path.is_file()}
    assert written == {FREEZE_FILE, VALIDATION_FILE, HOLDOUT_FILE, "holdout_ledger.jsonl"}
    for path in before:
        assert [item.name for item in path.parent.iterdir()] == ["attempts.jsonl"]


def test_no_validation_or_holdout_number_is_in_any_log_or_prompt(tmp_path: Path) -> None:
    # A full mock run, then every number the later stages computed from later
    # prices is searched for, digit by digit, in everything the research loop
    # wrote and in every prompt it sent.
    #
    # Exposure and turnover are left out of the search: they describe the
    # positions, not the prices, and take the same value in any period for
    # many strategies (a fully invested one has an exposure of 0.999... on
    # research too). A match there would be a coincidence, and the test that
    # replaces all later prices with garbage covers them anyway.
    recorder = RecordingLLM(MockLLM(DEMO_FAULTS))
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm(recorder))
    freeze_stage(bench)
    validation = validation_stage(bench)
    holdout = holdout_stage(bench)

    later: set[str] = set()
    later_keys = (VALIDATION, HOLDOUT, "holdout_returns")

    def collect(value: Any, later_period: bool) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in ("exposure", "turnover"):
                    collect(item, later_period or key in later_keys)
        elif isinstance(value, list):
            for item in value:
                collect(item, later_period)
        elif isinstance(value, float) and later_period and value != 0.0:
            later.add(repr(value))

    collect(validation, False)
    collect(holdout, False)
    assert len(later) > 500  # the search is not empty
    written = b"".join(logs(bench).values()).decode("utf-8") + "\n".join(recorder.prompts)
    assert [number for number in later if number in written] == []
    # The search can find something: a research number is in the logs.
    research_number = validation["parts"]["market"]["seeds"][0]["systems"]["random"]["candidates"][
        0
    ]["research"]["metrics"]["cagr"]
    assert repr(research_number) in written


# --- the cost levels ------------------------------------------------------------


def test_the_sensitivity_costs_are_total_costs_in_basis_points(tmp_path: Path) -> None:
    config = make_config(commission_bps=1.0, slippage_bps=4.0, sensitivity_bps=(2.5,))
    bench = make_bench(tmp_path, config=config)
    assert bench.costs == CostModel(commission_bps=1.0, slippage_bps=4.0)
    _manifest, _validation, holdout = run_all(bench)
    assert holdout["cost_bps"] == "5"
    entry = holdout["parts"]["market"]["seeds"][0]["baselines"]["momentum_12_1"]
    assert set(entry["metrics"]) == {"5", "2.5"}
    assert json.dumps(holdout)  # the whole result is plain JSON
