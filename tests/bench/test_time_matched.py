"""The time-matched random search, through the four stages of the protocol.

Where a long run is cut is tested on hand-written runs in test_timematch.py.
Here the question is whether the protocol uses that cut correctly: the long
run is made, frozen, cut at the right time, selected from by the same rule,
and evaluated on the holdout once, with a line in the ledger.

The clock is the fake clock of the other protocol tests (it moves a quarter of
a second every time it is read), so running times, and with them the cuts, are
the same every time the tests run.
"""

import dataclasses
import json
import statistics
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.log import AttemptRecord, read_log, without_timing
from phantom_alpha.agents.mock_llm import DEMO_FAULTS, MockLLM
from phantom_alpha.bench.config import (
    SYSTEM_RANDOM_LONG,
    BenchmarkConfig,
    ControlAnalysis,
    PartConfig,
    config_from_json,
    load_benchmark_config,
)
from phantom_alpha.bench.datasets import HOLDOUT, VALIDATION
from phantom_alpha.bench.evaluate import PeriodEvaluator
from phantom_alpha.bench.ledger import read_ledger
from phantom_alpha.bench.protocol import (
    Benchmark,
    StageOrderError,
    expected_runs,
    freeze_stage,
    holdout_stage,
    research_stage,
    validation_stage,
)
from phantom_alpha.bench.selection import PeriodScore, select, shortlist
from phantom_alpha.data.config import ConfigError
from phantom_alpha.data.panel import truncate
from phantom_alpha.data.splits import make_splits_from_lengths
from phantom_alpha.engine.scoring import Score
from tests.bench.helpers import LENGTHS, MARKET, make_bench, make_config, market, mock_llm

SPLITS = make_splits_from_lengths(LENGTHS.total_days, LENGTHS)
LONG = 40  # the budget of the long run in these tests; the common budget is 12


def timed_bench(directory: Path, attempts: int = LONG, **changes: Any) -> Benchmark:
    return make_bench(directory, config=make_config(time_matched_attempts=attempts, **changes))


def run_all(bench: Benchmark) -> tuple[dict[str, Any], dict[str, Any]]:
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    return validation_stage(bench), holdout_stage(bench)


def log_of(bench: Benchmark, system: str, seed: int) -> list[AttemptRecord]:
    return read_log(bench.log_path("market", system, seed))[1]


def score_of(stored: dict[str, Any]) -> PeriodScore:
    """A stored period result as the object the selection rule takes."""
    metrics = {
        name: float("nan") if value is None else value for name, value in stored["metrics"].items()
    }
    return PeriodScore(Score(**metrics), tuple(stored["ineligible"]))


# --- the configuration -------------------------------------------------------------------

GOOD = """
name = "pilot"
systems = ["random", "llm"]
seeds = [0, 1]
n_attempts = 20
selection_version = "1"
llm = "mock"

[costs]
commission_bps = 0.0
slippage_bps = 5.0
sensitivity_bps = [0.0]

[[parts]]
name = "market"
dataset = "demo"

[[parts]]
name = "control"
control = "configs/control_demo.toml"
"""
TIME_MATCHED = "\n[time_matched]\nattempts = 500\n"
ANALYSIS = """
[control_analysis]
part = "control"
true_sharpe_paths = 20
true_sharpe_first_seed = 880001
reference_realisations = 30
reference_first_seed = 890001
"""


def load(tmp_path: Path, text: str) -> BenchmarkConfig:
    path = tmp_path / "bench.toml"
    path.write_text(text, encoding="utf-8")
    return load_benchmark_config(path)


def test_a_configuration_without_the_two_tables_is_what_it_always_was(tmp_path: Path) -> None:
    config = load(tmp_path, GOOD)
    assert config.time_matched_attempts is None and config.control_analysis is None
    assert config.run_systems == ("random", "llm")
    # Neither key appears in the hashed form, so the hash of every earlier
    # configuration is unchanged.
    assert "time_matched_attempts" not in config.to_json()
    assert "control_analysis" not in config.to_json()


def test_the_time_matched_table_adds_a_long_run_with_its_own_budget(tmp_path: Path) -> None:
    config = load(tmp_path, GOOD + TIME_MATCHED)
    assert config.time_matched_attempts == 500
    assert config.run_systems == ("random", "llm", SYSTEM_RANDOM_LONG)
    assert config.budget("random") == 20 and config.budget("llm") == 20
    assert config.budget(SYSTEM_RANDOM_LONG) == 500
    assert config.to_json()["time_matched_attempts"] == 500


def test_the_budget_of_the_long_run_is_part_of_the_hash(tmp_path: Path) -> None:
    hashes = {
        load(tmp_path, GOOD).sha256(),
        load(tmp_path, GOOD + TIME_MATCHED).sha256(),
        load(tmp_path, GOOD + TIME_MATCHED.replace("500", "501")).sha256(),
    }
    assert len(hashes) == 3


def test_a_long_run_needs_something_to_be_matched_to(tmp_path: Path) -> None:
    only_random = GOOD.replace('systems = ["random", "llm"]', 'systems = ["random"]')
    with pytest.raises(ConfigError, match="needs an LLM system"):
        load(tmp_path, only_random + TIME_MATCHED)
    with pytest.raises(ConfigError, match="no time-matched"):
        load(tmp_path, GOOD).budget(SYSTEM_RANDOM_LONG)


@pytest.mark.parametrize("attempts", ["19", "500001", "0", "-5"])
def test_the_long_budget_is_at_least_the_common_one_and_bounded(
    tmp_path: Path, attempts: str
) -> None:
    with pytest.raises(ConfigError, match="time_matched attempts"):
        load(tmp_path, GOOD + TIME_MATCHED.replace("500", attempts))


@pytest.mark.parametrize(
    "table",
    [
        "\n[time_matched]\nattempts = 500\nseconds = 3\n",
        "\n[time_matched]\n",
        "\n[time_matched]\nattempts = 2.5\n",
    ],
)
def test_a_malformed_time_matched_table_is_refused(tmp_path: Path, table: str) -> None:
    with pytest.raises(ConfigError):
        load(tmp_path, GOOD + table)


def test_the_control_analysis_table_is_read_and_hashed(tmp_path: Path) -> None:
    config = load(tmp_path, GOOD + ANALYSIS)
    assert config.control_analysis == ControlAnalysis("control", 20, 880001, 30, 890001)
    assert list(config.control_analysis.true_sharpe_seeds()) == list(range(880001, 880021))
    assert list(config.control_analysis.reference_seeds()) == list(range(890001, 890031))
    assert config.to_json()["control_analysis"]["reference_first_seed"] == 890001
    # Every number of the table is frozen with the configuration.
    changed = [
        ANALYSIS.replace("= 20", "= 21"),
        ANALYSIS.replace("880001", "880002"),
        ANALYSIS.replace("= 30", "= 31"),
        ANALYSIS.replace("890001", "890002"),
    ]
    hashes = {load(tmp_path, GOOD + table).sha256() for table in [ANALYSIS, *changed]}
    assert len(hashes) == 5


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('part = "control"', 'part = "market"', "control parts"),  # not a control part
        ('part = "control"', 'part = "nowhere"', "control parts"),
        ("true_sharpe_paths = 20", "true_sharpe_paths = 0", "counts"),
        ("reference_realisations = 30", "reference_realisations = 10001", "counts"),
        ("880001", "-1", "negative"),
        ("890001", "880010", "overlap"),  # reference seeds inside the true-Sharpe seeds
        ("reference_first_seed = 890001", "", "missing"),
        ('part = "control"', 'part = "control"\nextra = 1', "unknown keys"),
    ],
)
def test_a_wrong_control_analysis_table_is_refused(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    assert old in ANALYSIS
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, GOOD + ANALYSIS.replace(old, new))


def test_the_control_analysis_must_name_a_part_of_this_benchmark() -> None:
    with pytest.raises(ConfigError, match="control parts"):
        make_config(control_analysis=ControlAnalysis("control", 5, 100, 5, 200))
    two = (MARKET, PartConfig("control", None, "some/control.toml"))
    make_config(parts=two, control_analysis=ControlAnalysis("control", 5, 100, 5, 200))


def test_a_stored_configuration_is_read_back_as_it_was(tmp_path: Path) -> None:
    # The report rebuilds the configuration from the freeze manifest.
    for text in (GOOD, GOOD + TIME_MATCHED, GOOD + ANALYSIS, GOOD + TIME_MATCHED + ANALYSIS):
        config = load(tmp_path, text)
        stored = json.loads(json.dumps(config.to_json()))  # as it comes back from a file
        assert config_from_json(stored) == config
        assert config_from_json(stored).sha256() == config.sha256()


def test_what_is_not_a_stored_configuration_is_refused() -> None:
    for wrong in ({}, {"name": "x"}, {"name": "x", "systems": 3}):
        with pytest.raises(ConfigError):
            config_from_json(wrong)


# --- research and freeze -----------------------------------------------------------------


def test_every_seed_gets_a_long_random_run_with_the_long_budget(tmp_path: Path) -> None:
    bench = timed_bench(tmp_path)
    research_stage(bench, mock_llm())
    keys = expected_runs(bench.config)
    # 2 seeds x (3 systems + the long run).
    assert [key.system for key in keys[:4]] == ["random", "llm", "llm_reflect", "random_long"]
    assert len(keys) == 8
    for seed in (0, 1):
        header, records = read_log(bench.log_path("market", SYSTEM_RANDOM_LONG, seed))
        assert header.system == SYSTEM_RANDOM_LONG and header.n_attempts == LONG
        assert len(records) == LONG
        assert len(log_of(bench, "random", seed)) == 12  # the common budget is untouched


def test_the_long_run_begins_with_the_attempts_of_the_short_run(tmp_path: Path) -> None:
    # Same seed, same sampler, same data: the first 12 attempts of the long
    # run are the 12 attempts of random search with the common budget, with
    # the same results. Only the clock readings differ.
    bench = timed_bench(tmp_path)
    research_stage(bench, mock_llm())
    for seed in (0, 1):
        short = [without_timing(record.to_json()) for record in log_of(bench, "random", seed)]
        long = [
            without_timing(record.to_json()) for record in log_of(bench, SYSTEM_RANDOM_LONG, seed)
        ]
        assert long[:12] == short
        assert long[12:] and long != short


def test_the_freeze_waits_for_the_long_runs_and_records_them(tmp_path: Path) -> None:
    bench = timed_bench(tmp_path)
    # The same benchmark without the long run completes every other run ...
    research_stage(dataclasses.replace(bench, config=make_config()), mock_llm())
    # ... and that is not enough for the benchmark that asks for one.
    with pytest.raises(StageOrderError, match="research is not complete"):
        freeze_stage(bench)
    research_stage(bench, mock_llm())
    manifest = freeze_stage(bench)
    long = [run for run in manifest["runs"] if run["system"] == SYSTEM_RANDOM_LONG]
    assert [run["seed"] for run in long] == [0, 1]
    assert all(len(run["candidates"]) == LONG for run in long)
    assert manifest["config"]["time_matched_attempts"] == LONG


def test_a_long_run_with_another_budget_is_not_this_benchmarks_run(tmp_path: Path) -> None:
    bench = timed_bench(tmp_path)
    research_stage(bench, mock_llm())
    # The budget is fixed in the header of each log (D-46): asking for a longer
    # long run afterwards is refused, not quietly continued.
    from phantom_alpha.agents.log import LogMismatchError

    with pytest.raises(LogMismatchError):
        research_stage(timed_bench(tmp_path, attempts=LONG + 10), mock_llm())


class GrowingClock:
    """A clock whose every reading takes 0.3% longer than the one before.

    Runs that are made later therefore take longer, so the runs of the seeds
    of one system have different running times, which the fake clock of the
    other tests (a fixed step) never gives. The growth is by a factor, not by
    a fixed amount: with evenly spaced running times the median would equal
    the mean, and the test below has to tell the two apart.
    """

    def __init__(self) -> None:
        self.now = 0.0
        self.step = 0.25

    def seconds(self) -> float:
        self.step *= 1.003
        self.now += self.step
        return self.now

    def utc_now(self) -> str:
        self.seconds()
        return "2026-01-01T00:00:00.000+00:00"


class SlowLLM:
    """The mock model behind a wait: every call reads the clock `reads` more times.

    With it an agent's attempt takes longer than an attempt of random search,
    as with a real model, so the cut of the long run lies beyond the common budget.
    """

    def __init__(self, clock: Any, reads: int) -> None:
        self._client = MockLLM(DEMO_FAULTS)
        self._clock = clock
        self._reads = reads

    def chat(self, messages: Any, **options: Any) -> Any:
        for _ in range(self._reads):
            self._clock.seconds()
        return self._client.chat(messages, **options)

    def settings(self) -> dict[str, object]:
        return self._client.settings()

    def prompt_limit(self, max_tokens: int) -> int:
        return self._client.prompt_limit(max_tokens)


# --- validation: the cut and the selection -----------------------------------------------


def test_the_limit_is_the_median_over_the_seeds_not_the_mean_and_not_the_slowest(
    tmp_path: Path,
) -> None:
    # Three seeds whose runs take different times. (Added after a planted bug:
    # with the fixed-step clock every seed's run takes equally long, and a
    # limit taken from the slowest run could not be told from the median.)
    config = make_config(seeds=(0, 1, 2), time_matched_attempts=LONG)
    bench = make_bench(tmp_path, config=config, clock=GrowingClock())
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation = validation_stage(bench)
    for system in ("llm", "llm_reflect"):
        times = [log_of(bench, system, seed)[-1].timing.elapsed_s for seed in (0, 1, 2)]
        assert len(set(times)) == 3  # the premise: three different running times
        middle = sorted(times)[1]
        assert middle != max(times) and middle != pytest.approx(sum(times) / 3)
        for entry in validation["parts"]["market"]["seeds"]:
            assert entry["time_matched"][system]["limit_s"] == middle


def test_a_cut_beyond_the_common_budget_is_evaluated_from_the_long_run(tmp_path: Path) -> None:
    # With a slow model the agents take several times as long as random
    # search, so the cut keeps more attempts than the common budget of 12 and
    # can select one of the later ones. That attempt exists only in the long
    # run. (Added after a planted bug: evaluating a cut's selection from the
    # SHORT run gave the same numbers as long as the selected attempt was
    # among the first 12, which the two runs share.)
    bench = timed_bench(tmp_path)
    research_stage(bench, mock_llm(SlowLLM(bench.clock, reads=12)))
    freeze_stage(bench)
    validation, holdout = validation_stage(bench), holdout_stage(bench)
    evaluator = PeriodEvaluator(market(), SPLITS.holdout, bench.costs, bench.rule.eligibility)
    beyond = 0
    for index, seed in enumerate((0, 1)):
        long = log_of(bench, SYSTEM_RANDOM_LONG, seed)
        for system, cut in validation["parts"]["market"]["seeds"][index]["time_matched"].items():
            assert cut["attempts"] > 12, (
                "the slow model did not move the cut past the common budget"
            )
            selected = cut["selected"]
            if selected is None or selected <= 12:
                continue
            beyond += 1
            stored = holdout["parts"]["market"]["seeds"][index]["time_matched"][system]
            record = long[selected - 1]
            assert record.canonical is not None
            assert stored["canonical_hash"] == record.canonical_hash
            expected = evaluator.strategy(record.canonical)
            assert stored["holdout_returns"] == expected.returns.tolist()
    assert beyond > 0, (
        "no cut selected an attempt beyond the common budget: the test checks nothing"
    )


def test_each_llm_system_gives_one_cut_at_the_median_of_its_running_times(
    tmp_path: Path,
) -> None:
    bench = timed_bench(tmp_path)
    validation, _holdout = run_all(bench)
    for system in ("llm", "llm_reflect"):
        # The limit, worked out here from the logs: the running time of each
        # seed's run of this system is the elapsed_s of its last attempt.
        times = [log_of(bench, system, seed)[-1].timing.elapsed_s for seed in (0, 1)]
        limit = statistics.median(times)
        for index, seed in enumerate((0, 1)):
            cut = validation["parts"]["market"]["seeds"][index]["time_matched"][system]
            long = log_of(bench, SYSTEM_RANDOM_LONG, seed)
            in_time = [record for record in long if record.timing.elapsed_s <= limit]
            assert cut["limit_s"] == limit
            assert cut["attempts"] == len(in_time)
            assert cut["exhausted"] == (len(in_time) == LONG)
            # The rule is applied to the attempts that were finished in time.
            assert cut["shortlist"] == shortlist(in_time, 5)
            assert all(attempt <= cut["attempts"] for attempt in cut["shortlist"])
    assert set(validation["parts"]["market"]["seeds"][0]["time_matched"]) == {"llm", "llm_reflect"}


def test_the_cuts_are_real_cuts_in_these_tests(tmp_path: Path) -> None:
    # Guards the tests above against passing trivially: at least one cut keeps
    # some attempts and drops others, and the two systems are cut differently
    # or at least not before the common budget.
    validation, _holdout = run_all(timed_bench(tmp_path))
    cuts = [
        entry["time_matched"][system]
        for entry in validation["parts"]["market"]["seeds"]
        for system in ("llm", "llm_reflect")
    ]
    assert any(0 < cut["attempts"] < LONG for cut in cuts)
    assert all(cut["shortlist"] for cut in cuts)


def test_a_cut_selects_by_the_same_rule_from_its_own_shortlist(tmp_path: Path) -> None:
    validation, _holdout = run_all(timed_bench(tmp_path))
    for entry in validation["parts"]["market"]["seeds"]:
        for cut in entry["time_matched"].values():
            # Only the shortlisted strategies were scored on validation.
            assert [item["attempt"] for item in cut["candidates"]] == cut["shortlist"]
            results = {item["attempt"]: score_of(item["validation"]) for item in cut["candidates"]}
            assert cut["selected"] == select(cut["shortlist"], results)


def test_the_validation_numbers_of_a_cut_are_those_of_an_independent_evaluation(
    tmp_path: Path,
) -> None:
    bench = timed_bench(tmp_path)
    validation, _holdout = run_all(bench)
    rows = SPLITS.validation
    evaluator = PeriodEvaluator(
        truncate(market(), rows.end), rows, bench.costs, bench.rule.eligibility
    )
    entry = validation["parts"]["market"]["seeds"][1]
    long = log_of(bench, SYSTEM_RANDOM_LONG, 1)
    for cut in entry["time_matched"].values():
        for item in cut["candidates"]:
            canonical = long[item["attempt"] - 1].canonical
            assert canonical is not None
            expected = evaluator.strategy(canonical).period
            assert item["validation"]["metrics"]["sharpe"] == pytest.approx(
                expected.score.sharpe, nan_ok=True
            )
            assert item["validation"]["eligible"] == expected.eligible


def test_a_long_run_no_longer_than_the_short_one_selects_what_the_short_one_selected(
    tmp_path: Path,
) -> None:
    # With a long budget equal to the common one, the long run IS the short
    # run (same seed). The agents take at least as long as random search, so
    # the whole run fits into the limit: the budget is exhausted, and the cut
    # selects exactly what random search selected.
    validation, holdout = run_all(timed_bench(tmp_path, attempts=12))
    for index in (0, 1):
        entry = validation["parts"]["market"]["seeds"][index]
        for system, cut in entry["time_matched"].items():
            assert cut["attempts"] == 12 and cut["exhausted"]
            assert cut["shortlist"] == entry["systems"]["random"]["shortlist"]
            assert cut["selected"] == entry["systems"]["random"]["selected"]
            stored = holdout["parts"]["market"]["seeds"][index]
            assert (
                stored["time_matched"][system]["metrics"] == stored["systems"]["random"]["metrics"]
            )
            assert stored["time_matched"][system]["exhausted"] is True


def test_without_a_long_run_the_results_have_no_time_matched_entry(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation, holdout = validation_stage(bench), holdout_stage(bench)
    for content in (validation, holdout):
        assert all("time_matched" not in entry for entry in content["parts"]["market"]["seeds"])


# --- holdout -----------------------------------------------------------------------------


def test_what_a_cut_selected_is_evaluated_on_the_holdout_like_any_selection(
    tmp_path: Path,
) -> None:
    bench = timed_bench(tmp_path)
    validation, holdout = run_all(bench)
    rows = SPLITS.holdout
    evaluator = PeriodEvaluator(market(), rows, bench.costs, bench.rule.eligibility)
    checked = 0
    for index, seed in enumerate((0, 1)):
        long = log_of(bench, SYSTEM_RANDOM_LONG, seed)
        for system, cut in validation["parts"]["market"]["seeds"][index]["time_matched"].items():
            stored = holdout["parts"]["market"]["seeds"][index]["time_matched"][system]
            assert stored["selected"] == cut["selected"]
            assert (stored["attempts"], stored["limit_s"]) == (cut["attempts"], cut["limit_s"])
            expected = (
                evaluator.cash()
                if cut["selected"] is None
                else evaluator.strategy(long[cut["selected"] - 1].canonical)  # type: ignore[arg-type]
            )
            assert stored["holdout_returns"] == pytest.approx(expected.returns.tolist(), abs=0)
            assert stored["metrics"]["5"][HOLDOUT]["metrics"]["sharpe"] == pytest.approx(
                expected.period.score.sharpe, nan_ok=True
            )
            # All three periods, at the benchmark's cost and at the other levels.
            assert set(stored["metrics"]) == {"5", "0", "10"}
            assert VALIDATION in stored["metrics"]["0"]
            if cut["selected"] is not None:
                assert stored["canonical_hash"] == long[cut["selected"] - 1].canonical_hash
                checked += 1
    assert checked > 0  # at least one cut selected a strategy


def test_the_ledger_names_what_the_cuts_selected(tmp_path: Path) -> None:
    bench = timed_bench(tmp_path)
    _validation, holdout = run_all(bench)
    (line,) = read_ledger(bench.ledger, "holdout")  # the other line is the validation's (D-82)
    evaluated = line["evaluated"]
    matched = [item for item in evaluated if item.get("system") == SYSTEM_RANDOM_LONG]
    # 2 seeds x 2 LLM systems.
    assert sorted((item["seed"], item["matched_to"]) for item in matched) == [
        (0, "llm"),
        (0, "llm_reflect"),
        (1, "llm"),
        (1, "llm_reflect"),
    ]
    for item in matched:
        index = (0, 1).index(item["seed"])
        stored = holdout["parts"]["market"]["seeds"][index]["time_matched"][item["matched_to"]]
        assert item["canonical_hash"] == stored["canonical_hash"]
    # The systems with the common budget are listed as before, without that key.
    assert sum(1 for item in evaluated if "matched_to" not in item) == 2 * (2 + 3)


def test_the_stages_can_be_repeated_with_a_long_run(tmp_path: Path) -> None:
    bench = timed_bench(tmp_path)
    first = run_all(bench)
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert (validation_stage(bench), holdout_stage(bench)) == first
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == files
