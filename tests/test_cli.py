"""Tests for the command-line entry point."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy
import pytest

from phantom_alpha import __version__
from phantom_alpha.cli import CODE_PATHS, code_commit, main


def test_version_flag_prints_version_and_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    # argparse's "version" action exits the process, which Python signals by
    # raising SystemExit. `pytest.raises` asserts that the exception happens.
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    # capsys is a pytest fixture that captures what was printed.
    assert capsys.readouterr().out.strip() == f"phantom-alpha {__version__}"


def test_no_arguments_prints_help_and_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: phantom-alpha" in capsys.readouterr().out


def test_unknown_argument_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--no-such-flag"])

    assert exit_info.value.code == 2  # argparse's status for a usage error
    assert "unrecognized arguments" in capsys.readouterr().err


def test_module_runs_as_a_real_process() -> None:
    # The tests above call main() inside the test process. This one starts a
    # separate Python process, the way a user's shell would.
    completed = subprocess.run(
        [sys.executable, "-m", "phantom_alpha.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert completed.stdout.strip() == f"phantom-alpha {__version__}"


# --- data commands ---------------------------------------------------------------


def test_data_verify_demo_checks_the_bundled_dataset(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data", "verify", "demo"]) == 0
    output = capsys.readouterr().out
    assert "demo-g1s20261111-8d3a40ef" in output
    assert "OK: file hash, content hash and version name all match" in output


def test_data_list_on_an_empty_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["data", "list", "--root", str(tmp_path)]) == 0
    assert "no snapshots" in capsys.readouterr().out


def test_an_unknown_dataset_is_an_error_with_one_clear_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["data", "verify", "etf10-00000000-deadbeef", "--root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ")
    assert "Traceback" not in captured.err


def test_a_missing_config_file_is_an_error_with_one_clear_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main(["data", "make-control", "--config", str(tmp_path / "none.toml")])
    assert status == 1
    assert "config file not found" in capsys.readouterr().err


def test_data_without_an_action_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["data"])
    assert exit_info.value.code == 2
    assert "required" in capsys.readouterr().err


def test_demo_dataset_compared_with_itself_shows_no_difference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["data", "diff", "demo", "demo"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 + 8  # two header lines, one line per asset, no mismatch lines
    assert all(line.split()[-1] == "0" for line in lines[2:])


# --- baseline command ----------------------------------------------------------------


def test_baseline_on_the_demo_dataset_prints_both_baselines_for_all_three_periods(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["baseline", "--dataset", "demo"]) == 0
    output = capsys.readouterr().out
    for expected in ("research: 627 days", "validation: 300 days", "holdout: 300 days"):
        assert expected in output
    assert output.count("buy and hold") == 3
    assert output.count("momentum 12-1, top 3") == 3


def test_baseline_output_is_the_same_on_every_run(capsys: pytest.CaptureFixture[str]) -> None:
    main(["baseline", "--dataset", "demo"])
    first = capsys.readouterr().out
    main(["baseline", "--dataset", "demo"])
    assert capsys.readouterr().out == first


def standin_dataset(tmp_path: Path) -> tuple[str, Path]:
    """A stand-in for a real dataset: a synthetic market stored under tmp_path,
    with a universe config that splits it by dates (research ends at row 500).

    Returns the dataset version and the path of the config.
    """
    from phantom_alpha.data.snapshot import SnapshotMeta, panel_to_table, write_snapshot
    from phantom_alpha.data.synthetic import generate_panel, no_alpha_params

    panel = generate_panel(no_alpha_params(4, 700), seed=11)
    meta = SnapshotMeta(
        dataset_id="standin",
        label="t1",
        kind="synthetic",
        source="test",
        assets=panel.assets,
        parameters={},
        created_utc="2026-01-01T00:00:00+00:00",
        library_versions={},
    )
    manifest = write_snapshot(panel_to_table(panel), meta, tmp_path)
    config = tmp_path / "universe.toml"
    assets = "".join(f'[[assets]]\nticker = "{name}"\nasset_class = "x"\n' for name in panel.assets)
    config.write_text(
        'dataset_id = "standin"\nsource = "test"\n'
        f"start = {panel.dates[0]}\nend = {panel.dates[-1]}\n"
        f"[splits]\nresearch_end = {panel.dates[499]}\nvalidation_end = {panel.dates[599]}\n"
        f"holdout_end = {panel.dates[699]}\nwarmup_days = 273\n" + assets
    )
    return manifest.dataset_version, config


def test_baseline_on_any_other_dataset_shows_the_research_period_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    version, config = standin_dataset(tmp_path)

    arguments = ["baseline", "--dataset", version, "--root", str(tmp_path)]
    assert main([*arguments, "--universe-config", str(config)]) == 0
    output = capsys.readouterr().out
    assert "research: 227 days, rows 273..499" in output
    assert "validation:" not in output and "holdout:" not in output
    assert "validation and holdout are not shown" in output


def test_baseline_rejects_negative_costs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["baseline", "--dataset", "demo", "--slippage-bps", "-1"]) == 1
    assert "costs must not be negative" in capsys.readouterr().err


# --- dsl commands ----------------------------------------------------------------------

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_dsl_check_accepts_the_momentum_example(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dsl", "check", str(EXAMPLES / "momentum.json")]) == 0
    output = capsys.readouterr().out
    assert "VALID strategy" in output
    assert "1 node(s), 1 level(s) deep" in output
    assert "6337ae17677f17261b956a0753d99a0564f87f5ed4fb7d0cf151eaa4ac9b64d7" in output


def test_dsl_check_lists_every_problem_of_an_invalid_strategy(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["dsl", "check", str(EXAMPLES / "invalid.json")]) == 1
    output = capsys.readouterr().out
    assert "INVALID: 4 problem(s)" in output
    assert "signal: unknown key 'asset'" in output
    assert "portfolio.k: must be a whole number from 1 to 5" in output


def test_every_other_example_file_is_a_valid_strategy(capsys: pytest.CaptureFixture[str]) -> None:
    files = sorted(path for path in EXAMPLES.glob("*.json") if path.name != "invalid.json")
    assert len(files) >= 2
    for path in files:
        assert main(["dsl", "check", str(path)]) == 0, path
    capsys.readouterr()


def test_dsl_check_with_a_dataset_backtests_the_strategy(
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = str(EXAMPLES / "risk_adjusted_trend.json")
    assert main(["dsl", "check", file, "--dataset", "demo"]) == 0
    output = capsys.readouterr().out
    assert "behaviour hash" in output
    for period in ("research: 627 days", "validation: 300 days", "holdout: 300 days"):
        assert period in output
    assert output.count("this strategy") == 3


def test_dsl_check_reports_unreadable_and_malformed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["dsl", "check", str(tmp_path / "missing.json")]) == 1
    assert "cannot read" in capsys.readouterr().err
    broken = tmp_path / "broken.json"
    broken.write_text('{"signal": ')
    assert main(["dsl", "check", str(broken)]) == 1
    assert "is not valid JSON" in capsys.readouterr().err


def test_dsl_check_treats_a_file_that_is_not_a_strategy_as_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for text in ("[1, 2, 3]", '"import os"', "null", "{}"):
        file = tmp_path / "other.json"
        file.write_text(text)
        assert main(["dsl", "check", str(file)]) == 1
        assert "INVALID" in capsys.readouterr().out


def test_dsl_reference_and_spec_print_the_generated_texts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from phantom_alpha.dsl.reference import reference_markdown
    from phantom_alpha.dsl.spec import spec_text

    assert main(["dsl", "reference"]) == 0
    assert capsys.readouterr().out == reference_markdown()
    assert main(["dsl", "spec"]) == 0
    assert capsys.readouterr().out == spec_text()


# --- search command --------------------------------------------------------------------


def search(out: Path, attempts: int = 12, seed: int = 0, *more: str) -> int:
    arguments = ["search", "random", "--dataset", "demo", "--out", str(out)]
    return main([*arguments, "--attempts", str(attempts), "--seed", str(seed), *more])


def parsed(log: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def attempts_without_clock(log: Path) -> list[object]:
    from phantom_alpha.agents.log import without_timing

    return [without_timing(line) for line in parsed(log) if line["record"] == "attempt"]


def test_search_random_writes_the_attempt_log_and_prints_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.dsl.helpers import sampled_strategies

    out = tmp_path / "demo-run"
    assert search(out, attempts=12, seed=0) == 0
    output = capsys.readouterr().out

    lines = parsed(out / "attempts.jsonl")
    header, attempts = lines[0], lines[1:]
    assert header["record"] == "run"
    assert header["run_id"] == "demo-run"
    assert (header["kind"], header["system"], header["seed"]) == ("exploratory", "random", 0)
    assert header["n_attempts"] == 12
    assert header["dataset_version"] == "demo-g1s20261111-8d3a40ef"
    assert header["proposer"] == {"sampler_version": 1}
    assert header["code_version"] == __version__
    # What the code ran on: the versions that are really installed here.
    assert set(header["environment"]) == {"python", "numpy", "platform"}
    assert header["environment"]["python"] == sys.version.split()[0]
    assert header["environment"]["numpy"] == numpy.__version__
    assert [line["attempt"] for line in attempts] == list(range(1, 13))
    assert [line["proposed"] for line in attempts] == sampled_strategies(12, seed=0)

    assert "attempts  12 of 12" in output
    assert "research period only" in output
    assert "demo-g1s20261111-8d3a40ef" in output
    assert str(out / "attempts.jsonl") in output


def test_search_holds_the_research_rows_only_even_on_the_demo_dataset(tmp_path: Path) -> None:
    # The demo dataset has 1,500 days and its research period ends at row 900.
    # `baseline` may show all three periods of the demo; a search never holds
    # more than the research rows, on any dataset.
    assert search(tmp_path / "run", attempts=1) == 0
    header = parsed(tmp_path / "run" / "attempts.jsonl")[0]
    assert header["panel_days"] == 900
    assert (header["research_start"], header["research_end"]) == (273, 900)


def test_search_on_another_dataset_is_cut_at_the_end_of_its_research_period(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    version, config = standin_dataset(tmp_path)
    out = tmp_path / "run"
    arguments = ["search", "random", "--dataset", version, "--root", str(tmp_path)]
    arguments += ["--universe-config", str(config), "--attempts", "3", "--out", str(out)]
    assert main(arguments) == 0
    capsys.readouterr()
    header = parsed(out / "attempts.jsonl")[0]
    assert header["dataset_version"] == version
    assert header["panel_days"] == 500  # of 700
    assert (header["research_start"], header["research_end"]) == (273, 500)


def test_search_gives_the_same_attempts_on_every_run(tmp_path: Path) -> None:
    # Two processes' worth of the same command, with the real clock: everything
    # except the clock readings must agree.
    assert search(tmp_path / "a" / "run", attempts=15, seed=4) == 0
    assert search(tmp_path / "b" / "run", attempts=15, seed=4) == 0
    first = attempts_without_clock(tmp_path / "a" / "run" / "attempts.jsonl")
    assert first == attempts_without_clock(tmp_path / "b" / "run" / "attempts.jsonl")
    assert search(tmp_path / "c" / "run", attempts=15, seed=5) == 0
    assert first != attempts_without_clock(tmp_path / "c" / "run" / "attempts.jsonl")


def test_running_a_complete_search_again_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert search(out) == 0
    before = (out / "attempts.jsonl").read_bytes()
    capsys.readouterr()

    assert search(out) == 0
    assert (out / "attempts.jsonl").read_bytes() == before
    output = capsys.readouterr().out
    assert "already complete" in output
    assert "attempts  12 of 12" in output


def test_an_interrupted_search_is_continued_by_the_same_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = tmp_path / "reference" / "run"
    assert search(reference, attempts=10, seed=2) == 0

    # The same run, cut down to its header and first four attempts, with the
    # fifth line torn: what a killed process leaves behind.
    out = tmp_path / "interrupted" / "run"
    assert search(out, attempts=10, seed=2) == 0
    log = out / "attempts.jsonl"
    kept = log.read_text(encoding="utf-8").splitlines(keepends=True)[:6]
    log.write_text("".join(kept)[:-25], encoding="utf-8")
    capsys.readouterr()

    assert search(out, attempts=10, seed=2) == 0
    assert "continuing an interrupted run after attempt 4" in capsys.readouterr().out
    assert attempts_without_clock(log) == attempts_without_clock(reference / "attempts.jsonl")
    assert [line["record"] for line in parsed(log)].count("resume") == 1


def test_a_directory_that_holds_another_run_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert search(out, attempts=5, seed=0) == 0
    before = (out / "attempts.jsonl").read_bytes()
    capsys.readouterr()

    # More attempts for a run that has been looked at: not the same run.
    assert search(out, attempts=8, seed=0) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "different run" in error and "n_attempts" in error
    assert search(out, attempts=5, seed=1) == 1
    assert "seed" in capsys.readouterr().err
    assert search(out, 5, 0, "--slippage-bps", "0") == 1
    assert "slippage_bps" in capsys.readouterr().err
    assert (out / "attempts.jsonl").read_bytes() == before


def test_search_stores_its_run_under_runs_exploratory_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # the default location is relative to the working directory
    assert main(["search", "random", "--dataset", "demo", "--attempts", "4", "--seed", "3"]) == 0
    capsys.readouterr()
    log = tmp_path / "runs" / "exploratory" / "random-demo-s3-n4" / "attempts.jsonl"
    assert parsed(log)[0]["run_id"] == "random-demo-s3-n4"


@pytest.mark.parametrize(
    "option", [("--attempts", "0"), ("--seed", "-1"), ("--slippage-bps", "-5")]
)
def test_search_rejects_senseless_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], option: tuple[str, str]
) -> None:
    assert (
        main(["search", "random", "--dataset", "demo", "--out", str(tmp_path / "x"), *option]) == 1
    )
    assert capsys.readouterr().err.startswith("error: ")
    assert not (tmp_path / "x").exists()  # nothing is created for a run that cannot start


# --- search llm, with the mock model -----------------------------------------------------


def search_llm(out: Path, attempts: int = 20, seed: int = 0, *more: str) -> int:
    arguments = ["search", "llm", "--mock", "--dataset", "demo", "--out", str(out)]
    return main([*arguments, "--attempts", str(attempts), "--seed", str(seed), *more])


def test_search_llm_runs_offline_with_the_mock_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert search_llm(out, attempts=20) == 0
    output = capsys.readouterr().out

    lines = parsed(out / "attempts.jsonl")
    header, attempts = lines[0], lines[1:]
    assert (header["system"], header["kind"], header["n_attempts"]) == ("llm", "exploratory", 20)
    assert header["proposer"]["client"]["model"] == "mock"
    assert header["proposer"]["prompt_version"] == 2
    assert header["proposer"]["reflect"] is False
    # The system prompt is in the header once, and states this run's task.
    assert "8 anonymous liquid assets" in header["proposer"]["system_prompt"]
    assert "627 trading days" in header["proposer"]["system_prompt"]
    assert "You have 20 attempts in total." in header["proposer"]["system_prompt"]
    assert len(attempts) == 20
    assert all(len(line["calls"]) == 1 for line in attempts)  # one model call per attempt
    assert "attempts  20 of 20" in output and "calls     20" in output


def test_the_reflecting_variant_makes_two_calls_from_the_second_attempt_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert search_llm(out, 8, 0, "--reflect") == 0
    capsys.readouterr()
    lines = parsed(out / "attempts.jsonl")
    assert lines[0]["system"] == "llm_reflect" and lines[0]["proposer"]["reflect"] is True
    purposes = [[call["purpose"] for call in line["calls"]] for line in lines[1:]]
    assert purposes[0] == ["propose"]
    # A failed proposal still follows its reflection; a failed reflection would stand alone.
    assert all(calls[0] == "reflect" for calls in purposes[1:])


def test_a_mock_llm_search_gives_the_same_attempts_on_every_run_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = tmp_path / "a" / "run"
    assert search_llm(reference, 15, 2, "--reflect") == 0
    again = tmp_path / "b" / "run"
    assert search_llm(again, 15, 2, "--reflect") == 0
    log = again / "attempts.jsonl"
    expected = attempts_without_clock(reference / "attempts.jsonl")
    assert attempts_without_clock(log) == expected

    # Cut the second run down to its first six attempts and continue it.
    kept = log.read_text(encoding="utf-8").splitlines(keepends=True)[:7]
    log.write_text("".join(kept), encoding="utf-8")
    capsys.readouterr()
    assert search_llm(again, 15, 2, "--reflect") == 0
    assert "continuing an interrupted run after attempt 6" in capsys.readouterr().out
    assert attempts_without_clock(log) == expected


def test_llm_runs_are_stored_under_names_that_tell_the_variants_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # no configs directory here: the mock needs none
    common = ["search", "llm", "--mock", "--dataset", "demo", "--attempts", "3"]
    assert main(common) == 0
    assert main([*common, "--reflect"]) == 0
    capsys.readouterr()
    runs = tmp_path / "runs" / "exploratory"
    assert sorted(path.name for path in runs.iterdir()) == [
        "llm-mock-demo-s0-n3",
        "llm_reflect-mock-demo-s0-n3",
    ]


def llm_config(path: Path, host: str) -> Path:
    path.write_text(
        f'[llm]\nhost = "{host}"\nmodel = "qwen3.5:9b-q4_K_M"\ntemperature = 0.7\n'
        "num_ctx = 8192\npropose_max_tokens = 400\nreflect_max_tokens = 300\n"
        'timeout_s = 5\nretries = 0\nkeep_alive = "30m"\n',
        encoding="utf-8",
    )
    return path


def test_without_a_model_server_the_search_stops_before_it_creates_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Port 1 of this machine: nothing listens there, so the connection is refused.
    config = llm_config(tmp_path / "llm.toml", "http://127.0.0.1:1")
    out = tmp_path / "run"
    arguments = ["search", "llm", "--dataset", "demo", "--attempts", "3", "--out", str(out)]
    assert main([*arguments, "--llm-config", str(config)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "ollama serve" in error
    assert "Traceback" not in error
    assert not out.exists()


@pytest.mark.parametrize(
    "host", ["http://localhost:11434", "https://ollama.com", "http://10.0.0.5:11434"]
)
def test_a_model_server_on_another_machine_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], host: str
) -> None:
    config = llm_config(tmp_path / "llm.toml", host)
    out = tmp_path / "run"
    arguments = ["search", "llm", "--dataset", "demo", "--attempts", "3", "--out", str(out)]
    assert main([*arguments, "--llm-config", str(config)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "host" in error and "is refused" in error
    assert not out.exists()


def test_the_guard_is_given_the_universes_tickers_and_the_panels_own_asset_names(
    tmp_path: Path,
) -> None:
    # Added after planting bugs in the M6 code: leaving the panel's asset names
    # out of the guard went unnoticed. On the real dataset the two lists are the
    # same; on a synthetic one (S01, S02, ...) only the panel knows the names.
    import argparse

    from phantom_alpha.cli import _guard_names
    from phantom_alpha.data.config import ConfigError
    from phantom_alpha.data.demo import load_demo

    panel, _manifest = load_demo()
    repository = Path(__file__).resolve().parents[1]
    universe = repository / "configs" / "universe.toml"

    names = _guard_names(argparse.Namespace(universe_config=universe, mock=False), panel)
    assert names[:3] == ("SPY", "QQQ", "IWM") and len(names) == 10 + 8
    assert set(panel.assets) <= set(names) and "S01" in names

    # With the mock nothing is sent anywhere, so a missing universe file is
    # tolerated; the panel's names are guarded all the same.
    missing = tmp_path / "none.toml"
    assert (
        _guard_names(argparse.Namespace(universe_config=missing, mock=True), panel) == panel.assets
    )
    # With a real model it is an error: the tickers must be known.
    with pytest.raises(ConfigError, match="not found"):
        _guard_names(argparse.Namespace(universe_config=missing, mock=False), panel)


# --- which commit is "the code" (D-81) ---------------------------------------------------


def git(repo: Path, *arguments: str) -> str:
    """Run git in a repository made by a test, with an identity of its own."""
    settings = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    completed = subprocess.run(
        ["git", "-C", str(repo), *settings, "-c", "commit.gpgsign=false", *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A small repository with the layout of this one: code, and things that are not code."""
    repo = tmp_path / "repo"
    files = {
        "src/pkg/module.py": "x = 1\n",
        "configs/benchmark.toml": 'name = "b"\n',
        "pyproject.toml": "[project]\n",
        "uv.lock": "version = 1\n",
        "docs/NOTES.md": "notes\n",
        "tests/test_x.py": "\n",
    }
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "first")
    return repo


def test_the_code_paths_are_the_source_the_configurations_and_the_pinned_dependencies() -> None:
    assert CODE_PATHS == ("src", "configs", "pyproject.toml", "uv.lock")


def test_the_code_commit_is_the_newest_commit_that_changed_the_code(repository: Path) -> None:
    inside = repository / "src" / "pkg"  # asked from inside the package, as cli.py does
    first = git(repository, "rev-parse", "HEAD")
    assert code_commit(inside) == first
    # Commits that change no code: a ledger line in results/, a document, a test.
    (repository / "results").mkdir()
    (repository / "results" / "holdout_ledger.jsonl").write_text("{}\n", encoding="utf-8")
    (repository / "docs" / "NOTES.md").write_text("more notes\n", encoding="utf-8")
    (repository / "tests" / "test_x.py").write_text("# changed\n", encoding="utf-8")
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "results and notes")
    assert git(repository, "rev-parse", "HEAD") != first
    assert code_commit(inside) == first
    # A commit that changes code is the new code commit.
    (repository / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "another dependency")
    assert code_commit(inside) == git(repository, "rev-parse", "HEAD") != first


def test_only_uncommitted_changes_to_the_code_make_it_dirty(repository: Path) -> None:
    inside = repository / "src" / "pkg"
    first = git(repository, "rev-parse", "HEAD")
    # What a final run itself leaves behind, and work on the documents: not dirty.
    (repository / "results").mkdir()
    (repository / "results" / "holdout_ledger.jsonl").write_text("{}\n", encoding="utf-8")
    (repository / "docs" / "NOTES.md").write_text("edited\n", encoding="utf-8")
    assert code_commit(inside) == first
    # Each of these is a change to the code.
    changes = {
        "src/pkg/module.py": "x = 2\n",  # an edited source file
        "src/pkg/new.py": "y = 1\n",  # a new file nobody has added yet
        "configs/benchmark.toml": 'name = "c"\n',
        "pyproject.toml": "[project]\nname = 'p'\n",
        "uv.lock": "version = 3\n",
    }
    for name, text in changes.items():
        path = repository / name
        before = path.read_text(encoding="utf-8") if path.exists() else None
        path.write_text(text, encoding="utf-8")
        assert code_commit(inside) == f"{first}-dirty", name
        if before is None:
            path.unlink()
        else:
            path.write_text(before, encoding="utf-8")
        assert code_commit(inside) == first, name


def test_outside_a_repository_there_is_no_code_commit(tmp_path: Path) -> None:
    assert code_commit(tmp_path) is None
