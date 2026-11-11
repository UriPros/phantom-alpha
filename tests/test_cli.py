"""Tests for the command-line entry point."""

import subprocess
import sys
from pathlib import Path

import pytest

from phantom_alpha import __version__
from phantom_alpha.cli import main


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


def test_baseline_on_any_other_dataset_shows_the_research_period_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A stand-in for a real dataset: a synthetic market stored under tmp_path,
    # with a universe config that splits it by dates.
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

    arguments = ["baseline", "--dataset", manifest.dataset_version, "--root", str(tmp_path)]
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
