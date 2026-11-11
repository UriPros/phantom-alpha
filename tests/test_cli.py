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
