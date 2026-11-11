"""Tests for the command-line entry point."""

import subprocess
import sys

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
