"""The `report` command, run as a user would run it, after a benchmark on the mock model."""

import json
from pathlib import Path

import pytest

from phantom_alpha.cli import main
from tests.bench.helpers import control_toml, dev_control

REPO = Path(__file__).resolve().parents[1]
FINAL_CONTROL = str(REPO / "configs" / "control.toml")

CONFIG = """
name = "small"
systems = ["random", "llm"]
seeds = [0, 1]
n_attempts = 8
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
control = "{control}"

[time_matched]
attempts = 20

[control_analysis]
part = "control"
true_sharpe_paths = 3
true_sharpe_first_seed = 900
reference_realisations = 4
reference_first_seed = 950
"""


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """A benchmark configuration with a control part of two development markets."""
    control = tmp_path / "dev.toml"
    control.write_text(control_toml(dev_control((51, 52))), encoding="utf-8")
    path = tmp_path / "bench.toml"
    path.write_text(CONFIG.format(control=control), encoding="utf-8")
    return path


def benchmark(tmp_path: Path, config: Path, protected: str = FINAL_CONTROL) -> int:
    return main(
        [
            "benchmark",
            "--config",
            str(config),
            "--out",
            str(tmp_path / "run"),
            "--control-config",
            protected,
        ]
    )


def test_the_report_is_built_from_a_finished_run(
    tmp_path: Path, config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark(tmp_path, config) == 0
    capsys.readouterr()
    run = tmp_path / "run"
    assert main(["report", str(run)]) == 0
    output = capsys.readouterr().out
    # The control analysis is computed on the way, and says so.
    assert "control    true Sharpe of" in output and "over 3 fresh markets" in output
    assert "control    reference: random search on 4 fresh markets" in output
    assert "report     small (exploratory, evaluated)" in output
    assert f"page       {run / 'report.html'}" in output
    numbers = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert [part["name"] for part in numbers["parts"]] == ["market", "control"]
    assert numbers["control"]["reference"]["markets"] == 4
    assert numbers["comparisons"] == 2 * (
        1 + 4 + 1
    )  # per part: 1 primary, 4 baselines, 1 secondary
    page = (run / "report.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and "Phantom Alpha: small" in page
    assert "The no-alpha control (part control)" in page
    assert (run / "control_analysis.json").exists()
    assert (run / "control_reference" / "freeze_manifest.json").exists()


def test_building_the_report_again_changes_nothing(
    tmp_path: Path, config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark(tmp_path, config) == 0
    run = tmp_path / "run"
    assert main(["report", str(run)]) == 0
    files = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
    capsys.readouterr()
    assert main(["report", str(run)]) == 0
    # The control analysis is stored: it is read back, not computed again.
    assert "control    " not in capsys.readouterr().out
    assert {path: path.read_bytes() for path in run.rglob("*") if path.is_file()} == files


def test_the_report_can_be_written_somewhere_else(
    tmp_path: Path, config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark(tmp_path, config) == 0
    out = tmp_path / "elsewhere" / "deep"
    assert main(["report", str(tmp_path / "run"), "--out", str(out)]) == 0
    assert (out / "report.html").exists() and (out / "report.json").exists()
    assert not (tmp_path / "run" / "report.html").exists()


def test_a_run_that_stopped_after_research_gets_the_research_report(
    tmp_path: Path, config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The same control markets, this time named as the protected ones: the
    # exploratory benchmark stops after research, as on real data.
    assert benchmark(tmp_path, config, protected=str(tmp_path / "dev.toml")) == 0
    assert "stopped after research" in capsys.readouterr().out
    run = tmp_path / "run"
    assert main(["report", str(run)]) == 0
    assert "report     run (exploratory, research only)" in capsys.readouterr().out
    page = (run / "report.html").read_text(encoding="utf-8")
    assert "This run has not been evaluated." in page
    assert "Differences in holdout Sharpe" not in page and "no-alpha control" not in page
    # No validation or holdout number was computed for the report either.
    for name in ("validation.json", "holdout.json", "control_analysis.json", "control_reference"):
        assert not (run / name).exists()


def test_what_is_not_a_run_is_refused_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(tmp_path / "missing")]) == 1
    assert "is not a directory" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["report", str(empty)]) == 1
    assert "no attempt log" in capsys.readouterr().err
    assert list(empty.iterdir()) == []  # nothing was written


# --- the report is bound to the code of the run (D-81) -----------------------------------


def at_commit(monkeypatch: pytest.MonkeyPatch, commit: str | None) -> None:
    """Make the command believe the code is at `commit`."""
    monkeypatch.setattr("phantom_alpha.cli._git_commit", lambda: commit)


def run_benchmark(tmp_path: Path, config: Path, *extra: str) -> int:
    arguments = ["benchmark", "--config", str(config), "--out", str(tmp_path / "run")]
    return main([*arguments, "--control-config", FINAL_CONTROL, *extra])


def test_the_report_records_the_code_that_made_it(
    tmp_path: Path,
    config: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at_commit(monkeypatch, "aaa111")
    assert run_benchmark(tmp_path, config) == 0
    assert main(["report", str(tmp_path / "run")]) == 0
    assert "warning" not in capsys.readouterr().err
    run = json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))["run"]
    assert (run["git_commit"], run["report_commit"], run["same_code"]) == ("aaa111", "aaa111", True)
    page = (tmp_path / "run" / "report.html").read_text(encoding="utf-8")
    assert "report made by" in page and "not made by the code of the run" not in page


@pytest.mark.parametrize("later", ["bbb222", "aaa111-dirty", None])
def test_the_report_of_an_exploratory_run_by_other_code_says_so(
    tmp_path: Path,
    config: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    later: str | None,
) -> None:
    at_commit(monkeypatch, "aaa111")
    assert run_benchmark(tmp_path, config) == 0
    assert main(["report", str(tmp_path / "run")]) == 0  # the control analysis, by the run's code
    capsys.readouterr()
    at_commit(monkeypatch, later)
    assert main(["report", str(tmp_path / "run"), "--out", str(tmp_path / "out")]) == 0
    error = capsys.readouterr().err
    assert "warning: the run was frozen with the code at commit aaa111" in error
    run = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))["run"]
    assert run["git_commit"] == "aaa111" and run["report_commit"] == later
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    if later is None:
        # Nothing to name on the page; the command has said it on the terminal.
        assert run["same_code"] is None and "commit was not recorded" in page
    else:
        assert run["same_code"] is False
        assert "This report was not made by the code of the run." in page


@pytest.mark.parametrize("later", ["bbb222", "aaa111-dirty", None])
def test_the_report_of_a_final_run_is_made_by_the_frozen_code_or_not_at_all(
    tmp_path: Path,
    config: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    later: str | None,
) -> None:
    # The intervals and the list of comparisons are part of what a final
    # freeze fixes. A report by other code could show other statistics of the
    # same holdout, after it has been seen.
    at_commit(monkeypatch, "aaa111")
    ledger = tmp_path / "ledger.jsonl"  # the markets here are development markets
    assert run_benchmark(tmp_path, config, "--final", "--ledger", str(ledger)) == 0
    at_commit(monkeypatch, later)
    assert main(["report", str(tmp_path / "run")]) == 1
    assert "The report of a final run is made by the code that was frozen" in (
        capsys.readouterr().err
    )
    for name in ("report.json", "report.html", "control_analysis.json", "control_reference"):
        assert not (tmp_path / "run" / name).exists()
    at_commit(monkeypatch, "aaa111")
    assert main(["report", str(tmp_path / "run")]) == 0
    run = json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))["run"]
    assert run["kind"] == "final" and run["same_code"] is True
