"""The `demo` command: everything in one command, offline, the same files every time.

The tests use a smaller configuration than configs/demo.toml so that the
command, which runs the whole protocol, the control analysis and the report,
takes a few seconds. CI also runs the real demo once.
"""

import json
from pathlib import Path

import pytest

from phantom_alpha.agents.log import read_log
from phantom_alpha.cli import DemoClock, main
from tests.bench.helpers import control_toml, dev_control

REPO = Path(__file__).resolve().parents[1]
FINAL_CONTROL = str(REPO / "configs" / "control.toml")

CONFIG = """
name = "tiny"
systems = ["random", "llm", "llm_reflect"]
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
attempts = 40

[control_analysis]
part = "control"
true_sharpe_paths = 3
true_sharpe_first_seed = 900
reference_realisations = 4
reference_first_seed = 950
"""


@pytest.fixture
def config(tmp_path: Path) -> Path:
    control = tmp_path / "dev.toml"
    control.write_text(control_toml(dev_control((51, 52))), encoding="utf-8")
    path = tmp_path / "demo.toml"
    path.write_text(CONFIG.format(control=control), encoding="utf-8")
    return path


def demo(out: Path, config: Path) -> int:
    return main(
        ["demo", "--config", str(config), "--out", str(out), "--control-config", FINAL_CONTROL]
    )


def files(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_the_demo_runs_everything_and_writes_the_report(
    tmp_path: Path, config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    assert demo(run, config) == 0
    output = capsys.readouterr().out
    assert "synthetic markets and a mock model, offline" in output
    assert "say nothing about any language model" in output
    # 2 parts x 2 seeds x (3 systems + the long random run).
    assert "research   16 runs are complete" in output
    assert "control    reference: random search on 4 fresh markets" in output
    assert "part market: Sharpe ratio at 5 bp, by period" in output and "random@llm" in output
    assert f"report     {run / 'report.html'}" in output
    for name in (
        "freeze_manifest.json",
        "validation.json",
        "holdout.json",
        "holdout_ledger.jsonl",  # the demo's own ledger, not results/holdout_ledger.jsonl
        "control_analysis.json",
        "report.json",
        "report.html",
    ):
        assert (run / name).exists(), name
    page = (run / "report.html").read_text(encoding="utf-8")
    assert "This run used the mock model." in page and "The no-alpha control" in page
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert report["run"]["kind"] == "exploratory" and report["run"]["evaluated"]
    # The demo's files are the same on every machine and at every commit:
    # they record neither.
    assert report["run"]["environment"] is None and report["run"]["report_commit"] is None
    log = run / "market" / "random" / "seed-0" / "attempts.jsonl"
    header = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert header["git_commit"] is None and "environment" not in header


def test_two_demo_runs_give_the_same_files_byte_for_byte(tmp_path: Path, config: Path) -> None:
    # The acceptance criterion of milestone M9: "produces the same numbers
    # twice". With the simulated clock even the timestamps in the logs agree.
    assert demo(tmp_path / "first", config) == 0
    assert demo(tmp_path / "second", config) == 0
    first, second = files(tmp_path / "first"), files(tmp_path / "second")
    assert sorted(first) == sorted(second) and len(first) > 20
    assert first == second


def test_running_the_demo_again_computes_nothing(
    tmp_path: Path, config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    assert demo(run, config) == 0
    before = files(run)
    capsys.readouterr()
    assert demo(run, config) == 0
    output = capsys.readouterr().out
    assert "research   frozen: no run is made or continued" in output
    assert "control    true Sharpe" not in output  # read back, not computed again
    assert files(run) == before


def test_in_the_demo_an_agent_takes_longer_than_random_search(tmp_path: Path, config: Path) -> None:
    # The made-up model latency: without it the cut of the long random run
    # would sit at the common budget and the time-matched analysis would show
    # nothing. With it a cut keeps more attempts than the common budget of 8.
    run = tmp_path / "run"
    assert demo(run, config) == 0
    seconds = {
        system: read_log(run / "market" / system / "seed-0" / "attempts.jsonl")[1][
            -1
        ].timing.elapsed_s
        for system in ("random", "llm", "llm_reflect")
    }
    assert seconds["random"] < seconds["llm"] < seconds["llm_reflect"]
    validation = json.loads((run / "validation.json").read_text(encoding="utf-8"))
    cut = validation["parts"]["market"]["seeds"][0]["time_matched"]["llm"]
    assert 8 < cut["attempts"] <= 40


def test_the_demo_refuses_a_real_model(
    tmp_path: Path, config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real = tmp_path / "real.toml"
    real.write_text(
        config.read_text(encoding="utf-8").replace('llm = "mock"', 'llm = "configs/llm.toml"'),
        encoding="utf-8",
    )
    assert demo(tmp_path / "run", real) == 1
    assert "the demo runs on the mock model" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_the_demo_clock_only_counts() -> None:
    # One millisecond per reading, and nothing from the machine's clock: two
    # clocks read the same way give the same readings.
    first, second = DemoClock(), DemoClock()
    readings = [first.seconds(), first.seconds(), first.utc_now()]
    assert readings == [0.001, 0.002, "2000-01-01T00:00:00.003+00:00"]
    assert [second.seconds(), second.seconds(), second.utc_now()] == readings
    first.advance(5)
    assert first.seconds() == pytest.approx(0.009)
