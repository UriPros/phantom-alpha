"""The `benchmark` command, run as a user would run it, on the mock model."""

import json
from pathlib import Path

import pytest

from phantom_alpha.cli import main
from tests.bench.helpers import control_toml, dev_control

REPO = Path(__file__).resolve().parents[1]
FINAL_CONTROL = str(REPO / "configs" / "control.toml")

CONFIG = """
name = "small"
systems = ["random", "llm_reflect"]
seeds = [0, 1]
n_attempts = 6
selection_version = "1"
llm = "mock"

[costs]
commission_bps = 0.0
slippage_bps = 5.0
sensitivity_bps = [0.0]

[[parts]]
name = "market"
dataset = "demo"
"""


def write(tmp_path: Path, text: str = CONFIG) -> Path:
    path = tmp_path / "bench.toml"
    path.write_text(text, encoding="utf-8")
    return path


def benchmark(tmp_path: Path, *extra: str, config: Path | None = None) -> int:
    arguments = [
        "benchmark",
        "--config",
        str(config if config is not None else write(tmp_path)),
        "--out",
        str(tmp_path / "run"),
        "--control-config",
        FINAL_CONTROL,
        *extra,
    ]
    return main(arguments)


def test_the_whole_protocol_runs_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark(tmp_path) == 0
    output = capsys.readouterr().out
    run = tmp_path / "run"
    assert "benchmark small (exploratory), selection rule 1" in output
    assert "research   4 runs of 6 attempts are complete" in output
    for system in ("random", "llm_reflect"):
        for seed in (0, 1):
            assert (run / "market" / system / f"seed-{seed}" / "attempts.jsonl").exists()
    manifest = json.loads((run / "freeze_manifest.json").read_text(encoding="utf-8"))
    assert f"freeze     {manifest['freeze_sha256']}" in output
    # Every run of a benchmark records what it ran on.
    log = run / "market" / "llm_reflect" / "seed-1" / "attempts.jsonl"
    header = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert set(header["environment"]) == {"python", "numpy", "platform"}
    assert manifest["kind"] == "exploratory" and len(manifest["runs"]) == 4
    assert json.loads((run / "validation.json").read_text(encoding="utf-8"))["parts"]["market"]
    # An exploratory run keeps its ledger in its own directory, not in results/:
    # one line for the validation results, one for the holdout (D-82).
    ledger = [
        json.loads(line)
        for line in (run / "holdout_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [line["record"] for line in ledger] == ["validation", "holdout"]
    assert all(line["freeze_sha256"] == manifest["freeze_sha256"] for line in ledger)
    assert "part market: Sharpe ratio at 5 bp, by period" in output
    # Both baselines and both systems, for both seeds.
    for label in ("buy_and_hold", "momentum_12_1", "random", "llm_reflect"):
        assert output.count(f"  {label}") == 2


def test_running_it_again_computes_nothing_and_shows_the_same(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark(tmp_path) == 0
    first = capsys.readouterr().out
    files = {path: path.read_bytes() for path in (tmp_path / "run").rglob("*") if path.is_file()}
    assert benchmark(tmp_path) == 0
    second = capsys.readouterr().out
    # The research is not run again, and says so; everything after that line
    # (the freeze hash and every number) is what the first run printed.
    assert "research   frozen: no run is made or continued" in second
    assert second.split("freeze     ")[1] == first.split("freeze     ")[1]
    again = {path: path.read_bytes() for path in (tmp_path / "run").rglob("*") if path.is_file()}
    assert again == files  # no file changed, the ledger has still one line


def test_the_stages_can_be_run_one_at_a_time_and_only_in_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark(tmp_path, "--stage", "validation") == 1
    assert "validation comes after the freeze" in capsys.readouterr().err
    assert benchmark(tmp_path, "--stage", "freeze") == 1
    assert "research is not complete" in capsys.readouterr().err
    assert benchmark(tmp_path, "--stage", "research") == 0
    assert benchmark(tmp_path, "--stage", "holdout") == 1
    assert "holdout comes after the freeze" in capsys.readouterr().err
    assert benchmark(tmp_path, "--stage", "freeze") == 0
    assert benchmark(tmp_path, "--stage", "research") == 1
    assert "is frozen" in capsys.readouterr().err
    assert benchmark(tmp_path, "--stage", "holdout") == 1
    assert "holdout comes after validation" in capsys.readouterr().err
    assert benchmark(tmp_path, "--stage", "validation") == 0
    assert benchmark(tmp_path, "--stage", "holdout") == 0
    assert "part market" in capsys.readouterr().out


def test_a_configuration_written_for_the_provisional_rule_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Until 2026-11-13 the command ran under the provisional rule and this
    # test checked that --final was refused. The rule is frozen as version 1
    # now (D-69); that a final run refuses a provisional rule is still tested
    # where a provisional rule can be built (tests/bench/test_protocol.py).
    # What the command can still be asked for is the old version, by name.
    ledger = tmp_path / "ledger.jsonl"
    old = write(
        tmp_path, CONFIG.replace('selection_version = "1"', 'selection_version = "1-provisional"')
    )
    for extra in ((), ("--final", "--ledger", str(ledger))):
        assert benchmark(tmp_path, *extra, config=old) == 1
        assert "this code implements '1'" in capsys.readouterr().err
    assert not (tmp_path / "run").exists() and not ledger.exists()


def committed_code(monkeypatch: pytest.MonkeyPatch, commit: str | None = "0123abc") -> None:
    """Make the command believe the code is at `commit`.

    A final run needs committed code (D-81). What the real answer is depends
    on whether whoever runs the tests has uncommitted changes, and a test
    must not.
    """
    monkeypatch.setattr("phantom_alpha.cli._git_commit", lambda: commit)


def test_a_final_run_on_unprotected_data_writes_to_the_ledger_it_is_given(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The frozen rule lets a final run start. On the demo market it is still a
    # run on synthetic data; the test names its own ledger so that the
    # committed one (results/holdout_ledger.jsonl) is never touched by a test.
    committed_code(monkeypatch)
    ledger = tmp_path / "ledger.jsonl"
    assert benchmark(tmp_path, "--final", "--ledger", str(ledger)) == 0
    assert "benchmark small (final), selection rule 1" in capsys.readouterr().out
    lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    # No "research" line: the demo market is not protected data.
    assert [line["record"] for line in lines] == ["validation", "holdout"]
    assert all(line["kind"] == "final" for line in lines)


@pytest.mark.parametrize("commit", [None, "0123abc-dirty"])
def test_a_final_run_does_not_start_on_code_that_is_not_committed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    commit: str | None,
) -> None:
    committed_code(monkeypatch, commit)
    ledger = tmp_path / "ledger.jsonl"
    assert benchmark(tmp_path, "--final", "--ledger", str(ledger)) == 1
    assert "a final run is made by committed code" in capsys.readouterr().err
    assert not (tmp_path / "run").exists() and not ledger.exists()
    # The same code may make an exploratory run; its headers say what it was.
    assert benchmark(tmp_path, "--stage", "research") == 0
    log = tmp_path / "run" / "market" / "random" / "seed-0" / "attempts.jsonl"
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[0])["git_commit"] == commit


def protected_benchmark(tmp_path: Path) -> list[str]:
    """The arguments of a benchmark on two development markets declared as protected."""
    control = tmp_path / "control.toml"
    control.write_text(control_toml(dev_control((51, 52))), encoding="utf-8")
    text = CONFIG.replace('dataset = "demo"', f'control = "{control}"')
    return ["benchmark", "--config", str(write(tmp_path, text)), "--control-config", str(control)]


def test_a_final_run_on_protected_data_has_one_place_and_one_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Elsewhere it would be a search, and a look at the holdout, that the
    # committed ledger never hears of (D-82).
    committed_code(monkeypatch)
    monkeypatch.chdir(tmp_path)  # the default places are relative to the working directory
    arguments = [*protected_benchmark(tmp_path), "--final"]
    elsewhere = ["--out", str(tmp_path / "run")]
    other_ledger = ["--ledger", str(tmp_path / "ledger.jsonl")]
    for extra in (elsewhere, other_ledger, [*elsewhere, *other_ledger]):
        assert main([*arguments, *extra]) == 1
        error = capsys.readouterr().err
        assert "is protected data" in error and "--out and --ledger are refused" in error
        assert "control_dev-g1s51" in error
    for name in ("run", "ledger.jsonl", "runs", "results"):
        assert not (tmp_path / name).exists()
    # An exploratory run may still be put anywhere: it stops after research.
    assert main([*arguments[:-1], *elsewhere]) == 0
    assert "stopped after research" in capsys.readouterr().out


def test_a_final_run_on_protected_data_is_in_the_committed_ledger_from_its_first_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    committed_code(monkeypatch)
    monkeypatch.chdir(tmp_path)
    arguments = [*protected_benchmark(tmp_path), "--final"]
    ledger = tmp_path / "results" / "holdout_ledger.jsonl"

    def lines() -> list[dict[str, object]]:
        return [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]

    assert main([*arguments, "--stage", "research"]) == 0
    (started,) = lines()
    assert (started["record"], started["run_id"]) == ("research", "small")
    assert started["part"] == "market" and len(started["datasets"]) == 2
    assert started["git_commit"] == "0123abc"
    assert (tmp_path / "runs" / "final" / "small" / "market").is_dir()
    assert main(arguments) == 0  # freeze, validation, holdout
    assert [line["record"] for line in lines()] == ["research", "validation", "holdout"]
    assert main(arguments) == 0  # again: what is stored, and no new line
    assert len(lines()) == 3


def test_an_exploratory_run_stops_after_research_on_protected_control_markets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two development markets stand in for the final control realisations:
    # the command is told, with --control-config, that they are the protected ones.
    control = tmp_path / "control.toml"
    control.write_text(control_toml(dev_control((51, 52))), encoding="utf-8")
    text = CONFIG.replace('dataset = "demo"', f'control = "{control}"')
    arguments = [
        "benchmark",
        "--config",
        str(write(tmp_path, text)),
        "--out",
        str(tmp_path / "run"),
        "--control-config",
        str(control),
    ]
    assert main(arguments) == 0
    output = capsys.readouterr().out
    assert "stopped after research" in output and "protected data" in output
    assert "control_dev-g1s51" in output and "control_dev-g1s52" in output
    run = tmp_path / "run"
    assert (run / "market" / "random" / "seed-1" / "attempts.jsonl").exists()
    for name in ("freeze_manifest.json", "validation.json", "holdout.json", "holdout_ledger.jsonl"):
        assert not (run / name).exists()
    # Asking for the later stages by name is refused, not skipped.
    assert main([*arguments, "--stage", "freeze"]) == 0
    assert main([*arguments, "--stage", "validation"]) == 1
    assert "is protected" in capsys.readouterr().err
    assert not (run / "validation.json").exists()
    # The same markets, not listed as protected, go through.
    assert main([*arguments[:-1], FINAL_CONTROL, "--stage", "validation"]) == 0


def test_without_the_list_of_protected_markets_nothing_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["benchmark", "--config", str(write(tmp_path)), "--out", str(tmp_path / "run")]
    assert main([*arguments, "--control-config", str(tmp_path / "none.toml")]) == 1
    assert "config file not found" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_the_research_stage_can_be_limited_to_one_part(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    control = tmp_path / "dev.toml"
    control.write_text(control_toml(dev_control((51, 52))), encoding="utf-8")
    text = CONFIG + f'\n[[parts]]\nname = "control"\ncontrol = "{control}"\n'
    config = write(tmp_path, text)
    assert benchmark(tmp_path, "--stage", "research", "--part", "control", config=config) == 0
    assert "research   4 runs" in capsys.readouterr().out
    run = tmp_path / "run"
    assert (run / "control").exists() and not (run / "market").exists()
    assert benchmark(tmp_path, "--stage", "research", "--part", "nowhere", config=config) == 1
    assert "unknown parts" in capsys.readouterr().err
    assert benchmark(tmp_path, config=config) == 0  # the rest, then the later stages
    assert "part control" in capsys.readouterr().out


def test_a_configuration_changed_after_the_run_started_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark(tmp_path, "--stage", "research") == 0
    capsys.readouterr()
    bigger = write(tmp_path, CONFIG.replace("n_attempts = 6", "n_attempts = 8"))
    assert benchmark(tmp_path, config=bigger) == 1
    assert "holds a different run" in capsys.readouterr().err  # the budget is fixed (D-46)
