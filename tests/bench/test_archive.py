"""The archive of a frozen run: what cannot be made again, small enough to commit (D-83)."""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.log import read_log
from phantom_alpha.bench.archive import (
    INDEX_FILE,
    TIMING_FILE,
    build_archive,
    from_steps,
    read_archived_log,
    read_archived_timing,
    to_steps,
    write_archive,
)
from phantom_alpha.bench.config import SYSTEM_RANDOM_LONG, SYSTEMS
from phantom_alpha.bench.freeze import FREEZE_FILE, HASH_KEY
from phantom_alpha.bench.protocol import (
    VALIDATION_FILE,
    Benchmark,
    ProtocolError,
    expected_runs,
    freeze_stage,
    research_stage,
)
from phantom_alpha.cli import main
from tests.bench.helpers import make_bench, mock_llm
from tests.bench.test_time_matched import run_all, timed_bench


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Benchmark:
    """A benchmark with a long random run, through all four stages."""
    bench = timed_bench(tmp_path_factory.mktemp("archived"))
    run_all(bench)
    return bench


@pytest.fixture(scope="module")
def archived(finished: Benchmark, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("results") / "t"
    _sizes, written = write_archive(finished.directory, out)
    assert written
    return out


def stored(bench: Benchmark, name: str) -> dict[str, Any]:
    content: dict[str, Any] = json.loads((bench.directory / name).read_text(encoding="utf-8"))
    return content


def index_of(out: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads((out / INDEX_FILE).read_text(encoding="utf-8"))
    return content


# --- running times as steps of whole microseconds ------------------------------------------


def test_running_times_are_stored_as_microsecond_steps_and_come_back_exactly() -> None:
    assert to_steps([0.5, 0.75, 0.75, 2.0]) == [500_000, 250_000, 0, 1_250_000]
    assert from_steps([500_000, 250_000, 0, 1_250_000]) == [0.5, 0.75, 0.75, 2.0]
    assert to_steps([]) == [] and from_steps([]) == []
    # Times as a log holds them: decimal numbers with six places, most of
    # which a binary float cannot hold exactly. They must come back as the
    # very same floats, or a cut made from the archive could differ by one
    # attempt from the cut that was made.
    times = [0.000001, 0.1, 0.361553, 0.3, 57.647544, 822.123457, 822.123457, 190930.193001]
    assert from_steps(to_steps(times)) == times


# --- what is in the archive ----------------------------------------------------------------


def test_every_run_with_the_common_budget_is_archived_byte_for_byte(
    finished: Benchmark, archived: Path
) -> None:
    index = index_of(archived)
    frozen = {
        (run["part"], run["system"], run["seed"]): run
        for run in stored(finished, FREEZE_FILE)["runs"]
    }
    assert {(log["part"], log["system"], log["seed"]) for log in index["logs"]} == {
        ("market", system, seed) for system in SYSTEMS for seed in (0, 1)
    }
    for log in index["logs"]:
        original = finished.log_path(log["part"], log["system"], log["seed"]).read_bytes()
        restored = read_archived_log(archived, log["file"])
        assert restored == original
        # The hash in the index is the hash the freeze recorded for that log.
        assert log["sha256"] == hashlib.sha256(restored).hexdigest()
        assert log["sha256"] == frozen[(log["part"], log["system"], log["seed"])]["log_sha256"]
    # The model's replies are in there: that is what cannot be made again.
    llm = next(log for log in index["logs"] if log["system"] == "llm")
    assert b'"reply"' in read_archived_log(archived, llm["file"])
    # The long runs are not copied, only their times.
    assert not list(archived.rglob(f"*{SYSTEM_RANDOM_LONG}*"))


def test_the_times_of_the_long_runs_are_archived_and_give_the_same_cut(
    finished: Benchmark, archived: Path
) -> None:
    runs = read_archived_timing(archived)
    assert [(run["part"], run["seed"]) for run in runs] == [("market", 0), ("market", 1)]
    validation = stored(finished, VALIDATION_FILE)["parts"]["market"]["seeds"]
    for position, run in enumerate(runs):
        path = finished.log_path("market", SYSTEM_RANDOM_LONG, run["seed"])
        _header, records = read_log(path)
        assert run["elapsed_s"] == [record.timing.elapsed_s for record in records]
        assert run["attempts"] == len(records)
        assert run["log_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        # The cut the validation stage made can be made again from the archive.
        for cut in validation[position]["time_matched"].values():
            within = sum(1 for seconds in run["elapsed_s"] if seconds <= cut["limit_s"])
            assert within == cut["attempts"]
    index = index_of(archived)
    assert index["long_run_timing"] == {
        "file": TIMING_FILE,
        "runs": 2,
        "attempts": sum(run["attempts"] for run in runs),
    }


def test_the_index_holds_the_freeze_without_its_lists_of_candidates(
    finished: Benchmark, archived: Path
) -> None:
    manifest = stored(finished, FREEZE_FILE)
    index = index_of(archived)
    assert index["freeze_sha256"] == manifest[HASH_KEY]
    assert (index["run_id"], index["kind"]) == ("t", "exploratory")
    frozen = index["freeze"]
    for key, value in manifest.items():
        if key != "runs":
            assert frozen[key] == value, key
    assert len(frozen["runs"]) == len(manifest["runs"]) == len(expected_runs(finished.config))
    for summary, run in zip(frozen["runs"], manifest["runs"], strict=True):
        assert "candidates" not in summary
        assert summary["n_candidates"] == len(run["candidates"])
        # The one hash of the list: someone who makes the run again from its
        # seed can check that it proposed the same strategies.
        compact = json.dumps(run["candidates"], sort_keys=True, separators=(",", ":"))
        assert summary["candidates_sha256"] == hashlib.sha256(compact.encode("utf-8")).hexdigest()
        for key in ("part", "system", "seed", "header_sha256", "log_sha256", "dataset_version"):
            assert summary[key] == run[key]


def test_a_run_without_a_long_run_has_no_timing_file(tmp_path: Path) -> None:
    bench = make_bench(tmp_path / "run")
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    files = build_archive(bench.directory)
    assert TIMING_FILE not in files
    index = json.loads(files[INDEX_FILE])
    assert index["long_run_timing"] == {"file": None, "runs": 0, "attempts": 0}
    assert len(index["logs"]) == 6


# --- it is the same every time, and never overwritten --------------------------------------


def test_the_same_run_gives_the_same_archive(finished: Benchmark, archived: Path) -> None:
    files = build_archive(finished.directory)
    assert files == build_archive(finished.directory)
    on_disk = {
        path.relative_to(archived).as_posix(): path.read_bytes()
        for path in archived.rglob("*")
        if path.is_file()
    }
    assert on_disk == files
    # Compressed files carry no time of their own: the bytes depend on the content only.
    assert gzip.decompress(files[TIMING_FILE]).endswith(b"\n")


def test_archiving_again_writes_nothing_and_another_archive_is_not_overwritten(
    finished: Benchmark, archived: Path, tmp_path: Path
) -> None:
    before = {path: path.stat().st_mtime_ns for path in archived.rglob("*") if path.is_file()}
    sizes, written = write_archive(finished.directory, archived)
    assert not written and set(sizes) == {p.relative_to(archived).as_posix() for p in before}
    assert {path: path.stat().st_mtime_ns for path in before} == before
    # A directory that holds anything else is left alone.
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("mine\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="An archive is not overwritten"):
        write_archive(finished.directory, other)
    assert [path.name for path in other.iterdir()] == ["notes.txt"]
    # So is an archive of this run in which one file was changed.
    changed = tmp_path / "changed"
    write_archive(finished.directory, changed)
    (changed / INDEX_FILE).write_text("{}\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="An archive is not overwritten"):
        write_archive(finished.directory, changed)
    assert (changed / INDEX_FILE).read_text(encoding="utf-8") == "{}\n"


# --- what is refused ---------------------------------------------------------------------


def test_a_run_that_is_not_frozen_is_not_archived(tmp_path: Path) -> None:
    bench = timed_bench(tmp_path / "run")
    research_stage(bench, mock_llm())
    with pytest.raises(ProtocolError, match="is not frozen"):
        write_archive(bench.directory, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_log_changed_after_the_freeze_is_not_archived(tmp_path: Path) -> None:
    bench = timed_bench(tmp_path / "run")
    run_all(bench)
    path = bench.log_path("market", "llm", 0)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ProtocolError, match="is not the log that was frozen"):
        write_archive(bench.directory, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    path.unlink()
    with pytest.raises(ProtocolError, match="does not exist"):
        write_archive(bench.directory, tmp_path / "out")


# --- the command ---------------------------------------------------------------------------


def test_the_archive_command_writes_under_results_and_says_how_large_it_is(
    finished: Benchmark,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)  # the default place is relative to the working directory
    assert main(["archive", str(finished.directory)]) == 0
    output = capsys.readouterr().out
    out = tmp_path / "results" / finished.directory.name
    assert (out / INDEX_FILE).exists() and (out / TIMING_FILE).exists()
    total = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    assert "logs       6 attempt logs" in output
    assert f"total      {total:,} bytes in 8 files" in output
    assert main(["archive", str(finished.directory)]) == 0
    assert "already there, nothing was written" in capsys.readouterr().out
    assert main(["archive", str(tmp_path / "nowhere")]) == 1
    assert "is not a directory" in capsys.readouterr().err
    (out / "extra.txt").write_text("x\n", encoding="utf-8")
    assert main(["archive", str(finished.directory)]) == 1
    assert "An archive is not overwritten" in capsys.readouterr().err
