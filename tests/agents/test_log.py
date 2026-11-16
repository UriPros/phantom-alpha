"""The attempt log: what is written, what is read back, what is refused."""

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.log import (
    LOG_VERSION,
    AttemptRecord,
    LogCorruptError,
    LogMismatchError,
    RunHeader,
    Timing,
    is_json_value,
    open_log,
    read_log,
    without_timing,
)
from phantom_alpha.agents.types import (
    DUPLICATE_BEHAVIOUR,
    INVALID_JSON,
    INVALID_STRATEGY,
    OK,
    ModelCall,
)
from phantom_alpha.dsl.canonical import canonicalize
from phantom_alpha.engine.scoring import Score
from tests.agents.helpers import MOMENTUM, PROVISIONAL_RULE, FakeClock, log_lines, make_header

SCORE = Score(
    cagr=0.08,
    volatility=0.1,
    sharpe=0.8,
    sortino=1.1,
    max_drawdown=0.2,
    calmar=0.4,
    turnover=6.0,
    exposure=0.9,
)
TIMING = Timing(utc="2026-01-01T00:00:01.000+00:00", elapsed_s=1.5, propose_s=0.25, evaluate_s=0.5)
CALL = ModelCall(
    purpose="propose",
    prompt_sha256="p" * 64,
    seed=17,
    tries=2,
    prompt_tokens=1200,
    output_tokens=150,
    reply='{"strategy": "not json after all',
    error=None,
    timing={"wall_s": 12.5, "eval_s": 6.0},
)


def ok_record(attempt: int, **changes: Any) -> AttemptRecord:
    """An evaluated attempt with easy values. `changes` replaces individual fields."""
    record = AttemptRecord(
        attempt=attempt,
        status=OK,
        errors=(),
        proposed=MOMENTUM,
        canonical=canonicalize(MOMENTUM),
        canonical_hash=f"canonical-{attempt}",
        behaviour_hash=f"behaviour-{attempt}",
        duplicate_of=None,
        metrics=SCORE,
        ineligible=(),
        notes=None,
        calls=(),
        timing=TIMING,
    )
    return dataclasses.replace(record, **changes)


def write_attempts(path: Path, header: RunHeader, count: int) -> None:
    """A log holding the header and `count` attempts, closed."""
    with open_log(path, header, FakeClock()) as log:
        for attempt in range(1, count + 1):
            log.append(ok_record(attempt))


# --- the header --------------------------------------------------------------------------


def test_a_new_log_starts_with_the_header_line(tmp_path: Path) -> None:
    header = make_header(n_attempts=5, seed=3)
    path = tmp_path / "attempts.jsonl"

    with open_log(path, header, FakeClock()) as log:
        assert log.records == ()
        assert log.resumed is False
        assert log.header == header

    (line,) = log_lines(path)
    assert line["record"] == "run"
    assert line["log_version"] == LOG_VERSION == 1
    assert line["run_id"] == "test-run"
    assert line["kind"] == "exploratory"
    assert line["system"] == "random"
    assert line["seed"] == 3
    assert line["n_attempts"] == 5
    assert line["dataset_version"] == "unit-t1-00000000"
    assert line["dataset_content_sha256"] == "c" * 64
    assert line["dataset_file_sha256"] == "f" * 64
    assert (line["panel_days"], line["n_assets"]) == (330, 5)
    assert (line["research_start"], line["research_end"]) == (273, 330)
    assert (line["commission_bps"], line["slippage_bps"]) == (0.0, 5.0)
    assert line["eligibility"] == {
        "version": "1-provisional",
        "max_drawdown": 0.3,
        "max_turnover": 24.0,
        "min_exposure": 0.2,
    }
    assert line["dsl_version"] == "1"
    assert line["proposer"] == {"sampler_version": 1}
    assert line["code_version"] == "0.1.0"
    assert line["git_commit"] == "0123abc"
    assert line["config_hash"] == header.config_hash()
    # The only clock reading of the header, under "timing" like all the others.
    assert line["timing"] == {"started_utc": "2026-01-01T00:00:00.250+00:00"}


def test_the_header_survives_a_round_trip() -> None:
    header = make_header(git_commit=None, proposer={"model": "m", "temperature": 0.7})
    assert RunHeader.from_json(header.to_json()) == header
    # to_json() is plain JSON data: it can be written and parsed without loss.
    assert json.loads(json.dumps(header.to_json())) == header.to_json()
    assert "timing" not in header.to_json()


def test_the_config_hash_is_the_sha256_of_the_header_as_compact_sorted_json() -> None:
    header = make_header()
    text = json.dumps(header.to_json(), sort_keys=True, separators=(",", ":"))
    assert header.config_hash() == hashlib.sha256(text.encode("utf-8")).hexdigest()


CHANGES: list[dict[str, Any]] = [
    {"run_id": "another-run"},
    {"kind": "final"},
    {"system": "llm"},
    {"seed": 1},
    {"n_attempts": 11},
    {"dataset_version": "unit-t2-00000000"},
    {"dataset_content_sha256": "d" * 64},
    {"dataset_file_sha256": "e" * 64},
    {"panel_days": 331},
    {"n_assets": 6},
    {"research_start": 274},
    {"research_end": 329},
    {"commission_bps": 1.0},
    {"slippage_bps": 10.0},
    {"eligibility": dataclasses.replace(PROVISIONAL_RULE, max_drawdown=0.25)},
    {"dsl_version": "2"},
    {"proposer": {"sampler_version": 2}},
    {"code_version": "0.2.0"},
    {"git_commit": "0123abc-dirty"},
    {"environment": {"python": "3.12.13", "numpy": "2.3.4", "platform": "Linux-x86_64"}},
]


@pytest.mark.parametrize("change", CHANGES, ids=[next(iter(c)) for c in CHANGES])
def test_changing_any_field_of_the_header_changes_the_config_hash(change: dict[str, Any]) -> None:
    assert make_header(**change).config_hash() != make_header().config_hash()
    assert make_header().config_hash() == make_header().config_hash()


@pytest.mark.parametrize("change", CHANGES, ids=[next(iter(c)) for c in CHANGES])
def test_a_file_that_holds_another_run_is_refused(tmp_path: Path, change: dict[str, Any]) -> None:
    # A run is one system, one seed, one budget, one dataset, one code version.
    # In particular: raising n_attempts after looking at the results is refused.
    path = tmp_path / "attempts.jsonl"
    write_attempts(path, make_header(), count=2)
    before = path.read_bytes()

    with pytest.raises(LogMismatchError, match=next(iter(change))):
        open_log(path, make_header(**change), FakeClock())

    assert path.read_bytes() == before  # a refused file is left exactly as it was


def test_the_log_creates_the_directories_it_needs(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "exploratory" / "x" / "attempts.jsonl"
    open_log(path, make_header(), FakeClock()).close()
    assert path.is_file()


# --- attempt records ---------------------------------------------------------------------


def test_an_attempt_is_written_as_one_line_with_these_fields(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    with open_log(path, make_header(), FakeClock()) as log:
        log.append(ok_record(1))

    line = log_lines(path)[1]
    assert line == {
        "record": "attempt",
        "attempt": 1,
        "status": "ok",
        "errors": [],
        "proposed": MOMENTUM,
        "canonical": canonicalize(MOMENTUM),
        "canonical_hash": "canonical-1",
        "behaviour_hash": "behaviour-1",
        "duplicate_of": None,
        "metrics": {
            "cagr": 0.08,
            "volatility": 0.1,
            "sharpe": 0.8,
            "sortino": 1.1,
            "max_drawdown": 0.2,
            "calmar": 0.4,
            "turnover": 6.0,
            "exposure": 0.9,
        },
        "eligible": True,
        "ineligible": [],
        "notes": None,
        "calls": [],
        "timing": {
            "utc": "2026-01-01T00:00:01.000+00:00",
            "elapsed_s": 1.5,
            "propose_s": 0.25,
            "evaluate_s": 0.5,
        },
    }
    # The keys come in this order in the file, so a line reads from what
    # happened to how long it took.
    assert list(line)[:3] == ["record", "attempt", "status"]
    assert list(line)[-1] == "timing"


RECORDS = {
    "evaluated": ok_record(1),
    "ineligible": ok_record(1, ineligible=("max drawdown 37.10% is above the limit of 30%",)),
    "invalid strategy": ok_record(
        1,
        status=INVALID_STRATEGY,
        errors=("portfolio.k: must be a whole number from 1 to 5", "strategy: unknown key 'x'"),
        proposed={"x": [1, 2.5, "three", None, True]},
        canonical=None,
        canonical_hash=None,
        behaviour_hash=None,
        metrics=None,
    ),
    "invalid json, with its model call": ok_record(
        1,
        status=INVALID_JSON,
        errors=("the reply is not valid JSON",),
        proposed=None,
        canonical=None,
        canonical_hash=None,
        behaviour_hash=None,
        metrics=None,
        notes="carry this to the next round",
        calls=(CALL, dataclasses.replace(CALL, purpose="reflect", reply=None, error="timeout")),
    ),
    "duplicate": ok_record(2, status=DUPLICATE_BEHAVIOUR, duplicate_of=1, metrics=None),
}


@pytest.mark.parametrize("name", RECORDS)
def test_an_attempt_record_survives_a_round_trip(name: str) -> None:
    record = RECORDS[name]
    as_json = record.to_json()
    assert json.loads(json.dumps(as_json, allow_nan=False)) == as_json  # strict JSON
    assert AttemptRecord.from_json(as_json) == record


def test_an_undefined_metric_is_written_as_null_and_read_back_as_nan(tmp_path: Path) -> None:
    undefined = dataclasses.replace(SCORE, sharpe=math.nan, calmar=math.nan)
    path = tmp_path / "attempts.jsonl"
    with open_log(path, make_header(), FakeClock()) as log:
        log.append(ok_record(1, metrics=undefined, ineligible=("sharpe is undefined",)))

    assert "NaN" not in path.read_text(encoding="utf-8")  # NaN is not JSON
    line = log_lines(path)[1]
    assert line["metrics"]["sharpe"] is None and line["metrics"]["calmar"] is None
    assert line["metrics"]["sortino"] == 1.1

    _header, (record,) = read_log(path)
    assert record.metrics is not None
    assert math.isnan(record.metrics.sharpe) and math.isnan(record.metrics.calmar)
    assert record.metrics.sortino == 1.1


def test_only_an_evaluated_strategy_within_the_limits_is_eligible() -> None:
    assert ok_record(1).eligible is True
    assert (
        ok_record(1, ineligible=("turnover 31.20 per year is above the limit of 24",)).eligible
        is False
    )
    assert RECORDS["invalid strategy"].eligible is False
    assert RECORDS["duplicate"].eligible is False


def test_every_attempt_is_on_the_disk_as_soon_as_it_is_appended(tmp_path: Path) -> None:
    # The log is still open while the file is read through a second handle:
    # what was appended must already be there, complete. This is what lets an
    # interrupted run continue.
    path = tmp_path / "attempts.jsonl"
    log = open_log(path, make_header(), FakeClock())
    for attempt in (1, 2, 3):
        log.append(ok_record(attempt))
        text = path.read_text(encoding="utf-8")
        assert text.endswith("\n")
        assert [line["attempt"] for line in log_lines(path)[1:]] == list(range(1, attempt + 1))
        assert [record.attempt for record in log.records] == list(range(1, attempt + 1))
    log.close()


def test_attempts_can_only_be_appended_in_order_and_within_the_budget(tmp_path: Path) -> None:
    with open_log(tmp_path / "attempts.jsonl", make_header(n_attempts=2), FakeClock()) as log:
        with pytest.raises(ValueError, match="attempt 1"):
            log.append(ok_record(2))  # attempt 1 has not been written
        log.append(ok_record(1))
        with pytest.raises(ValueError, match="attempt 2"):
            log.append(ok_record(1))  # written already
        with pytest.raises(ValueError, match="status"):
            log.append(ok_record(2, status="fine"))
        log.append(ok_record(2))
        with pytest.raises(ValueError, match="budget"):
            log.append(ok_record(3))
        assert len(log.records) == 2
    assert len(log_lines(tmp_path / "attempts.jsonl")) == 3  # nothing refused was written


def test_a_record_that_is_not_strict_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    with open_log(path, make_header(), FakeClock()) as log:
        with pytest.raises(ValueError, match="JSON"):
            log.append(ok_record(1, proposed={"signal": math.nan}))
        with pytest.raises(ValueError, match="JSON"):
            log.append(ok_record(1, proposed={"signal": {1, 2}}))
    assert len(log_lines(path)) == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, True),
        (True, True),
        (3, True),
        (-2.5, True),
        ("text", True),
        ([1, [2, {"a": None}]], True),
        ({"a": {"b": [1.5, "c"]}}, True),
        (10**40, True),  # JSON has no limit on the size of a whole number
        (math.nan, False),
        (math.inf, False),
        ({"a": [1, -math.inf]}, False),
        ({1, 2}, False),
        (b"bytes", False),
        (object(), False),
        ((1, 2), True),  # a tuple is written as a list
    ],
)
def test_is_json_value(value: object, expected: bool) -> None:
    assert is_json_value(value) is expected


def test_without_timing_removes_the_key_at_every_depth() -> None:
    line = {
        "attempt": 1,
        "calls": [{"seed": 1, "timing": {"wall_s": 2.0}}, {"seed": 2, "timing": {}}],
        "proposed": {"timing": "even here", "signal": 1},
        "timing": {"utc": "x"},
    }
    assert without_timing(line) == {
        "attempt": 1,
        "calls": [{"seed": 1}, {"seed": 2}],
        "proposed": {"signal": 1},
    }
    assert "timing" in line  # the input is not modified
    assert without_timing([1, "a", None]) == [1, "a", None]


# --- reopening ---------------------------------------------------------------------------


def test_reopening_continues_the_same_run(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    header = make_header(n_attempts=5)
    write_attempts(path, header, count=3)

    with open_log(path, header, FakeClock()) as log:
        assert log.resumed is True
        assert [record.to_json() for record in log.records] == [
            ok_record(attempt).to_json() for attempt in (1, 2, 3)
        ]
        log.append(ok_record(4))

    lines = log_lines(path)
    assert [line["record"] for line in lines] == [
        "run", "attempt", "attempt", "attempt", "resume", "attempt",
    ]  # fmt: skip
    # The interruption is recorded: after how many attempts, and when.
    assert lines[4] == {
        "record": "resume",
        "attempts_done": 3,
        "timing": {"utc": "2026-01-01T00:00:00.250+00:00"},
    }
    _header, records = read_log(path)
    assert [record.attempt for record in records] == [1, 2, 3, 4]


def test_reopening_a_complete_run_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    header = make_header(n_attempts=3)
    write_attempts(path, header, count=3)
    before = path.read_bytes()

    with open_log(path, header, FakeClock()) as log:
        assert log.resumed is True
        assert len(log.records) == 3

    assert path.read_bytes() == before


def test_an_empty_file_is_started_like_a_new_one(tmp_path: Path) -> None:
    # The process died after creating the file and before writing the header.
    path = tmp_path / "attempts.jsonl"
    path.write_bytes(b"")
    with open_log(path, make_header(), FakeClock()) as log:
        assert log.records == () and log.resumed is False
    assert [line["record"] for line in log_lines(path)] == ["run"]


@pytest.mark.parametrize("cut", [1, 20, 200])
def test_an_unfinished_last_line_is_cut_off_and_that_attempt_is_made_again(
    tmp_path: Path, cut: int
) -> None:
    # The process died while writing attempt 3: its line is incomplete. With
    # cut=1 only the final newline is missing; even then the line does not
    # count, because a line is complete only when it ends with a newline.
    path = tmp_path / "attempts.jsonl"
    header = make_header(n_attempts=5)
    write_attempts(path, header, count=3)
    complete = path.read_bytes()
    path.write_bytes(complete[:-cut])

    untouched = path.read_bytes()
    _header, readable = read_log(path)
    assert [record.attempt for record in readable] == [1, 2]
    assert path.read_bytes() == untouched  # read_log never changes a file

    with open_log(path, header, FakeClock()) as log:
        assert [record.attempt for record in log.records] == [1, 2]
        log.append(ok_record(3))

    lines = log_lines(path)
    assert [line["record"] for line in lines] == ["run", "attempt", "attempt", "resume", "attempt"]
    assert lines[3]["attempts_done"] == 2
    assert [line["attempt"] for line in lines if line["record"] == "attempt"] == [1, 2, 3]


def test_a_damaged_line_that_is_not_the_last_one_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    header = make_header()
    write_attempts(path, header, count=3)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[2] = lines[2][:40] + "\n"  # attempt 2, cut short but terminated
    path.write_text("".join(lines), encoding="utf-8")
    before = path.read_bytes()

    with pytest.raises(LogCorruptError, match="line 3"):
        open_log(path, header, FakeClock())
    with pytest.raises(LogCorruptError, match="line 3"):
        read_log(path)
    assert path.read_bytes() == before  # not repaired by guessing


def test_a_missing_attempt_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    header = make_header()
    write_attempts(path, header, count=3)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    del lines[2]  # attempt 2 is gone: 1 is followed by 3
    path.write_text("".join(lines), encoding="utf-8")

    with pytest.raises(LogCorruptError, match="attempt 2"):
        open_log(path, header, FakeClock())


def test_a_header_that_was_edited_is_an_error(tmp_path: Path) -> None:
    # The stored config hash no longer matches the stored header.
    path = tmp_path / "attempts.jsonl"
    header = make_header(seed=0)
    write_attempts(path, header, count=1)
    text = path.read_text(encoding="utf-8")
    assert '"seed": 0' in text
    path.write_text(text.replace('"seed": 0', '"seed": 1', 1), encoding="utf-8")

    with pytest.raises(LogCorruptError, match="config hash"):
        open_log(path, make_header(seed=1), FakeClock())


@pytest.mark.parametrize(
    "content",
    [
        "not json at all\n",
        '{"record": "attempt", "attempt": 1}\n',  # does not start with a run record
        '{"record": "run", "log_version": 99}\n',  # a version this code does not know
        '{"record": "run", "log_version": 1}\n',  # the header's fields are missing
        '{"record": "run", "log_vers',  # an unfinished first line: there is no header to trust
        "[1, 2, 3]\n",
    ],
)
def test_a_file_that_is_not_an_attempt_log_is_an_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "attempts.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LogCorruptError):
        open_log(path, make_header(), FakeClock())
    with pytest.raises(LogCorruptError):
        read_log(path)
    assert path.read_text(encoding="utf-8") == content


def test_reading_a_log_that_does_not_exist_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(LogCorruptError, match="no attempt log"):
        read_log(tmp_path / "missing.jsonl")


def test_more_attempts_in_the_file_than_the_budget_is_an_error(tmp_path: Path) -> None:
    # Built by hand: a correct header for 2 attempts followed by 3 attempt lines.
    path = tmp_path / "attempts.jsonl"
    write_attempts(path, make_header(n_attempts=2), count=2)
    extra = json.dumps(ok_record(3).to_json())
    path.write_text(path.read_text(encoding="utf-8") + extra + "\n", encoding="utf-8")
    with pytest.raises(LogCorruptError, match="budget"):
        read_log(path)


# --- what the code ran on ----------------------------------------------------------------

MAC = {"python": "3.12.13", "numpy": "2.3.4", "platform": "macOS-27.0.1-arm64-arm-64bit"}


def test_the_header_records_the_environment_and_reads_it_back(tmp_path: Path) -> None:
    header = make_header(environment=MAC)
    assert header.to_json()["environment"] == MAC
    path = tmp_path / "attempts.jsonl"
    write_attempts(path, header, count=2)
    stored, records = read_log(path)
    assert stored == header and stored.environment == MAC and len(records) == 2
    open_log(path, header, FakeClock()).close()  # the same run: it is continued


def test_a_header_without_an_environment_is_written_as_it_always_was(tmp_path: Path) -> None:
    # The demo records no environment (its files are the same on every
    # machine), and logs written before the field existed have none. Such a
    # header has no "environment" key at all, so its hash is the old hash and
    # old logs stay readable.
    header = make_header()
    assert header.environment is None and "environment" not in header.to_json()
    path = tmp_path / "attempts.jsonl"
    write_attempts(path, header, count=1)
    assert '"environment"' not in path.read_text(encoding="utf-8")
    assert read_log(path)[0].environment is None


@pytest.mark.parametrize(
    ("stored", "now"),
    [
        (MAC, {**MAC, "numpy": "2.3.5"}),
        (MAC, {**MAC, "platform": "Linux-6.8-x86_64"}),
        (MAC, None),
        (None, MAC),
    ],
)
def test_a_run_is_not_continued_in_another_environment(
    tmp_path: Path, stored: dict[str, str] | None, now: dict[str, str] | None
) -> None:
    # Half a run on one numpy and half on another would be two experiments
    # in one log.
    path = tmp_path / "attempts.jsonl"
    write_attempts(path, make_header(environment=stored), count=2)
    with pytest.raises(LogMismatchError, match="environment"):
        open_log(path, make_header(environment=now), FakeClock())
