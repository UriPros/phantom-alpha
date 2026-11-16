"""The attempt log: one text file per run, one JSON object per line (JSONL).

    line 1        {"record": "run", ...}       what the run is: system, seed, budget,
                                               dataset, costs, eligibility rule, code
    then          {"record": "attempt", ...}   one per attempt, in order: 1, 2, 3, ...
    possibly      {"record": "resume", ...}    the run was interrupted and continued here

The file is only ever appended to, and every line is pushed to the disk before
the next attempt starts. A run that is interrupted after two hours therefore
loses at most the attempt that was in progress, and continues from the file
(PLAN.md section 8.1).

Everything a later stage needs is in this file: the selection, the statistics
and the report read attempt logs and nothing else from a research run.

Clock readings are kept apart. Every value that comes from a clock (the
timestamp, durations) sits under a key called "timing", at whatever depth.
Everything outside "timing" is a function of the run's settings and inputs, so
two runs with the same seed must agree on it exactly. Tests compare logs with
the "timing" keys removed, and with a fake clock byte for byte.

Resuming. Opening an existing file with the same header continues that run.
Opening it with a different header is refused: a run has one system, one seed,
one budget, one dataset and one code version, fixed before it starts. In
particular the budget cannot be raised after looking at the results.

A line counts only if it is complete (ends with a newline). If the process
died while writing, the unfinished last line is cut off when the file is
reopened, and that attempt is made again. A damaged line anywhere else is an
error: the file is not repaired by guessing.

NaN. JSON has no NaN. An undefined metric is written as null and read back as
NaN. (Two records with a NaN metric do not compare equal, because NaN is not
equal to itself: compare their to_json() forms instead.)

Time: this module stores and retrieves; it looks at no prices.
"""

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.agents.types import OK, STATUSES, Clock, ModelCall
from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.scoring import Score

LOG_VERSION = 1
LOG_FILE = "attempts.jsonl"

RUN = "run"
ATTEMPT = "attempt"
RESUME = "resume"


class LogError(Exception):
    """An attempt log cannot be used."""


class LogMismatchError(LogError):
    """The file holds a different run from the one being started."""


class LogCorruptError(LogError):
    """The file is not a well-formed attempt log."""


@dataclass(frozen=True)
class RunHeader:
    """What a run is. Fixed before the first attempt; identifies the run.

    run_id                  name of the run (the directory it is stored in)
    kind                    "exploratory" or "final" (PLAN.md section 8.3)
    system                  "random", "llm" or "llm_reflect"
    seed                    the run's seed
    n_attempts              the budget: the run ends after this many attempts
    dataset_version         the snapshot the run uses, with its two hashes
    panel_days, n_assets    shape of the panel the evaluator holds
    research_start/_end     rows scored: [research_start, research_end)
    commission_bps, slippage_bps   the cost model
    eligibility             the eligibility rule the attempts are checked against
    dsl_version             version of the strategy language
    proposer                the proposer's own settings (sampler version; or model
                            name, digest, temperature, prompt version, ...)
    code_version            phantom_alpha.__version__
    git_commit              commit of the code, "-dirty" appended if the code
                            had uncommitted changes; None if unknown
    environment             what the code ran on: the versions of Python and
                            numpy and the platform, as texts. None if it was
                            not recorded (the demo, whose files must be the
                            same on every machine; logs written before the
                            field existed)
    """

    run_id: str
    kind: str
    system: str
    seed: int
    n_attempts: int
    dataset_version: str
    dataset_content_sha256: str
    dataset_file_sha256: str
    panel_days: int
    n_assets: int
    research_start: int
    research_end: int
    commission_bps: float
    slippage_bps: float
    eligibility: EligibilityRule
    dsl_version: str
    proposer: Mapping[str, object]
    code_version: str
    git_commit: str | None
    # A field with a default comes last. None is not written to the file, so
    # a header without it has the form, and the hash, it always had.
    environment: Mapping[str, str] | None = None

    def to_json(self) -> JsonObject:
        """The header as a JSON-compatible dict, without any clock reading.

        `environment` appears only when it was recorded.
        """
        # asdict turns the dataclass, and the rule nested in it, into plain
        # dicts, in the order the fields are declared.
        obj = asdict(self)
        obj["proposer"] = dict(self.proposer)
        if self.environment is None:
            del obj["environment"]
        else:
            obj["environment"] = {str(k): str(v) for k, v in self.environment.items()}
        # One spelling per number: 5 and 5.0 must not give two config hashes.
        obj["commission_bps"] = float(self.commission_bps)
        obj["slippage_bps"] = float(self.slippage_bps)
        for name in ("max_drawdown", "max_turnover", "min_exposure"):
            obj["eligibility"][name] = float(obj["eligibility"][name])
        return obj

    def config_hash(self) -> str:
        """SHA-256 of to_json() written as compact JSON with sorted keys."""
        text = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "RunHeader":
        """The inverse of to_json. Raises LogCorruptError if a field is missing."""
        try:
            return RunHeader(
                run_id=str(obj["run_id"]),
                kind=str(obj["kind"]),
                system=str(obj["system"]),
                seed=int(obj["seed"]),
                n_attempts=int(obj["n_attempts"]),
                dataset_version=str(obj["dataset_version"]),
                dataset_content_sha256=str(obj["dataset_content_sha256"]),
                dataset_file_sha256=str(obj["dataset_file_sha256"]),
                panel_days=int(obj["panel_days"]),
                n_assets=int(obj["n_assets"]),
                research_start=int(obj["research_start"]),
                research_end=int(obj["research_end"]),
                commission_bps=float(obj["commission_bps"]),
                slippage_bps=float(obj["slippage_bps"]),
                eligibility=EligibilityRule(
                    version=str(obj["eligibility"]["version"]),
                    max_drawdown=float(obj["eligibility"]["max_drawdown"]),
                    max_turnover=float(obj["eligibility"]["max_turnover"]),
                    min_exposure=float(obj["eligibility"]["min_exposure"]),
                ),
                dsl_version=str(obj["dsl_version"]),
                proposer=dict(obj["proposer"]),
                code_version=str(obj["code_version"]),
                git_commit=None if obj["git_commit"] is None else str(obj["git_commit"]),
                environment=None
                if obj.get("environment") is None
                else {str(k): str(v) for k, v in obj["environment"].items()},
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise LogCorruptError(f"not a run header: {error!r}") from error


@dataclass(frozen=True)
class Timing:
    """The clock readings of one attempt, in seconds.

    utc         when the attempt was finished
    elapsed_s   running time of the run up to that moment. Time during which
                an interrupted run was not running is not counted.
    propose_s   time spent in the proposer (for an LLM system, its model calls)
    evaluate_s  time spent validating, interpreting and backtesting
    """

    utc: str
    elapsed_s: float
    propose_s: float
    evaluate_s: float


@dataclass(frozen=True)
class AttemptRecord:
    """One attempt, as stored. Field meanings: PLAN.md section 8.4.

    `proposed` is the candidate exactly as the proposer gave it. `metrics` are
    research-period metrics; no other period's numbers are ever written here.
    """

    attempt: int
    status: str
    errors: tuple[str, ...]
    proposed: object
    canonical: JsonObject | None
    canonical_hash: str | None
    behaviour_hash: str | None
    duplicate_of: int | None
    metrics: Score | None
    ineligible: tuple[str, ...]
    notes: str | None
    calls: tuple[ModelCall, ...]
    timing: Timing

    @property
    def eligible(self) -> bool:
        """True for an evaluated strategy that breaks no eligibility limit."""
        return self.status == OK and self.metrics is not None and not self.ineligible

    def to_json(self) -> JsonObject:
        """The record as a JSON-compatible dict. NaN metrics become None."""
        metrics = None
        if self.metrics is not None:
            metrics = {
                name: (value if math.isfinite(value) else None)
                for name, value in self.metrics.as_dict().items()
            }
        # The keys are written in this order: what happened first, how long it took last.
        return {
            "record": ATTEMPT,
            "attempt": self.attempt,
            "status": self.status,
            "errors": list(self.errors),
            "proposed": self.proposed,
            "canonical": self.canonical,
            "canonical_hash": self.canonical_hash,
            "behaviour_hash": self.behaviour_hash,
            "duplicate_of": self.duplicate_of,
            "metrics": metrics,
            "eligible": self.eligible,
            "ineligible": list(self.ineligible),
            "notes": self.notes,
            "calls": [
                {
                    "purpose": call.purpose,
                    "prompt_sha256": call.prompt_sha256,
                    "seed": call.seed,
                    "tries": call.tries,
                    "prompt_tokens": call.prompt_tokens,
                    "output_tokens": call.output_tokens,
                    "reply": call.reply,
                    "error": call.error,
                    "timing": dict(call.timing),
                }
                for call in self.calls
            ],
            "timing": asdict(self.timing),
        }

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "AttemptRecord":
        """The inverse of to_json. Raises LogCorruptError on a malformed record."""
        try:
            metrics = None
            if obj["metrics"] is not None:
                # ** passes the dict's entries as named arguments: Score(cagr=..., ...).
                metrics = Score(
                    **{
                        name: (math.nan if value is None else float(value))
                        for name, value in obj["metrics"].items()
                    }
                )
            calls = tuple(
                ModelCall(
                    purpose=str(call["purpose"]),
                    prompt_sha256=str(call["prompt_sha256"]),
                    seed=int(call["seed"]),
                    tries=int(call["tries"]),
                    prompt_tokens=call["prompt_tokens"],
                    output_tokens=call["output_tokens"],
                    reply=call["reply"],
                    error=call["error"],
                    timing=dict(call["timing"]),
                )
                for call in obj["calls"]
            )
            timing = obj["timing"]
            return AttemptRecord(
                attempt=int(obj["attempt"]),
                status=str(obj["status"]),
                errors=tuple(str(message) for message in obj["errors"]),
                proposed=obj["proposed"],
                canonical=obj["canonical"],
                canonical_hash=obj["canonical_hash"],
                behaviour_hash=obj["behaviour_hash"],
                duplicate_of=obj["duplicate_of"],
                metrics=metrics,
                ineligible=tuple(str(reason) for reason in obj["ineligible"]),
                notes=obj["notes"],
                calls=calls,
                timing=Timing(
                    utc=str(timing["utc"]),
                    elapsed_s=float(timing["elapsed_s"]),
                    propose_s=float(timing["propose_s"]),
                    evaluate_s=float(timing["evaluate_s"]),
                ),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise LogCorruptError(f"not an attempt record: {error!r}") from error


def without_timing(value: object) -> object:
    """A copy of a parsed JSON value with every "timing" key removed, at any depth.

    What is left of a log line is the part that must be identical between two
    runs with the same settings.
    """
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items() if key != "timing"}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def is_json_value(value: object) -> bool:
    """True if `value` can be written as strict JSON (no NaN, no infinity, no other types)."""
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _parse(path: Path) -> tuple[RunHeader, list[AttemptRecord], int]:
    """Read a log file: its header, its complete attempt lines, and the number
    of bytes up to the end of the last complete line. Changes nothing."""
    try:
        data = path.read_bytes()
    except FileNotFoundError as error:
        raise LogCorruptError(f"no attempt log at {path}") from error
    complete_bytes = data.rfind(b"\n") + 1  # 0 when the file holds no newline at all
    try:
        text = data[:complete_bytes].decode("utf-8")
    except UnicodeDecodeError as error:
        raise LogCorruptError(f"{path} is not UTF-8 text") from error
    # split, not splitlines: only "\n" ends a line here. The piece after the
    # last "\n" is empty and is dropped.
    lines = text.split("\n")[:-1]
    if not lines:
        raise LogCorruptError(f"{path} does not start with a complete header line")

    header: RunHeader | None = None
    records: list[AttemptRecord] = []
    for number, line in enumerate(lines, start=1):  # line numbers as an editor shows them
        where = f"{path}, line {number}"
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as error:
            raise LogCorruptError(f"{where}: not valid JSON") from error
        if not isinstance(obj, dict):
            raise LogCorruptError(f"{where}: not a JSON object")
        kind = obj.get("record")

        if number == 1:
            if kind != RUN:
                raise LogCorruptError(f"{where}: an attempt log starts with a run record")
            if obj.get("log_version") != LOG_VERSION:
                raise LogCorruptError(
                    f"{where}: log version {obj.get('log_version')!r}, this code reads "
                    f"version {LOG_VERSION}"
                )
            header = RunHeader.from_json(obj)
            if obj.get("config_hash") != header.config_hash():
                raise LogCorruptError(
                    f"{where}: the stored config hash does not match the header; "
                    "the header was changed after the run started"
                )
        elif kind == ATTEMPT:
            assert header is not None
            record = AttemptRecord.from_json(obj)
            expected = len(records) + 1
            if record.attempt != expected:
                raise LogCorruptError(
                    f"{where}: expected attempt {expected}, found attempt {record.attempt}"
                )
            if record.attempt > header.n_attempts:
                raise LogCorruptError(
                    f"{where}: attempt {record.attempt} is beyond the budget of "
                    f"{header.n_attempts} attempts"
                )
            if record.status not in STATUSES:
                raise LogCorruptError(f"{where}: unknown status {record.status!r}")
            records.append(record)
        elif kind != RESUME:
            raise LogCorruptError(f"{where}: unknown record type {kind!r}")

    assert header is not None
    return header, records, complete_bytes


class AttemptLog:
    """An attempt log open for appending. Create one with open_log().

    header    the run's header
    records   the attempts in the file so far, in order (a tuple: read-only)
    resumed   True if the file already existed and held this run
    """

    def __init__(
        self,
        path: Path,
        header: RunHeader,
        records: list[AttemptRecord],
        resumed: bool,
        handle: IO[str],
    ) -> None:
        self.path = path
        self.header = header
        self._records = records
        self._resumed = resumed
        self._handle = handle

    @property
    def records(self) -> tuple[AttemptRecord, ...]:
        return tuple(self._records)

    @property
    def resumed(self) -> bool:
        return self._resumed

    def _write(self, obj: JsonObject) -> None:
        """One JSON object as one line, on the disk before this method returns."""
        try:
            line = json.dumps(obj, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as error:
            raise ValueError(f"the record cannot be written as strict JSON: {error}") from error
        self._handle.write(line + "\n")
        # flush hands the text to the operating system; fsync makes the
        # operating system hand it to the disk. After both, the line survives
        # the process being killed and the machine losing power.
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def append(self, record: AttemptRecord) -> None:
        """Write one attempt as a line and push it to the disk.

        Raises ValueError unless the record is the next attempt of this run
        (number len(records) + 1, at most header.n_attempts, a known status)
        and can be written as strict JSON.
        """
        expected = len(self._records) + 1
        if record.attempt != expected:
            raise ValueError(
                f"the next line must be attempt {expected}, got attempt {record.attempt}"
            )
        if record.attempt > self.header.n_attempts:
            raise ValueError(
                f"attempt {record.attempt} is beyond the budget of "
                f"{self.header.n_attempts} attempts"
            )
        if record.status not in STATUSES:
            raise ValueError(f"unknown status {record.status!r}")
        self._write(record.to_json())
        self._records.append(record)

    def close(self) -> None:
        self._handle.close()

    # __enter__ and __exit__ make the object usable in a `with` statement,
    # Python's try-with-resources: the file is closed when the block ends,
    # also when it ends with an exception.
    def __enter__(self) -> "AttemptLog":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _open_for_appending(path: Path) -> IO[str]:
    # "a" = append: every write goes to the end of the file, whatever else
    # happens. newline="\n" stops Python translating line ends on Windows.
    return path.open("a", encoding="utf-8", newline="\n")


def open_log(path: Path, header: RunHeader, clock: Clock) -> AttemptLog:
    """Start the log of a new run, or reopen the log of an interrupted one.

    - No file (or an empty one): it is created and the header line written.
    - A file holding this same run: its attempts are read back. If the run is
      not complete, an unfinished last line is cut off and a "resume" line is
      appended. A complete run is opened without changing the file.
    - A file holding another run (any header field differs): LogMismatchError.
    - Anything else: LogCorruptError.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        log = AttemptLog(path, header, [], False, _open_for_appending(path))
        log._write(
            {
                "record": RUN,
                "log_version": LOG_VERSION,
                **header.to_json(),  # ** copies the entries of that dict into this one
                "config_hash": header.config_hash(),
                "timing": {"started_utc": clock.utc_now()},
            }
        )
        return log

    stored, records, complete_bytes = _parse(path)
    wanted, found = header.to_json(), stored.to_json()
    # Every field of either header: one that only one of them has (the
    # environment, when it was not recorded) differs too.
    names = [*wanted, *(name for name in found if name not in wanted)]
    differing = [name for name in names if wanted.get(name) != found.get(name)]
    if differing:
        details = "; ".join(
            f"{name}: file {found.get(name)!r}, now {wanted.get(name)!r}" for name in differing
        )
        raise LogMismatchError(
            f"{path} holds a different run ({details}). A run is not changed after it "
            "has started: use another directory for the new run."
        )

    if len(records) < header.n_attempts:
        if path.stat().st_size > complete_bytes:
            # The process died while writing the last line. Cut the fragment
            # off; the attempt it belonged to will be made again.
            with path.open("r+b") as raw:
                raw.truncate(complete_bytes)
        log = AttemptLog(path, header, records, True, _open_for_appending(path))
        log._write(
            {"record": RESUME, "attempts_done": len(records), "timing": {"utc": clock.utc_now()}}
        )
        return log
    return AttemptLog(path, header, records, True, _open_for_appending(path))


def read_log(path: Path) -> tuple[RunHeader, list[AttemptRecord]]:
    """Read a log without changing it: the header and the complete attempt lines.

    An unfinished last line is ignored. Raises LogCorruptError for a file that
    is not a well-formed log.
    """
    header, records, _complete_bytes = _parse(path)
    return header, records
