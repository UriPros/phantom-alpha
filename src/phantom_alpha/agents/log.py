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

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.agents.types import Clock, ModelCall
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
    git_commit              commit of the code, "-dirty" appended if the working
                            tree had uncommitted changes; None if unknown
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

    def to_json(self) -> JsonObject:
        """The header as a JSON-compatible dict, without any clock reading."""
        raise NotImplementedError

    def config_hash(self) -> str:
        """SHA-256 of to_json() written as compact JSON with sorted keys."""
        raise NotImplementedError

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "RunHeader":
        """The inverse of to_json. Raises LogCorruptError if a field is missing."""
        raise NotImplementedError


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
        raise NotImplementedError

    def to_json(self) -> JsonObject:
        """The record as a JSON-compatible dict. NaN metrics become None."""
        raise NotImplementedError

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "AttemptRecord":
        """The inverse of to_json. Raises LogCorruptError on a malformed record."""
        raise NotImplementedError


def without_timing(value: object) -> object:
    """A copy of a parsed JSON value with every "timing" key removed, at any depth.

    What is left of a log line is the part that must be identical between two
    runs with the same settings.
    """
    raise NotImplementedError


def is_json_value(value: object) -> bool:
    """True if `value` can be written as strict JSON (no NaN, no infinity, no other types)."""
    raise NotImplementedError


class AttemptLog:
    """An attempt log open for appending. Create one with open_log().

    header    the run's header
    records   the attempts in the file so far, in order (a tuple: read-only)
    resumed   True if the file already existed and held this run
    """

    path: Path
    header: RunHeader

    @property
    def records(self) -> tuple[AttemptRecord, ...]:
        raise NotImplementedError

    @property
    def resumed(self) -> bool:
        raise NotImplementedError

    def append(self, record: AttemptRecord) -> None:
        """Write one attempt as a line and push it to the disk.

        Raises ValueError unless the record is the next attempt of this run
        (number len(records) + 1, at most header.n_attempts, a known status)
        and can be written as strict JSON.
        """
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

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


def open_log(path: Path, header: RunHeader, clock: Clock) -> AttemptLog:
    """Start the log of a new run, or reopen the log of an interrupted one.

    - No file (or an empty one): it is created and the header line written.
    - A file holding this same run: its attempts are read back. If the run is
      not complete, an unfinished last line is cut off and a "resume" line is
      appended. A complete run is opened without changing the file.
    - A file holding another run (any header field differs): LogMismatchError.
    - Anything else: LogCorruptError.
    """
    raise NotImplementedError


def read_log(path: Path) -> tuple[RunHeader, list[AttemptRecord]]:
    """Read a log without changing it: the header and the complete attempt lines.

    An unfinished last line is ignored. Raises LogCorruptError for a file that
    is not a well-formed log.
    """
    raise NotImplementedError
