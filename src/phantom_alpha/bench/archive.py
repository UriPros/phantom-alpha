"""Archive the part of a benchmark run that cannot be made again (D-83).

runs/ is not in git: the logs of the long random runs alone are hundreds of
megabytes. But two things in it exist once and nowhere else:

    what the model answered   the same request does not give the same reply
                              on another day or another machine;
    how long everything took  the time-matched analysis cuts the long random
                              run at running times, and a clock reading is
                              never the same twice.

Everything else can be computed again from the seeds, the data and the code.
`archive` copies what cannot, small enough to commit, into a directory under
results/:

    archive.json              the index: the freeze hash, the freeze manifest
                              without its lists of candidates (each replaced
                              by its length and its SHA-256), and the SHA-256
                              of every archived log
    logs/<part>/<system>/seed-<n>.jsonl.gz
                              the attempt log, byte for byte, of every run
                              with the common budget: the LLM systems (their
                              prompts' hashes, raw replies, notes, timings)
                              and random search (small, and it makes the
                              whole equal-budget comparison checkable from
                              this directory alone)
    long_run_timing.json.gz   for every long random run: the running time at
                              the end of each attempt, which is all the cut
                              needs. Stored as whole microseconds, each as the
                              increase over the attempt before (small numbers
                              compress well).

What someone can check with it, without runs/:
    - a decompressed log has the SHA-256 the freeze recorded for it;
    - the selection of every equal-budget run, from its log;
    - a long random run made again from its seed has the candidates whose
      SHA-256 is in the index, and the archived times give the same cut.

Nothing here is computed from a price, and nothing is new: every number is
copied from a frozen file. The archive is refused for a run that is not
frozen, and for a log that is not the one that was frozen.
"""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from phantom_alpha.agents.log import LOG_FILE, read_log
from phantom_alpha.bench.config import SYSTEM_RANDOM_LONG
from phantom_alpha.bench.freeze import FREEZE_FILE, read_manifest, write_atomically
from phantom_alpha.bench.protocol import ProtocolError

ARCHIVE_VERSION = 1
INDEX_FILE = "archive.json"
TIMING_FILE = "long_run_timing.json.gz"
LOGS_DIRECTORY = "logs"
MICROSECONDS = 1_000_000  # running times are stored to the microsecond (agents/loop.py)


def to_steps(elapsed_s: list[float]) -> list[int]:
    """Running times in seconds as whole microseconds, each minus the one before.

        [0.5, 0.75, 0.75, 2.0] -> [500000, 250000, 0, 1250000]

    The first step is the first time itself. The log holds its times rounded
    to the microsecond, so nothing is lost: `from_steps` gives them back.
    """
    steps = []
    previous = 0
    for value in elapsed_s:
        micro = round(value * MICROSECONDS)
        steps.append(micro - previous)
        previous = micro
    return steps


def from_steps(steps: list[int]) -> list[float]:
    """The inverse of to_steps: the running time at the end of each attempt, in seconds."""
    times = []
    total = 0
    for step in steps:
        total += step
        times.append(total / MICROSECONDS)
    return times


def _compressed(data: bytes) -> bytes:
    # mtime=0 leaves the time out of the gzip header, so the same bytes
    # always compress to the same file.
    return gzip.compress(data, compresslevel=9, mtime=0)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def build_archive(directory: Path) -> dict[str, bytes]:
    """The files of the archive of the run in `directory`: relative path -> content.

    Reads the freeze manifest and the attempt logs, and writes nothing.
    ProtocolError if the run is not frozen or a log is not the frozen one.
    """
    manifest_path = directory / FREEZE_FILE
    if not manifest_path.exists():
        raise ProtocolError(
            f"{directory} is not frozen: only a frozen run is archived, because only then "
            "is it known which logs are the run"
        )
    manifest = read_manifest(manifest_path)

    files: dict[str, bytes] = {}
    logs: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for run in manifest["runs"]:
        part, system, seed = run["part"], run["system"], run["seed"]
        path = directory / part / system / f"seed-{seed}" / LOG_FILE
        if not path.exists():
            raise ProtocolError(f"{path} does not exist: the run cannot be archived")
        data = path.read_bytes()
        if _digest(data) != run["log_sha256"]:
            raise ProtocolError(f"{path} is not the log that was frozen")
        # The manifest without the candidate lists (hundreds of thousands of
        # hashes for the long runs): their number and one hash of them all.
        summary = {key: value for key, value in run.items() if key != "candidates"}
        summary["n_candidates"] = len(run["candidates"])
        summary["candidates_sha256"] = _digest(_text(run["candidates"]).encode("utf-8"))
        runs.append(summary)

        if system == SYSTEM_RANDOM_LONG:
            _header, records = read_log(path)
            timing.append(
                {
                    "part": part,
                    "seed": seed,
                    "log_sha256": run["log_sha256"],
                    "attempts": len(records),
                    "elapsed_steps_us": to_steps([record.timing.elapsed_s for record in records]),
                }
            )
        else:
            name = f"{LOGS_DIRECTORY}/{part}/{system}/seed-{seed}.jsonl.gz"
            files[name] = _compressed(data)
            logs.append(
                {
                    "part": part,
                    "system": system,
                    "seed": seed,
                    "file": name,
                    "sha256": run["log_sha256"],
                }
            )

    if timing:
        content = {
            "what": "running time of each long random run at the end of each attempt",
            "unit": "microseconds; each value is the increase over the attempt before",
            "runs": timing,
        }
        files[TIMING_FILE] = _compressed((_text(content) + "\n").encode("utf-8"))

    index = {
        "archive_version": ARCHIVE_VERSION,
        "run_id": manifest["run_id"],
        "kind": manifest["kind"],
        "freeze_sha256": manifest["freeze_sha256"],
        # Everything the freeze hash covers, except the candidate lists.
        "freeze": {
            **{key: value for key, value in manifest.items() if key != "runs"},
            "runs": runs,
        },
        "logs": logs,
        "long_run_timing": {
            "file": TIMING_FILE if timing else None,
            "runs": len(timing),
            "attempts": sum(item["attempts"] for item in timing),
        },
    }
    files[INDEX_FILE] = (json.dumps(index, indent=1, sort_keys=True) + "\n").encode("utf-8")
    return files


def write_archive(directory: Path, out: Path) -> tuple[dict[str, int], bool]:
    """Archive the run in `directory` into `out`. Returns (file -> bytes, written).

    `written` is False if `out` already holds exactly this archive: nothing
    is touched then. ProtocolError if `out` holds anything else: an archive
    is never overwritten, and never mixed with other files.
    """
    files = build_archive(directory)
    sizes = {name: len(content) for name, content in files.items()}
    if out.exists() and any(out.iterdir()):
        present = {
            path.relative_to(out).as_posix(): path.read_bytes()
            for path in out.rglob("*")
            if path.is_file()
        }
        if present == files:
            return sizes, False
        raise ProtocolError(
            f"{out} already holds something else. An archive is not overwritten: "
            "name another directory, or remove this one yourself."
        )
    for name, content in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".gz"):
            path.write_bytes(content)
        else:
            write_atomically(path, content.decode("utf-8"))
    return sizes, True


def read_archived_log(out: Path, name: str) -> bytes:
    """An archived log, decompressed: the bytes of the attempts.jsonl that was frozen."""
    return gzip.decompress((out / name).read_bytes())


def read_archived_timing(out: Path) -> list[dict[str, Any]]:
    """The long runs of an archive, each with `elapsed_s`: the running time at
    the end of each attempt, as the attempt log held it."""
    content = json.loads(gzip.decompress((out / TIMING_FILE).read_bytes()).decode("utf-8"))
    runs: list[dict[str, Any]] = content["runs"]
    for run in runs:
        run["elapsed_s"] = from_steps(run["elapsed_steps_us"])
    return runs
