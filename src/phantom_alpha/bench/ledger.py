"""The ledger: one line for every time protected data was opened or looked at.

Three kinds of line, each a JSON object with a "record" field:

    research    a FINAL run began the research of a part on protected data
                (real data, the final control markets). Says which run, which
                part, which data, under which configuration and code.
    validation  validation.json of a freeze was written: validation numbers
                now exist. Carries the hash of that file.
    holdout     the holdout of a freeze was evaluated. Carries what was
                evaluated and the hash of holdout.json.

    {"record": "research", "run_id": ..., "kind": "final", "part": ...,
     "datasets": [...], "config_sha256": ..., "git_commit": ..., "timing": {"utc": ...}}
    {"record": "validation", "freeze_sha256": ..., "run_id": ..., "kind": ...,
     "results_sha256": ..., "timing": {"utc": ...}}
    {"record": "holdout", "freeze_sha256": ..., "run_id": ..., "kind": ...,
     "evaluated": [...], "results_sha256": ..., "timing": {"utc": ...}}

A holdout can only be trusted if it was looked at once, and a search only if
it was not repeated until it pleased. This file does not make a second look or
a second search impossible; it makes them public. The ledger of the final
runs (results/holdout_ledger.jsonl) is committed. The number of its "holdout"
lines is the number of times a protected holdout has been evaluated, each
under a named freeze (PLAN.md section 8.1). A search that was started and
abandoned, or a validation that was looked at and not followed by a holdout,
is a line with nothing after it (D-82).

The file is only ever appended to. A freeze has at most one validation line
and one holdout line: evaluating it again is not a new look, the stored
result is returned (bench/protocol.py).
"""

import json
import os
from pathlib import Path
from typing import Any

RESEARCH_RECORD = "research"
VALIDATION_RECORD = "validation"
HOLDOUT_RECORD = "holdout"
# What each kind of line is a record of: the field that must be there.
_SUBJECT = {
    RESEARCH_RECORD: "config_sha256",
    VALIDATION_RECORD: "freeze_sha256",
    HOLDOUT_RECORD: "freeze_sha256",
}
# The kinds of which a freeze has one line only.
_ONCE_PER_FREEZE = (VALIDATION_RECORD, HOLDOUT_RECORD)


class LedgerError(Exception):
    """The ledger file is not a well-formed ledger."""


def _is_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    subject = _SUBJECT.get(entry.get("record", ""))
    return subject is not None and isinstance(entry.get(subject), str)


def read_ledger(path: Path, record: str | None = None) -> list[dict[str, Any]]:
    """Every entry, oldest first; [] if the file does not exist.

    With `record` (one of the three kinds) only the entries of that kind.
    """
    if not path.exists():
        return []
    entries = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            entry = json.loads(line)
        except ValueError as error:
            raise LedgerError(f"{path}, line {number}: not valid JSON") from error
        if not _is_entry(entry):
            raise LedgerError(f"{path}, line {number}: not a ledger entry")
        if record is None or entry["record"] == record:
            entries.append(entry)
    return entries


def find_entry(
    path: Path, freeze_sha256: str, record: str = HOLDOUT_RECORD
) -> dict[str, Any] | None:
    """The line of a freeze: its holdout line, or with `record` its validation line.

    None if there is none: that holdout was never evaluated (that validation
    was never written).
    """
    if record not in _ONCE_PER_FREEZE:
        raise ValueError(f"a freeze has a line of the kinds {_ONCE_PER_FREEZE}, not {record!r}")
    for entry in read_ledger(path, record):
        if entry["freeze_sha256"] == freeze_sha256:
            return entry
    return None


def append_entry(path: Path, entry: dict[str, Any]) -> None:
    """Append one entry and push it to the disk.

    LedgerError if the entry is not one of the three kinds with the field
    that kind needs, or if it would be the second validation line or the
    second holdout line of a freeze.
    """
    if not _is_entry(entry):
        raise LedgerError(f"not a ledger entry: {entry!r}")
    record = entry["record"]
    if record in _ONCE_PER_FREEZE and find_entry(path, entry["freeze_sha256"], record) is not None:
        raise LedgerError(
            f"{path} already has an entry for freeze {entry['freeze_sha256']}: its {record} line"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    # "a" = append: the line goes to the end of the file, whatever it holds.
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())  # ask the operating system to write it to the disk now
