"""The holdout ledger: one line for every time a holdout was evaluated.

    {"record": "holdout", "freeze_sha256": ..., "run_id": ..., "kind": ...,
     "evaluated": [...], "results_sha256": ..., "timing": {"utc": ...}}

A holdout can only be trusted if it was looked at once. This file does not
make a second look impossible; it makes it public. The ledger of the final
runs (results/holdout_ledger.jsonl) is committed, so the number of lines is
the number of times a protected holdout has been evaluated, and each line
says under which freeze (PLAN.md section 8.1).

The file is only ever appended to. Evaluating the holdout of a freeze that
already has a line is not a new look: the stored result is returned
(bench/protocol.py).
"""

import json
import os
from pathlib import Path
from typing import Any

HOLDOUT_RECORD = "holdout"


class LedgerError(Exception):
    """The ledger file is not a well-formed ledger."""


def read_ledger(path: Path) -> list[dict[str, Any]]:
    """Every entry, oldest first; [] if the file does not exist."""
    if not path.exists():
        return []
    entries = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            entry = json.loads(line)
        except ValueError as error:
            raise LedgerError(f"{path}, line {number}: not valid JSON") from error
        if not isinstance(entry, dict) or not isinstance(entry.get("freeze_sha256"), str):
            raise LedgerError(f"{path}, line {number}: not a ledger entry")
        entries.append(entry)
    return entries


def find_entry(path: Path, freeze_sha256: str) -> dict[str, Any] | None:
    """The entry of a freeze, or None if its holdout was never evaluated."""
    for entry in read_ledger(path):
        if entry["freeze_sha256"] == freeze_sha256:
            return entry
    return None


def append_entry(path: Path, entry: dict[str, Any]) -> None:
    """Append one entry and push it to the disk. Refuses a second entry for a freeze."""
    if find_entry(path, entry["freeze_sha256"]) is not None:
        raise LedgerError(f"{path} already has an entry for freeze {entry['freeze_sha256']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # "a" = append: the line goes to the end of the file, whatever it holds.
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())  # ask the operating system to write it to the disk now
