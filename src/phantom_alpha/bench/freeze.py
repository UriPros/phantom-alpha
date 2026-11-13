"""The freeze: fix everything that could still be changed, before validation.

After the research stage and before any validation number exists, one file,
freeze_manifest.json, records what the experiment is (PLAN.md section 8.1):

    the benchmark configuration and its hash,
    the selection rule with every limit,
    the version of the language, of the sampler and of the prompts,
    the code (version and git commit),
    and for every run: its dataset, the hash of its header (which holds the
    model, its digest, the full system prompt and the settings), the hash of
    its attempt log, and the canonical hash of every candidate strategy.

The SHA-256 of that content is the freeze hash. It identifies the experiment:
the validation and holdout results name it, and the holdout ledger has one
line per freeze hash. Changing any frozen input gives another hash, that is,
another experiment and another line in the ledger.

The later stages recompute the manifest from what is on the disk and refuse
to run if it no longer matches the stored one.
"""

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phantom_alpha.agents.prompts import PROMPT_VERSION
from phantom_alpha.agents.types import Clock
from phantom_alpha.bench.config import BenchmarkConfig
from phantom_alpha.bench.selection import SelectionRule
from phantom_alpha.dsl.sample import SAMPLER_VERSION
from phantom_alpha.dsl.spec import DSL_VERSION

FREEZE_FILE = "freeze_manifest.json"
FREEZE_VERSION = 1
HASH_KEY = "freeze_sha256"
TIMING_KEY = "timing"


class FreezeError(Exception):
    """A freeze manifest cannot be used."""


@dataclass(frozen=True)
class FrozenRun:
    """One research run as the freeze records it.

    header_sha256   the config hash of the run's header (agents/log.py)
    log_sha256      SHA-256 of the attempt log file, byte for byte
    candidates      the canonical hash of each attempt's strategy, in order;
                    None where the attempt had no valid strategy
    """

    part: str
    system: str
    seed: int
    dataset_version: str
    dataset_content_sha256: str
    header_sha256: str
    log_sha256: str
    candidates: tuple[str | None, ...]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_atomically(path: Path, text: str) -> None:
    """Write a file so that it is either complete or not there at all."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)  # renaming is one step for the file system


def build_manifest(
    *,  # everything after the star must be passed by name
    run_id: str,
    kind: str,
    config: BenchmarkConfig,
    rule: SelectionRule,
    runs: Sequence[FrozenRun],
    code_version: str,
    git_commit: str | None,
) -> dict[str, Any]:
    """The frozen content, without its hash and without a timestamp."""
    limits = rule.eligibility
    return {
        "freeze_version": FREEZE_VERSION,
        "run_id": run_id,
        "kind": kind,
        "config": config.to_json(),
        "config_sha256": config.sha256(),
        "selection_rule": {
            "version": rule.version,
            "shortlist_size": rule.shortlist_size,
            "eligibility_version": limits.version,
            "max_drawdown": float(limits.max_drawdown),
            "max_turnover": float(limits.max_turnover),
            "min_exposure": float(limits.min_exposure),
        },
        "dsl_version": DSL_VERSION,
        "sampler_version": SAMPLER_VERSION,
        "prompt_version": PROMPT_VERSION,
        "code_version": code_version,
        "git_commit": git_commit,
        "runs": [
            {
                "part": run.part,
                "system": run.system,
                "seed": run.seed,
                "dataset_version": run.dataset_version,
                "dataset_content_sha256": run.dataset_content_sha256,
                "header_sha256": run.header_sha256,
                "log_sha256": run.log_sha256,
                "candidates": list(run.candidates),
            }
            for run in runs
        ],
    }


def manifest_hash(manifest: dict[str, Any]) -> str:
    """The freeze hash: SHA-256 of the manifest without its own hash and its timestamp."""
    content = {key: manifest[key] for key in manifest if key not in (HASH_KEY, TIMING_KEY)}
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_manifest(path: Path, manifest: dict[str, Any], clock: Clock) -> dict[str, Any]:
    """Store a manifest with its hash and the time of the freeze; returns what was stored."""
    stored = dict(manifest)
    stored[HASH_KEY] = manifest_hash(manifest)
    stored[TIMING_KEY] = {"frozen_utc": clock.utc_now()}
    write_atomically(path, json.dumps(stored, indent=1) + "\n")
    return stored


def read_manifest(path: Path) -> dict[str, Any]:
    """Read a stored manifest. FreezeError if it is damaged or was edited."""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise FreezeError(f"{path} cannot be read as a freeze manifest: {error}") from error
    if not isinstance(stored, dict) or HASH_KEY not in stored:
        raise FreezeError(f"{path} is not a freeze manifest")
    if stored[HASH_KEY] != manifest_hash(stored):
        raise FreezeError(f"{path} does not match its own hash: it was changed after the freeze")
    return stored
