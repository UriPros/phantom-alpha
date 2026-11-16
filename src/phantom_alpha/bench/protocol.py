"""The four stages of the benchmark, in their fixed order (PLAN.md section 8).

    research    every system, every seed: one run of the research loop, on data
                cut at the end of the research period
    freeze      freeze_manifest.json: what the experiment is, and its hash
    validation  the frozen selection rule picks one strategy per run
    holdout     each selected strategy and each baseline, once; one line in
                the holdout ledger

The order is enforced by what is on the disk, not by the caller's discipline:

    research    refuses to run, or to continue, once the freeze exists;
    freeze      refuses until every run has used its whole budget;
    validation  refuses without a freeze, and if anything frozen has changed;
    holdout     refuses without the validation results of this very freeze.

So a validation number cannot exist while a research run can still make an
attempt, and nothing can be changed between seeing validation and evaluating
the holdout. Each stage can be run again: it then finds its own output and
returns it without computing anything.

What the ledger records (bench/ledger.py, D-82): a final run that begins the
research of a part on protected data; every validation.json that is written;
every holdout that is evaluated. The validation and holdout lines carry the
hash of their result file, and a result file is used only if it is the file
its line recorded.

Two more refusals (PLAN.md section 8.3):

    an EXPLORATORY run does not compute a validation or holdout number of
    protected data (real data, the final control realisations);
    a FINAL run does not start under a selection rule that is still
    provisional.

The time-matched random search (PLAN.md section 7.4, bench/timematch.py). If
the configuration asks for it, random search makes a second, long run per
seed and part ("random_long"). It goes through the same four stages: its log
is frozen with the others; the validation stage cuts it at the median running
time of each LLM system and applies the selection rule to each cut; the
holdout stage evaluates what was selected. It is a secondary analysis and is
stored apart from the systems, under "time_matched".

Files of a benchmark, under runs/<kind>/<name>/:

    <part>/<system>/seed-<seed>/attempts.jsonl   the research runs
    freeze_manifest.json
    validation.json
    holdout.json

The research loop reads and writes its own attempts.jsonl and nothing else.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phantom_alpha.agents.evaluator import ResearchEvaluator
from phantom_alpha.agents.log import LOG_FILE, AttemptRecord, RunHeader, open_log, read_log
from phantom_alpha.agents.loop import run_research
from phantom_alpha.agents.prompts import TaskFacts
from phantom_alpha.agents.types import OK, Clock
from phantom_alpha.bench.config import (
    LLM_SYSTEMS,
    SYSTEM_RANDOM_LONG,
    BenchmarkConfig,
    PartConfig,
)
from phantom_alpha.bench.datasets import HOLDOUT, PERIODS, RESEARCH, VALIDATION, Dataset, Datasets
from phantom_alpha.bench.datasets import period_rows as rows_of
from phantom_alpha.bench.evaluate import BASELINES, PeriodEvaluator, PeriodResult
from phantom_alpha.bench.freeze import (
    FREEZE_FILE,
    HASH_KEY,
    FrozenRun,
    build_manifest,
    file_sha256,
    manifest_hash,
    read_manifest,
    write_atomically,
    write_manifest,
)
from phantom_alpha.bench.ledger import (
    HOLDOUT_RECORD,
    RESEARCH_RECORD,
    VALIDATION_RECORD,
    append_entry,
    find_entry,
)
from phantom_alpha.bench.selection import PeriodScore, SelectionRule, select, shortlist
from phantom_alpha.bench.systems import LLMSettings, build_proposer
from phantom_alpha.bench.timematch import cut_at, median_seconds, run_seconds
from phantom_alpha.data.panel import truncate
from phantom_alpha.dsl.spec import DSL_VERSION
from phantom_alpha.engine.costs import CostModel
from phantom_alpha.engine.scoring import Score

EXPLORATORY = "exploratory"
FINAL = "final"
KINDS = (EXPLORATORY, FINAL)
VALIDATION_FILE = "validation.json"
HOLDOUT_FILE = "holdout.json"


class ProtocolError(Exception):
    """The protocol does not allow what was asked."""


class StageOrderError(ProtocolError):
    """A stage was asked for before the stage it depends on, or after one that closes it."""


class ProtectedDataError(ProtocolError):
    """An exploratory run asked for a validation or holdout number of protected data."""


class FreezeMismatchError(ProtocolError):
    """Something that was frozen is no longer what the freeze recorded."""


# What cli.py appends to the commit when the code has uncommitted changes.
DIRTY = "-dirty"


def committed(commit: str | None) -> bool:
    """True if `commit` names code that can be found again: a commit is known
    and the code had no uncommitted change."""
    return commit is not None and not commit.endswith(DIRTY)


def same_code(recorded: str | None, current: str | None) -> bool | None:
    """Whether the code at `current` is the code a run recorded as `recorded`.

    None   the run recorded no commit (the demo records none on purpose), so
           there is nothing to compare with;
    True   both are committed code and they are the same commit;
    False  anything else. "abc-dirty" twice is False: two sets of uncommitted
           changes have the same name and need not be the same code.
    """
    if recorded is None:
        return None
    return committed(recorded) and committed(current) and recorded == current


@dataclass(frozen=True)
class Benchmark:
    """One benchmark run: its settings and where it lives.

    directory     runs/<kind>/<name>/
    kind          EXPLORATORY or FINAL
    config        the benchmark configuration
    rule          the selection rule; its version must be the one the
                  configuration names
    source        where the data comes from
    clock         for the timestamps (only cli.py reads the real clock)
    code_version, git_commit   the code that runs the benchmark. A final run
                  needs a commit without uncommitted changes (`committed`)
    ledger        the holdout ledger this run writes to
    tickers       names the guard keeps out of every prompt, besides the
                  asset names of each panel
    environment   what the code runs on (versions of Python and numpy, the
                  platform), for the header of every run; None records none
    """

    directory: Path
    kind: str
    config: BenchmarkConfig
    rule: SelectionRule
    source: Datasets
    clock: Clock
    code_version: str
    git_commit: str | None
    ledger: Path
    tickers: tuple[str, ...] = ()
    environment: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ProtocolError(f"a run is one of {KINDS}, not {self.kind!r}")
        if self.config.selection_version != self.rule.version:
            raise ProtocolError(
                f"the configuration asks for selection rule {self.config.selection_version!r}; "
                f"this code implements {self.rule.version!r}"
            )
        if self.kind == FINAL and self.rule.provisional:
            raise ProtocolError(
                f"the selection rule {self.rule.version!r} is provisional: a final run needs "
                "the frozen rule (PLAN.md section 8.2)"
            )
        if self.kind == FINAL and not committed(self.git_commit):
            raise ProtocolError(
                f"a final run is made by committed code, and the code is at {self.git_commit!r}: "
                "commit every change to the source, the configurations and the lockfile first, "
                "so that the result can be traced to the code that produced it"
            )

    @property
    def costs(self) -> CostModel:
        return CostModel(
            commission_bps=self.config.commission_bps, slippage_bps=self.config.slippage_bps
        )

    def log_path(self, part: str, system: str, seed: int) -> Path:
        return self.directory / part / system / f"seed-{seed}" / LOG_FILE


@dataclass(frozen=True)
class RunKey:
    """Which research run: a part, the seed's position and value, a system."""

    part: PartConfig
    seed_index: int
    seed: int
    system: str


def expected_runs(config: BenchmarkConfig) -> list[RunKey]:
    """Every research run of a benchmark, part by part, seed by seed, system by system.

    The long random run of the time-matched analysis, if there is one, comes
    last for each seed.
    """
    return [
        RunKey(part, index, seed, system)
        for part in config.parts
        for index, seed in enumerate(config.seeds)
        for system in config.run_systems
    ]


def score_json(score: Score) -> dict[str, float | None]:
    """The eight metrics as JSON; an undefined one (NaN) becomes null."""
    return {
        name: (value if math.isfinite(value) else None) for name, value in score.as_dict().items()
    }


def bps_key(bps: float) -> str:
    """A cost in basis points as a JSON key: 5.0 -> "5", 2.5 -> "2.5"."""
    return f"{bps:g}"


# --- stage 1: research ---------------------------------------------------------------------------


def research_stage(
    bench: Benchmark, llm: LLMSettings | None, parts: Sequence[str] | None = None
) -> None:
    """Run, or continue, the research runs of the benchmark.

    `parts` limits the stage to the named parts (the real run and the control
    run take hours each and are run in separate sessions); None means all.
    A run that is complete is left alone, an interrupted one is continued from
    its log.

    Time: every run holds a panel cut at the end of the research period.
    """
    if (bench.directory / FREEZE_FILE).exists():
        raise StageOrderError(
            f"{bench.directory} is frozen: after the freeze no research run is made or "
            "continued. A new search is a new benchmark run, in another directory."
        )
    config = bench.config
    known = {part.name for part in config.parts}
    wanted = known if parts is None else set(parts)
    if wanted - known:
        raise ProtocolError(
            f"unknown parts {sorted(wanted - known)}; the parts are {sorted(known)}"
        )

    for part in config.parts:
        if part.name not in wanted:
            continue
        _record_research_start(bench, part)
        for index, seed in enumerate(config.seeds):
            dataset = bench.source.load(part, index, RESEARCH)
            research = dataset.splits.research
            # One evaluator for the systems of this seed: they are scored by
            # the same object on the same panel. It keeps no memory of a run
            # (the register of seen strategies belongs to the loop).
            evaluator = ResearchEvaluator(
                dataset.panel, research, bench.costs, bench.rule.eligibility
            )
            task = TaskFacts(
                n_assets=dataset.panel.n_assets,
                scored_days=research.n_days,
                warmup_days=research.start,
                n_attempts=config.n_attempts,
                cost_bps=config.total_bps,
                rule=bench.rule.eligibility,
            )
            names = (*bench.tickers, *dataset.panel.assets)
            for system in config.run_systems:
                proposer, settings = build_proposer(system, seed, task, names, llm)
                header = RunHeader(
                    run_id=f"{config.name}/{part.name}/{system}/seed-{seed}",
                    kind=bench.kind,
                    system=system,
                    seed=seed,
                    n_attempts=config.budget(system),
                    dataset_version=dataset.version,
                    dataset_content_sha256=dataset.content_sha256,
                    dataset_file_sha256=dataset.file_sha256,
                    panel_days=evaluator.n_days,
                    n_assets=evaluator.n_assets,
                    research_start=research.start,
                    research_end=research.end,
                    commission_bps=config.commission_bps,
                    slippage_bps=config.slippage_bps,
                    eligibility=bench.rule.eligibility,
                    dsl_version=DSL_VERSION,
                    proposer=settings,
                    code_version=bench.code_version,
                    git_commit=bench.git_commit,
                    environment=bench.environment,
                )
                path = bench.log_path(part.name, system, seed)
                # `with` closes the log when the block ends, also if the run is interrupted.
                with open_log(path, header, bench.clock) as log:
                    run_research(proposer, evaluator, log, bench.clock)


def _record_research_start(bench: Benchmark, part: PartConfig) -> None:
    """A final run that begins its research on protected data says so in the ledger.

    The line is written when the research of `part` starts from nothing: no
    attempt log of the part is on the disk yet. Continuing an interrupted
    research writes no line. Starting again after the run's directory was
    removed writes a second one, which is the point: a search on protected
    data that was abandoned and repeated is then visible (D-82). The line is
    written before the first log is created, so a search never exists
    without it.

    Nothing is written for an exploratory run, or for a part without
    protected data.
    """
    if bench.kind != FINAL:
        return
    config = bench.config
    if any(
        bench.log_path(part.name, system, seed).exists()
        for seed in config.seeds
        for system in config.run_systems
    ):
        return
    versions: list[str] = []
    for index in range(len(config.seeds)):
        dataset = bench.source.load(part, index, RESEARCH)
        if dataset.protected and dataset.version not in versions:
            versions.append(dataset.version)
    if not versions:
        return
    append_entry(
        bench.ledger,
        {
            "record": RESEARCH_RECORD,
            "run_id": config.name,
            "kind": bench.kind,
            "part": part.name,
            "datasets": versions,
            "config_sha256": config.sha256(),
            "code_version": bench.code_version,
            "git_commit": bench.git_commit,
            "timing": {"utc": bench.clock.utc_now()},
        },
    )


# --- stage 2: freeze -----------------------------------------------------------------------------


def _read_complete_run(bench: Benchmark, key: RunKey) -> tuple[RunHeader, list[AttemptRecord]]:
    """The log of a run that must be complete. StageOrderError if it is not."""
    path = bench.log_path(key.part.name, key.system, key.seed)
    if not path.exists():
        raise StageOrderError(f"research is not complete: {path} does not exist")
    header, records = read_log(path)
    if len(records) != header.n_attempts:
        raise StageOrderError(
            f"research is not complete: {path} holds {len(records)} of {header.n_attempts} attempts"
        )
    return header, records


def _current_manifest(bench: Benchmark, check_code: bool = False) -> dict[str, Any]:
    """The manifest of what is on the disk now.

    With `check_code` every run must also have been made by the code that is
    freezing it (same version, same commit). That is asked when the manifest
    is first written: a freeze names one commit, and it must be the commit
    that made every run it covers. Afterwards the stored manifest holds that
    commit, and a stage run by other code is refused by its hash.
    """
    config = bench.config
    runs = []
    for key in expected_runs(config):
        header, records = _read_complete_run(bench, key)
        described: dict[str, tuple[object, object]] = {
            "kind": (header.kind, bench.kind),
            "system": (header.system, key.system),
            "seed": (header.seed, key.seed),
            "n_attempts": (header.n_attempts, config.budget(key.system)),
            "eligibility": (header.eligibility, bench.rule.eligibility),
            "commission_bps": (header.commission_bps, config.commission_bps),
            "slippage_bps": (header.slippage_bps, config.slippage_bps),
        }
        if check_code:
            described["code_version"] = (header.code_version, bench.code_version)
            described["git_commit"] = (header.git_commit, bench.git_commit)
        wrong = [name for name, (found, wanted) in described.items() if found != wanted]
        if wrong:
            details = "; ".join(
                f"{name}: run {described[name][0]!r}, benchmark {described[name][1]!r}"
                for name in wrong
            )
            raise FreezeMismatchError(
                f"the run {header.run_id} was not made under this benchmark's settings or by "
                f"this code ({details})"
            )
        runs.append(
            FrozenRun(
                part=key.part.name,
                system=key.system,
                seed=key.seed,
                dataset_version=header.dataset_version,
                dataset_content_sha256=header.dataset_content_sha256,
                header_sha256=header.config_hash(),
                log_sha256=file_sha256(bench.log_path(key.part.name, key.system, key.seed)),
                candidates=tuple(record.canonical_hash for record in records),
            )
        )
    return build_manifest(
        run_id=config.name,
        kind=bench.kind,
        config=config,
        rule=bench.rule,
        runs=runs,
        code_version=bench.code_version,
        git_commit=bench.git_commit,
    )


def freeze_stage(bench: Benchmark) -> dict[str, Any]:
    """Write the freeze manifest, or confirm the one that exists. Returns it.

    StageOrderError while any research run is incomplete. FreezeMismatchError
    if a run was made by other code than the code that freezes it, or if a
    manifest exists and what is on the disk no longer matches it.
    """
    path = bench.directory / FREEZE_FILE
    current = _current_manifest(bench, check_code=not path.exists())
    if not path.exists():
        return write_manifest(path, current, bench.clock)
    return _matching(bench, path, current)


def _matching(bench: Benchmark, path: Path, current: dict[str, Any]) -> dict[str, Any]:
    stored = read_manifest(path)
    if stored[HASH_KEY] != manifest_hash(current):
        changed = sorted(
            key for key in current if key != "runs" and current[key] != stored.get(key)
        )
        runs = [
            f"{now['part']}/{now['system']}/seed-{now['seed']}"
            for now, then in zip(current["runs"], stored.get("runs", []), strict=False)
            if now != then
        ]
        raise FreezeMismatchError(
            f"{bench.directory} has changed since it was frozen (settings: {changed or 'none'}; "
            f"runs: {runs or 'none'}). Nothing changes after the freeze: a change is a new "
            "benchmark run."
        )
    return stored


def _frozen(bench: Benchmark, stage: str) -> dict[str, Any]:
    """The stored manifest, after checking that nothing frozen has changed."""
    path = bench.directory / FREEZE_FILE
    if not path.exists():
        raise StageOrderError(f"{stage} comes after the freeze, and {path} does not exist")
    return _matching(bench, path, _current_manifest(bench))


# --- what the later stages share -----------------------------------------------------------------


def protected_datasets(bench: Benchmark) -> list[tuple[str, str]]:
    """(part, dataset version) of every protected dataset of the benchmark, in order.

    Found without loading a row after the research period.
    """
    found = []
    for part in bench.config.parts:
        for index in range(len(bench.config.seeds)):
            dataset = bench.source.load(part, index, RESEARCH)
            if dataset.protected and (part.name, dataset.version) not in found:
                found.append((part.name, dataset.version))
    return found


def _refuse_protected(bench: Benchmark, stage: str) -> None:
    """An exploratory run may not go past research on protected data (PLAN.md 8.3)."""
    if bench.kind == FINAL:
        return
    for part, version in protected_datasets(bench):
        raise ProtectedDataError(
            f"{version} (part {part!r}) is protected: its {stage} numbers may only be "
            "computed by the final run. An exploratory run stops after research on this data."
        )


def _check_dataset(dataset: Dataset, header: RunHeader) -> None:
    if dataset.content_sha256 != header.dataset_content_sha256:
        raise FreezeMismatchError(
            f"the run {header.run_id} was made on data with content hash "
            f"{header.dataset_content_sha256}; the data now has {dataset.content_sha256}"
        )


def _period_evaluators(
    bench: Benchmark, dataset: Dataset, costs: CostModel
) -> dict[str, PeriodEvaluator]:
    """One evaluator per period the dataset contains, each on a panel cut at that period's end."""
    evaluators = {}
    for period in PERIODS[: PERIODS.index(dataset.upto) + 1]:
        rows = rows_of(dataset.splits, period)
        panel = truncate(dataset.panel, rows.end)
        evaluators[period] = PeriodEvaluator(panel, rows, costs, bench.rule.eligibility)
    return evaluators


def _period_json(result: PeriodScore) -> dict[str, Any]:
    return {
        "metrics": score_json(result.score),
        "eligible": result.eligible,
        "ineligible": list(result.ineligible),
    }


def _candidate_json(record: AttemptRecord, result: PeriodScore) -> dict[str, Any]:
    """One evaluated strategy: its research result from the log, its validation result."""
    assert record.metrics is not None
    return {
        "attempt": record.attempt,
        "canonical_hash": record.canonical_hash,
        "research": {
            "metrics": score_json(record.metrics),
            "eligible": record.eligible,
            "ineligible": list(record.ineligible),
        },
        "validation": _period_json(result),
    }


def _time_limits(bench: Benchmark, part: PartConfig) -> dict[str, float]:
    """For each LLM system of the benchmark: the median running time of its runs on `part`.

    These are the times the long random run is cut at. They come from the
    frozen attempt logs, so they cannot change after the freeze.
    """
    limits = {}
    for system in bench.config.systems:
        if system not in LLM_SYSTEMS:
            continue
        seconds = [
            run_seconds(_read_complete_run(bench, RunKey(part, index, seed, system))[1])
            for index, seed in enumerate(bench.config.seeds)
        ]
        limits[system] = median_seconds(seconds)
    return limits


def _recorded_validation(bench: Benchmark, manifest: dict[str, Any]) -> dict[str, Any]:
    """The stored validation results of this freeze, if they are the recorded ones.

    FreezeMismatchError if validation.json belongs to another freeze.
    ProtocolError if the ledger has no validation line for this freeze, or
    the file is not the one that line recorded: a selection that was edited
    after it was made must not decide what the holdout evaluates.
    """
    path = bench.directory / VALIDATION_FILE
    stored: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if stored.get(HASH_KEY) != manifest[HASH_KEY]:
        raise FreezeMismatchError(f"{path} belongs to another freeze")
    recorded = find_entry(bench.ledger, manifest[HASH_KEY], VALIDATION_RECORD)
    if recorded is None or recorded["results_sha256"] != file_sha256(path):
        raise ProtocolError(
            f"{path} is not the validation result recorded in the ledger {bench.ledger} "
            "(no line for this freeze, or the file was changed after it was written). "
            "Validation results are used only as they were recorded."
        )
    return stored


# --- stage 3: validation -------------------------------------------------------------------------


def validation_stage(bench: Benchmark) -> dict[str, Any]:
    """Apply the selection rule to every run. Returns the content of validation.json.

    For every run the shortlist is built from the research results in its log,
    every shortlisted strategy is scored on the validation period, and the
    rule selects one or none. Every other evaluated strategy of the run is
    scored on validation too, for the report (how research and validation
    results relate across all candidates, PLAN.md section 8.5); those numbers
    take no part in the selection.

    The long random run is treated differently in one respect: it is cut at
    the running time of each LLM system first, the rule is applied to each
    cut, and only the shortlisted strategies are scored on validation (a long
    run has thousands of candidates, and the comparison of research and
    validation results is reported for the systems with the common budget).

    The ledger gets one line for the validation results of a freeze, with
    the hash of validation.json, before the file is written. Stored results
    are returned only if they are the file that line recorded.

    Time: the stage holds panels cut at the end of the validation period.
    """
    manifest = _frozen(bench, "validation")
    _refuse_protected(bench, "validation")
    path = bench.directory / VALIDATION_FILE
    if path.exists():
        return _recorded_validation(bench, manifest)
    recorded = find_entry(bench.ledger, manifest[HASH_KEY], VALIDATION_RECORD)

    config, rule = bench.config, bench.rule
    parts: dict[str, Any] = {}
    for part in config.parts:
        seeds = []
        limits = _time_limits(bench, part) if config.time_matched_attempts is not None else {}
        for index, seed in enumerate(config.seeds):
            dataset = bench.source.load(part, index, VALIDATION)
            evaluators = _period_evaluators(bench, dataset, bench.costs)
            baselines = {
                name: {
                    period: _period_json(evaluators[period].baseline(name).period)
                    for period in (RESEARCH, VALIDATION)
                }
                for name in BASELINES
            }
            systems = {}
            for system in config.systems:
                key = RunKey(part, index, seed, system)
                header, records = _read_complete_run(bench, key)
                _check_dataset(dataset, header)
                listed = shortlist(records, rule.shortlist_size)
                results: dict[int, PeriodScore] = {}
                candidates = []
                for record in records:
                    if record.status != OK:
                        continue
                    assert record.canonical is not None and record.metrics is not None
                    result = evaluators[VALIDATION].strategy(record.canonical).period
                    results[record.attempt] = result
                    candidates.append(_candidate_json(record, result))
                selected = select(listed, {attempt: results[attempt] for attempt in listed})
                systems[system] = {
                    "shortlist": listed,
                    "selected": selected,
                    "candidates": candidates,
                }
            entry = {
                "seed": seed,
                "dataset_version": dataset.version,
                "baselines": baselines,
                "systems": systems,
            }
            if config.time_matched_attempts is not None:
                key = RunKey(part, index, seed, SYSTEM_RANDOM_LONG)
                header, records = _read_complete_run(bench, key)
                _check_dataset(dataset, header)
                matched = {}
                for system, limit in limits.items():
                    cut = cut_at(records, limit)
                    # The rule sees the attempts that were finished in time, and no others.
                    listed = shortlist(records[: cut.attempts], rule.shortlist_size)
                    results = {}
                    for attempt in listed:
                        canonical = records[attempt - 1].canonical
                        assert canonical is not None
                        results[attempt] = evaluators[VALIDATION].strategy(canonical).period
                    matched[system] = {
                        "limit_s": cut.limit_s,
                        "attempts": cut.attempts,
                        "exhausted": cut.exhausted,
                        "shortlist": listed,
                        "selected": select(listed, results),
                        "candidates": [
                            _candidate_json(records[attempt - 1], results[attempt])
                            for attempt in listed
                        ],
                    }
                entry["time_matched"] = matched
            seeds.append(entry)
        parts[part.name] = {"seeds": seeds}

    content = {
        HASH_KEY: manifest[HASH_KEY],
        "selection_rule": manifest["selection_rule"],
        "parts": parts,
    }
    text = json.dumps(content, indent=1) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # The line first, then the file, as for the holdout: validation numbers
    # never exist without their line. If the process died between the two,
    # the line is there and the file is not; the file is then written again,
    # and it has to be the file the line recorded.
    if recorded is None:
        append_entry(
            bench.ledger,
            {
                "record": VALIDATION_RECORD,
                HASH_KEY: manifest[HASH_KEY],
                "run_id": config.name,
                "kind": bench.kind,
                "results_sha256": digest,
                "timing": {"utc": bench.clock.utc_now()},
            },
        )
    elif recorded["results_sha256"] != digest:
        raise ProtocolError(
            f"the ledger {bench.ledger} records other validation results for this freeze than "
            "the ones computed now. Nothing was written."
        )
    write_atomically(path, text)
    return content


# --- stage 4: holdout ----------------------------------------------------------------------------


def _entry_json(
    results: dict[str, dict[str, PeriodResult]], base: str, extra: dict[str, Any]
) -> dict[str, Any]:
    """One evaluated strategy: its metrics per cost and period, its holdout returns."""
    return {
        **extra,
        "metrics": {
            cost: {period: _period_json(result.period) for period, result in periods.items()}
            for cost, periods in results.items()
        },
        "holdout_returns": [float(value) for value in results[base][HOLDOUT].returns],
    }


def _selected_entry(
    bench: Benchmark,
    key: RunKey,
    dataset: Dataset,
    evaluators: dict[str, dict[str, PeriodEvaluator]],
    base: str,
    selected: int | None,
    facts: dict[str, Any],
) -> dict[str, Any]:
    """The holdout entry of what one run, or one cut of the long run, selected.

    `evaluators` holds, per cost level, one evaluator per period. `selected`
    is an attempt number of the run `key`, or None: the run then holds cash.
    `facts` are stored with the entry (for a cut: where the run was cut).
    """
    header, records = _read_complete_run(bench, key)
    _check_dataset(dataset, header)
    extra: dict[str, Any] = {
        "selected": selected,
        "canonical_hash": None,
        "canonical": None,
        **facts,  # ** copies the entries of `facts` into this dict
    }
    if selected is None:
        results = {
            cost: {period: by_period[period].cash() for period in PERIODS}
            for cost, by_period in evaluators.items()
        }
    else:
        record = records[selected - 1]
        assert record.attempt == selected and record.canonical is not None
        extra["canonical_hash"] = record.canonical_hash
        extra["canonical"] = record.canonical
        results = {
            cost: {period: by_period[period].strategy(record.canonical) for period in PERIODS}
            for cost, by_period in evaluators.items()
        }
    return _entry_json(results, base, extra)


def holdout_stage(bench: Benchmark) -> dict[str, Any]:
    """Evaluate every selected strategy and every baseline on the holdout, once.

    Returns the content of holdout.json. If the ledger already has a line for
    this freeze, nothing is evaluated: the stored result is returned, after
    checking it against the hash in the ledger. Otherwise the result is
    computed, the ledger line is appended, and then the file is written; a
    holdout result therefore never exists without its line in the ledger.

    A run that selected nothing holds cash. The selected strategies are also
    scored at the other cost levels of the configuration, on all three
    periods, without any re-selection. What the cuts of the long random run
    selected is evaluated in the same way and stored under "time_matched".

    What each run selected is read from validation.json, and only if that
    file is the one its ledger line recorded: a selection edited by hand
    after validation is refused, not evaluated.

    Time: this is the only stage that holds holdout prices.
    """
    manifest = _frozen(bench, "holdout")
    validation_path = bench.directory / VALIDATION_FILE
    if not validation_path.exists():
        raise StageOrderError(
            f"holdout comes after validation, and {validation_path} does not exist"
        )
    if json.loads(validation_path.read_text(encoding="utf-8")).get(HASH_KEY) != manifest[HASH_KEY]:
        raise FreezeMismatchError(f"{validation_path} belongs to another freeze")
    _refuse_protected(bench, "holdout")
    validation = _recorded_validation(bench, manifest)

    path = bench.directory / HOLDOUT_FILE
    entry = find_entry(bench.ledger, manifest[HASH_KEY])
    if entry is not None:
        if not path.exists() or file_sha256(path) != entry["results_sha256"]:
            raise ProtocolError(
                f"the ledger {bench.ledger} says the holdout of this freeze was already "
                f"evaluated, but {path} is missing or is not the result that was recorded. "
                "The holdout is not evaluated a second time."
            )
        stored: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return stored

    config = bench.config
    base = bps_key(config.total_bps)
    # The benchmark's own cost first, then the sensitivity levels (slippage only).
    cost_models = {base: bench.costs}
    for bps in config.sensitivity_bps:
        cost_models[bps_key(bps)] = CostModel(commission_bps=0.0, slippage_bps=bps)

    parts: dict[str, Any] = {}
    evaluated = []
    for part in config.parts:
        seeds = []
        for index, seed in enumerate(config.seeds):
            dataset = bench.source.load(part, index, HOLDOUT)
            evaluators = {
                cost: _period_evaluators(bench, dataset, model)
                for cost, model in cost_models.items()
            }
            baselines = {}
            for name in BASELINES:
                results = {
                    cost: {period: by_period[period].baseline(name) for period in PERIODS}
                    for cost, by_period in evaluators.items()
                }
                baselines[name] = _entry_json(results, base, {})
                evaluated.append(
                    {"part": part.name, "seed": seed, "baseline": name, "canonical_hash": None}
                )
            validated = validation["parts"][part.name]["seeds"][index]

            systems = {}
            for system in config.systems:
                systems[system] = _selected_entry(
                    bench,
                    RunKey(part, index, seed, system),
                    dataset,
                    evaluators,
                    base,
                    validated["systems"][system]["selected"],
                    {},
                )
                evaluated.append(
                    {
                        "part": part.name,
                        "seed": seed,
                        "system": system,
                        "canonical_hash": systems[system]["canonical_hash"],
                    }
                )
            holdout_rows = dataset.splits.holdout
            entry = {
                "seed": seed,
                "dataset_version": dataset.version,
                "holdout_rows": [holdout_rows.start, holdout_rows.end],
                "baselines": baselines,
                "systems": systems,
            }
            if config.time_matched_attempts is not None:
                matched = {}
                for system, cut in validated["time_matched"].items():
                    facts = {name: cut[name] for name in ("limit_s", "attempts", "exhausted")}
                    matched[system] = _selected_entry(
                        bench,
                        RunKey(part, index, seed, SYSTEM_RANDOM_LONG),
                        dataset,
                        evaluators,
                        base,
                        cut["selected"],
                        facts,
                    )
                    evaluated.append(
                        {
                            "part": part.name,
                            "seed": seed,
                            "system": SYSTEM_RANDOM_LONG,
                            "matched_to": system,
                            "canonical_hash": matched[system]["canonical_hash"],
                        }
                    )
                entry["time_matched"] = matched
            seeds.append(entry)
        parts[part.name] = {"seeds": seeds}

    content = {HASH_KEY: manifest[HASH_KEY], "cost_bps": base, "parts": parts}
    text = json.dumps(content, indent=1) + "\n"
    append_entry(
        bench.ledger,
        {
            "record": HOLDOUT_RECORD,
            HASH_KEY: manifest[HASH_KEY],
            "run_id": config.name,
            "kind": bench.kind,
            "evaluated": evaluated,
            "results_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "timing": {"utc": bench.clock.utc_now()},
        },
    )
    write_atomically(path, text)
    return content
