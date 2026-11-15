"""Read a benchmark configuration (configs/demo.toml, later configs/benchmark.toml).

A benchmark is: which systems, which seeds, how many attempts, at what cost,
under which selection rule, with which model, on which data. The data comes in
PARTS. A part is either one dataset shared by every seed (the real market, or
the bundled demo market), or a set of control markets, one per seed: seed
number i of every system runs on realisation number i (PLAN.md section 5.7).

Why parts and not one file per dataset: the real run and the no-alpha control
run have to be frozen together, under one freeze manifest, so that nothing can
be adjusted between them whichever is run first (PLAN.md section 8.6). One
configuration, one freeze.

Two optional tables describe analyses that have to be fixed before the freeze,
because nothing can be added after it:

    [time_matched]      the long random-search run that the secondary analysis
                        cuts at the LLM agents' running time (bench/timematch.py)
    [control_analysis]  which part is the no-alpha control, and the seeds of the
                        fresh markets its analysis generates (bench/control.py)

The configuration is hashed in a canonical form (sha256), so comments and the
order of keys in the file do not matter and every setting does.
"""

import hashlib
import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phantom_alpha.data.config import ConfigError

SYSTEM_RANDOM = "random"
SYSTEM_LLM = "llm"
SYSTEM_LLM_REFLECT = "llm_reflect"
SYSTEMS = (SYSTEM_RANDOM, SYSTEM_LLM, SYSTEM_LLM_REFLECT)
LLM_SYSTEMS = (SYSTEM_LLM, SYSTEM_LLM_REFLECT)
# The long random-search run of the time-matched analysis. It is not one of
# SYSTEMS: it has its own budget and is never compared attempt for attempt.
SYSTEM_RANDOM_LONG = "random_long"
MOCK_LLM = "mock"
# Names become directory names, so they are kept to lower-case letters, digits, - and _.
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")
MAX_SEED = 19_999  # the largest run seed a model call's seed can be derived from
MAX_ATTEMPTS = 9_999
MAX_LONG_ATTEMPTS = 500_000
MAX_PATHS = 10_000  # fresh markets of the control analysis


@dataclass(frozen=True)
class PartConfig:
    """One part of the data. Exactly one of `dataset` and `control` is set.

    dataset   a snapshot version, or "demo" for the bundled dataset
    control   the path of a control configuration (the format of
              configs/control.toml): seed number i runs on its realisation i
    """

    name: str
    dataset: str | None
    control: str | None


@dataclass(frozen=True)
class ControlAnalysis:
    """The analysis of the no-alpha control (PLAN.md section 8.6).

    part                    the name of the part that is the control
    true_sharpe_paths       how many fresh markets a selected strategy's true
                            Sharpe ratio is averaged over
    true_sharpe_first_seed  the generator seed of the first of them; path j
                            uses seed true_sharpe_first_seed + j
    reference_realisations  on how many further control markets random search
                            is repeated, as a reference for the rates
    reference_first_seed    the generator seed of the first of those

    The seeds are written here, in the configuration, so that they are part
    of the freeze: the fresh markets are fixed before any result exists.
    """

    part: str
    true_sharpe_paths: int
    true_sharpe_first_seed: int
    reference_realisations: int
    reference_first_seed: int

    def true_sharpe_seeds(self) -> range:
        return range(
            self.true_sharpe_first_seed, self.true_sharpe_first_seed + self.true_sharpe_paths
        )

    def reference_seeds(self) -> range:
        return range(
            self.reference_first_seed, self.reference_first_seed + self.reference_realisations
        )


@dataclass(frozen=True)
class BenchmarkConfig:
    """
    name               names the run directory: runs/<kind>/<name>/
    systems            which of SYSTEMS take part
    seeds              the run seeds; their position in this list decides
                       which control realisation a seed runs on
    n_attempts         the budget of every run
    commission_bps, slippage_bps   the cost model of the benchmark
    sensitivity_bps    other total costs at which the selected strategies are
                       also reported, without re-selecting (PLAN.md 6.1)
    selection_version  the version of the selection rule the benchmark is run
                       under; it must be the version the code implements
    llm                "mock", or the path of the model configuration
    parts              the data
    time_matched_attempts   the budget of the long random-search run, or None
                       if the benchmark has no time-matched analysis
    control_analysis   the analysis of the no-alpha control, or None
    """

    name: str
    systems: tuple[str, ...]
    seeds: tuple[int, ...]
    n_attempts: int
    commission_bps: float
    slippage_bps: float
    sensitivity_bps: tuple[float, ...]
    selection_version: str
    llm: str
    parts: tuple[PartConfig, ...]
    # The two fields below have defaults, so a configuration without them is
    # written as before. (A field with a default must come after those without.)
    time_matched_attempts: int | None = None
    control_analysis: ControlAnalysis | None = None

    def __post_init__(self) -> None:
        def distinct(values: tuple[Any, ...]) -> bool:
            return len(set(values)) == len(values)

        if NAME_PATTERN.fullmatch(self.name) is None:
            raise ConfigError(f"name {self.name!r}: use lower-case letters, digits, - and _")
        if not self.systems or not distinct(self.systems):
            raise ConfigError("systems must be non-empty and distinct")
        unknown = [system for system in self.systems if system not in SYSTEMS]
        if unknown:
            raise ConfigError(f"unknown systems {unknown}; the systems are {SYSTEMS}")
        if not self.seeds or not distinct(self.seeds):
            raise ConfigError("seeds must be non-empty and distinct")
        if any(not 0 <= seed <= MAX_SEED for seed in self.seeds):
            raise ConfigError(f"every seed must be between 0 and {MAX_SEED}")
        if not 1 <= self.n_attempts <= MAX_ATTEMPTS:
            raise ConfigError(f"n_attempts must be between 1 and {MAX_ATTEMPTS}")
        costs = (self.commission_bps, self.slippage_bps, *self.sensitivity_bps)
        if any(not 0.0 <= value < 10_000.0 for value in costs):
            raise ConfigError("costs are in basis points: 0 or more, below 10,000")
        if not distinct(self.sensitivity_bps) or self.total_bps in self.sensitivity_bps:
            raise ConfigError(
                "sensitivity_bps must be distinct and differ from the benchmark's own cost"
            )
        if not self.parts or not distinct(tuple(part.name for part in self.parts)):
            raise ConfigError("there must be at least one part, with distinct names")
        for part in self.parts:
            if NAME_PATTERN.fullmatch(part.name) is None:
                raise ConfigError(f"part name {part.name!r}: use lower-case letters, digits, - _")
            if (part.dataset is None) == (part.control is None):
                raise ConfigError(f"part {part.name!r} needs exactly one of dataset and control")
        if self.time_matched_attempts is not None:
            if not any(system in LLM_SYSTEMS for system in self.systems):
                raise ConfigError(
                    "time_matched needs an LLM system: the long random run is cut at the "
                    "running time of the LLM runs"
                )
            if not self.n_attempts <= self.time_matched_attempts <= MAX_LONG_ATTEMPTS:
                raise ConfigError(
                    f"time_matched attempts must be between n_attempts ({self.n_attempts}) "
                    f"and {MAX_LONG_ATTEMPTS}"
                )
        analysis = self.control_analysis
        if analysis is not None:
            controls = [part.name for part in self.parts if part.control is not None]
            if analysis.part not in controls:
                raise ConfigError(
                    f"control_analysis names the part {analysis.part!r}; the control parts "
                    f"are {controls}"
                )
            counts = (analysis.true_sharpe_paths, analysis.reference_realisations)
            if any(not 1 <= count <= MAX_PATHS for count in counts):
                raise ConfigError(f"control_analysis: counts must be between 1 and {MAX_PATHS}")
            if analysis.true_sharpe_first_seed < 0 or analysis.reference_first_seed < 0:
                raise ConfigError("control_analysis: seeds must not be negative")
            if set(analysis.true_sharpe_seeds()) & set(analysis.reference_seeds()):
                raise ConfigError(
                    "control_analysis: the seeds of the true-Sharpe paths and of the "
                    "reference realisations must not overlap"
                )

    @property
    def total_bps(self) -> float:
        return self.commission_bps + self.slippage_bps

    @property
    def uses_llm(self) -> bool:
        return any(system != SYSTEM_RANDOM for system in self.systems)

    @property
    def run_systems(self) -> tuple[str, ...]:
        """Every system that makes research runs: `systems`, then the long random run."""
        if self.time_matched_attempts is None:
            return self.systems
        return (*self.systems, SYSTEM_RANDOM_LONG)

    def budget(self, system: str) -> int:
        """The number of attempts of one run of `system`."""
        if system == SYSTEM_RANDOM_LONG:
            if self.time_matched_attempts is None:
                raise ConfigError("this benchmark has no time-matched random search")
            return self.time_matched_attempts
        return self.n_attempts

    def to_json(self) -> dict[str, Any]:
        """The configuration as a JSON-compatible dict, numbers in one spelling.

        The two optional analyses appear only when they are set, so a
        configuration without them has the form, and the hash, it always had.
        """
        content = self._core_json()
        if self.time_matched_attempts is not None:
            content["time_matched_attempts"] = self.time_matched_attempts
        if self.control_analysis is not None:
            analysis = self.control_analysis
            content["control_analysis"] = {
                "part": analysis.part,
                "true_sharpe_paths": analysis.true_sharpe_paths,
                "true_sharpe_first_seed": analysis.true_sharpe_first_seed,
                "reference_realisations": analysis.reference_realisations,
                "reference_first_seed": analysis.reference_first_seed,
            }
        return content

    def _core_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "systems": list(self.systems),
            "seeds": list(self.seeds),
            "n_attempts": self.n_attempts,
            "commission_bps": float(self.commission_bps),
            "slippage_bps": float(self.slippage_bps),
            "sensitivity_bps": [float(value) for value in self.sensitivity_bps],
            "selection_version": self.selection_version,
            "llm": self.llm,
            "parts": [
                {"name": part.name, "dataset": part.dataset, "control": part.control}
                for part in self.parts
            ],
        }

    def sha256(self) -> str:
        """SHA-256 of to_json() written as compact JSON with sorted keys."""
        text = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_from_json(obj: Mapping[str, Any]) -> BenchmarkConfig:
    """The inverse of BenchmarkConfig.to_json: the configuration a freeze manifest stores.

    Used by the report, which works from a run directory and must use the
    configuration that was frozen, not whatever file is lying around now.
    ConfigError if `obj` is not a stored configuration.
    """
    try:
        analysis = obj.get("control_analysis")
        return BenchmarkConfig(
            name=obj["name"],
            systems=tuple(obj["systems"]),
            seeds=tuple(obj["seeds"]),
            n_attempts=obj["n_attempts"],
            commission_bps=float(obj["commission_bps"]),
            slippage_bps=float(obj["slippage_bps"]),
            sensitivity_bps=tuple(float(value) for value in obj["sensitivity_bps"]),
            selection_version=obj["selection_version"],
            llm=obj["llm"],
            parts=tuple(
                PartConfig(part["name"], part["dataset"], part["control"]) for part in obj["parts"]
            ),
            time_matched_attempts=obj.get("time_matched_attempts"),
            control_analysis=None
            if analysis is None
            else ControlAnalysis(
                analysis["part"],
                analysis["true_sharpe_paths"],
                analysis["true_sharpe_first_seed"],
                analysis["reference_realisations"],
                analysis["reference_first_seed"],
            ),
        )
    except (KeyError, TypeError, AttributeError) as error:
        raise ConfigError(f"not a stored benchmark configuration: {error!r}") from error


def _typed(table: dict[str, Any], key: str, kind: type, where: str) -> Any:
    """table[key], insisting on its type. bool is not accepted where a number is wanted."""
    if key not in table:
        raise ConfigError(f"{where}: missing '{key}'")
    value = table[key]
    number = kind in (int, float)
    wanted: tuple[type, ...] = (int, float) if kind is float else (kind,)
    if not isinstance(value, wanted) or (number and isinstance(value, bool)):
        raise ConfigError(f"{where}: '{key}' must be {kind.__name__}, got {value!r}")
    return value


def _list_of(table: dict[str, Any], key: str, kind: type, where: str) -> tuple[Any, ...]:
    values = _typed(table, key, list, where)
    for index in range(len(values)):
        _typed({key: values[index]}, key, kind, f"{where} {key}[{index}]")
    return tuple(values)


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    """Load and check a benchmark configuration. Raises ConfigError with the reason."""
    where = str(path)
    try:
        with path.open("rb") as handle:  # tomllib wants the file opened in binary mode
            raw = tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from error

    costs = _typed(raw, "costs", dict, where)
    parts_raw = _typed(raw, "parts", list, where)
    parts = []
    for item in parts_raw:
        if not isinstance(item, dict):
            raise ConfigError(f"{where}: every [[parts]] entry must be a table")
        section = f"{where} [[parts]]"
        unknown = set(item) - {"name", "dataset", "control"}
        if unknown:
            raise ConfigError(f"{section}: unknown keys {sorted(unknown)}")
        dataset = _typed(item, "dataset", str, section) if "dataset" in item else None
        control = _typed(item, "control", str, section) if "control" in item else None
        parts.append(PartConfig(_typed(item, "name", str, section), dataset, control))

    known = {
        "name",
        "systems",
        "seeds",
        "n_attempts",
        "selection_version",
        "llm",
        "costs",
        "parts",
        "time_matched",
        "control_analysis",
    }
    if set(raw) - known:
        raise ConfigError(f"{where}: unknown keys {sorted(set(raw) - known)}")
    if set(costs) - {"commission_bps", "slippage_bps", "sensitivity_bps"}:
        raise ConfigError(f"{where} [costs]: unknown keys")

    time_matched_attempts = None
    if "time_matched" in raw:
        table = _typed(raw, "time_matched", dict, where)
        if set(table) - {"attempts"}:
            raise ConfigError(f"{where} [time_matched]: unknown keys")
        time_matched_attempts = _typed(table, "attempts", int, f"{where} [time_matched]")
    control_analysis = None
    if "control_analysis" in raw:
        table = _typed(raw, "control_analysis", dict, where)
        section = f"{where} [control_analysis]"
        names = (
            "true_sharpe_paths",
            "true_sharpe_first_seed",
            "reference_realisations",
            "reference_first_seed",
        )
        if set(table) - {"part", *names}:
            raise ConfigError(f"{section}: unknown keys")
        control_analysis = ControlAnalysis(
            _typed(table, "part", str, section),
            *(_typed(table, name, int, section) for name in names),
        )
    try:
        return BenchmarkConfig(
            name=_typed(raw, "name", str, where),
            systems=_list_of(raw, "systems", str, where),
            seeds=_list_of(raw, "seeds", int, where),
            n_attempts=_typed(raw, "n_attempts", int, where),
            commission_bps=float(_typed(costs, "commission_bps", float, f"{where} [costs]")),
            slippage_bps=float(_typed(costs, "slippage_bps", float, f"{where} [costs]")),
            sensitivity_bps=tuple(
                float(value)
                for value in _list_of(costs, "sensitivity_bps", float, f"{where} [costs]")
            ),
            selection_version=_typed(raw, "selection_version", str, where),
            llm=_typed(raw, "llm", str, where),
            parts=tuple(parts),
            time_matched_attempts=time_matched_attempts,
            control_analysis=control_analysis,
        )
    except ConfigError as error:
        raise ConfigError(f"{where}: {error}") from error
