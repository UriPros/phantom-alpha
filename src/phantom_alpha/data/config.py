"""Read the data configuration files in configs/ (TOML).

TOML is a small configuration format with typed values: `start = 2005-01-03`
is read as a date, not as text. `tomllib` is in the standard library.

Each loader turns the file into a frozen dataclass and checks it, so a typo in
a config fails here with a clear message instead of somewhere inside a run.
"""

import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from phantom_alpha.data.splits import SplitConfig, SplitLengths


class ConfigError(Exception):
    """A configuration file is missing a value or has an inconsistent one."""


@dataclass(frozen=True)
class UniverseConfig:
    dataset_id: str
    source: str
    tickers: tuple[str, ...]
    asset_classes: tuple[str, ...]
    start: date
    end: date
    research_end: date
    validation_end: date
    holdout_end: date
    warmup_days: int

    @property
    def split_config(self) -> SplitConfig:
        return SplitConfig(
            research_end=np.datetime64(self.research_end, "D"),
            validation_end=np.datetime64(self.validation_end, "D"),
            holdout_end=np.datetime64(self.holdout_end, "D"),
            warmup_days=self.warmup_days,
        )


@dataclass(frozen=True)
class ControlRealisation:
    seed: int
    content_sha256: str


@dataclass(frozen=True)
class ControlConfig:
    dataset_id: str
    generator_version: int
    n_assets: int
    lengths: SplitLengths
    realisations: tuple[ControlRealisation, ...]


def _read(path: Path) -> dict[str, object]:
    try:
        with path.open("rb") as handle:  # tomllib wants the file opened in binary mode
            return tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from error


def _get(table: object, key: str, kind: type, where: str) -> object:
    """Fetch table[key] and insist on its type, with a message naming the file section."""
    if not isinstance(table, dict) or key not in table:
        raise ConfigError(f"{where}: missing '{key}'")
    value = table[key]
    # bool is a subclass of int in Python, so exclude it explicitly when an int is wanted.
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ConfigError(f"{where}: '{key}' must be {kind.__name__}, got {value!r}")
    return value


def load_universe(path: Path) -> UniverseConfig:
    """Load configs/universe.toml."""
    raw = _read(path)
    where = str(path)
    assets = _get(raw, "assets", list, where)
    assert isinstance(assets, list)
    tickers = tuple(str(_get(a, "ticker", str, f"{where} [[assets]]")) for a in assets)
    classes = tuple(str(_get(a, "asset_class", str, f"{where} [[assets]]")) for a in assets)
    splits = raw.get("splits")

    def day(table: object, key: str, section: str) -> date:
        value = _get(table, key, date, f"{where} {section}")
        assert isinstance(value, date)
        return value

    warmup = _get(splits, "warmup_days", int, f"{where} [splits]")
    assert isinstance(warmup, int)
    config = UniverseConfig(
        dataset_id=str(_get(raw, "dataset_id", str, where)),
        source=str(_get(raw, "source", str, where)),
        tickers=tickers,
        asset_classes=classes,
        start=day(raw, "start", ""),
        end=day(raw, "end", ""),
        research_end=day(splits, "research_end", "[splits]"),
        validation_end=day(splits, "validation_end", "[splits]"),
        holdout_end=day(splits, "holdout_end", "[splits]"),
        warmup_days=warmup,
    )
    if not tickers or len(set(tickers)) != len(tickers):
        raise ConfigError(f"{where}: tickers must be non-empty and distinct")
    ordered = (
        config.start
        < config.research_end
        < config.validation_end
        < config.holdout_end
        <= config.end
    )
    if not ordered:
        raise ConfigError(f"{where}: dates must satisfy start < research_end < "
                          "validation_end < holdout_end <= end")  # fmt: skip
    if config.warmup_days < 0:
        raise ConfigError(f"{where}: warmup_days must not be negative")
    return config


def load_control(path: Path) -> ControlConfig:
    """Load configs/control.toml."""
    raw = _read(path)
    where = str(path)
    splits = raw.get("splits")

    def count(table: object, key: str, section: str) -> int:
        value = _get(table, key, int, f"{where} {section}")
        assert isinstance(value, int)
        if value < 0:
            raise ConfigError(f"{where} {section}: '{key}' must not be negative")
        return value

    realisations_raw = _get(raw, "realisations", list, where)
    assert isinstance(realisations_raw, list)
    realisations = tuple(
        ControlRealisation(
            seed=count(item, "seed", "[[realisations]]"),
            content_sha256=str(_get(item, "content_sha256", str, f"{where} [[realisations]]")),
        )
        for item in realisations_raw
    )
    seeds = [r.seed for r in realisations]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ConfigError(f"{where}: realisation seeds must be non-empty and distinct")
    return ControlConfig(
        dataset_id=str(_get(raw, "dataset_id", str, where)),
        generator_version=count(raw, "generator_version", ""),
        n_assets=count(raw, "n_assets", ""),
        lengths=SplitLengths(
            research_days=count(splits, "research_days", "[splits]"),
            validation_days=count(splits, "validation_days", "[splits]"),
            holdout_days=count(splits, "holdout_days", "[splits]"),
            warmup_days=count(splits, "warmup_days", "[splits]"),
        ),
        realisations=realisations,
    )
