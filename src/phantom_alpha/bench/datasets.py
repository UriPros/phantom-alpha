"""Hand a stage the data it may hold, and nothing later.

Every stage asks for a dataset "up to" a period: research, validation or
holdout. What it receives is a panel already cut at the end of that period
(data.panel.truncate). The complete panel exists only inside `load`; when it
returns, the later rows are referenced by nothing. So the research stage never
holds a validation price and the validation stage never holds a holdout price,
by what they are given and not by how carefully they are written.

Protected data (PLAN.md section 8.3). A dataset is protected when it is real
market data, or one of the control realisations reserved for the final control
run. Validation and holdout numbers of protected data may only be computed by
a final run; bench/protocol.py enforces that from the `protected` flag set
here.
"""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from phantom_alpha.bench.config import PartConfig
from phantom_alpha.data.config import ConfigError, UniverseConfig, load_control
from phantom_alpha.data.control import ControlMismatchError, control_label, generate_control
from phantom_alpha.data.demo import DEMO_SPLIT_LENGTHS, load_demo
from phantom_alpha.data.panel import PricePanel, truncate
from phantom_alpha.data.snapshot import load_snapshot, version_name
from phantom_alpha.data.splits import IndexRange, Splits, make_splits, make_splits_from_lengths

RESEARCH = "research"
VALIDATION = "validation"
HOLDOUT = "holdout"
PERIODS = (RESEARCH, VALIDATION, HOLDOUT)
DEMO = "demo"
MARKET = "market"
GENERATED = "generated"  # in place of a file hash, for a market made from its seed


def period_rows(splits: Splits, period: str) -> IndexRange:
    """The rows of one of PERIODS."""
    if period == RESEARCH:
        return splits.research
    if period == VALIDATION:
        return splits.validation
    if period == HOLDOUT:
        return splits.holdout
    raise ValueError(f"unknown period {period!r}; the periods are {PERIODS}")


@dataclass(frozen=True)
class Dataset:
    """A dataset as one stage may see it.

    version, content_sha256, file_sha256   what identifies the data (the file
                hash is GENERATED for a control market, which is not a file)
    kind        "market" or "synthetic"
    protected   True for real data and for the final control realisations
    panel       the prices, cut at the end of `upto`
    splits      where the three periods are (row numbers of the complete panel)
    upto        the last period the panel contains
    """

    version: str
    content_sha256: str
    file_sha256: str
    kind: str
    protected: bool
    panel: PricePanel
    splits: Splits
    upto: str


class Datasets(Protocol):
    """Where a benchmark gets its data. DataSource below; tests pass their own."""

    def load(self, part: PartConfig, seed_index: int, upto: str) -> Dataset:
        """The dataset of `part` for the seed at position `seed_index`, cut at the end of `upto`."""
        ...


def cut(
    version: str,
    content_sha256: str,
    file_sha256: str,
    kind: str,
    protected: bool,
    panel: PricePanel,
    splits: Splits,
    upto: str,
) -> Dataset:
    """A Dataset whose panel is `panel` cut at the end of `upto`."""
    end = period_rows(splits, upto).end
    return Dataset(
        version, content_sha256, file_sha256, kind, protected, truncate(panel, end), splits, upto
    )


class DataSource:
    """Loads the datasets a configuration names.

    root              the data directory (snapshots of real data)
    universe          the universe configuration: where the real data's
                      periods are. None if there is none (demo only).
    protected_hashes  content hashes of the control realisations reserved for
                      the final control run (configs/control.toml)
    """

    def __init__(
        self, root: Path, universe: UniverseConfig | None, protected_hashes: Collection[str]
    ) -> None:
        self._root = root
        self._universe = universe
        self._protected = frozenset(protected_hashes)

    def load(self, part: PartConfig, seed_index: int, upto: str) -> Dataset:
        if part.control is not None:
            return self._control(Path(part.control), seed_index, upto)
        assert part.dataset is not None  # a part has one or the other (config.py)
        if part.dataset == DEMO:
            panel, manifest = load_demo()  # verifies both hashes
            splits = make_splits_from_lengths(panel.n_days, DEMO_SPLIT_LENGTHS)
        else:
            panel, manifest = load_snapshot(part.dataset, self._root)
            if manifest.kind != MARKET:
                raise ConfigError(
                    f"{part.dataset} is not market data; a synthetic control is named with "
                    "`control = <its configuration>`, not with `dataset`"
                )
            if self._universe is None:
                raise ConfigError("market data needs the universe configuration for its periods")
            splits = make_splits(panel.dates, self._universe.split_config)
        protected = manifest.kind == MARKET or manifest.content_sha256 in self._protected
        return cut(
            manifest.dataset_version,
            manifest.content_sha256,
            manifest.file_sha256,
            manifest.kind,
            protected,
            panel,
            splits,
            upto,
        )

    def _control(self, path: Path, seed_index: int, upto: str) -> Dataset:
        """Control realisation number `seed_index`, generated and checked against its hash."""
        config = load_control(path)
        if seed_index >= len(config.realisations):
            raise ConfigError(
                f"{path} lists {len(config.realisations)} realisations; the benchmark needs "
                f"one per seed and asked for number {seed_index + 1}"
            )
        realisation = config.realisations[seed_index]
        panel, content_hash = generate_control(config, realisation.seed)
        if content_hash != realisation.content_sha256:
            raise ControlMismatchError(
                f"{path}, seed {realisation.seed}: generated content hash {content_hash} "
                f"differs from the expected {realisation.content_sha256}"
            )
        splits = make_splits_from_lengths(panel.n_days, config.lengths)
        version = version_name(config.dataset_id, control_label(realisation.seed), content_hash)
        protected = content_hash in self._protected
        return cut(version, content_hash, GENERATED, "synthetic", protected, panel, splits, upto)
