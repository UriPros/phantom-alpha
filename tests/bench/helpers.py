"""Shared tools for the tests of the benchmark protocol.

The markets are small (a few hundred days) so that a whole benchmark, with
every stage, runs in about a second. Nothing of the engine is mocked: the real
research loop, validator, interpreter and backtester run. The model is the
mock model (CLAUDE.md rule 5).
"""

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.agents.log import AttemptRecord, Timing
from phantom_alpha.agents.mock_llm import DEMO_FAULTS, MockLLM
from phantom_alpha.agents.types import OK
from phantom_alpha.bench.config import SYSTEMS, BenchmarkConfig, PartConfig
from phantom_alpha.bench.datasets import Dataset, cut
from phantom_alpha.bench.protocol import EXPLORATORY, Benchmark
from phantom_alpha.bench.selection import SelectionRule
from phantom_alpha.bench.systems import LLMSettings
from phantom_alpha.data.config import ControlConfig, ControlRealisation
from phantom_alpha.data.control import generate_control
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.splits import SplitLengths, make_splits_from_lengths
from phantom_alpha.data.synthetic import GENERATOR_VERSION
from phantom_alpha.engine.scoring import Score
from tests.agents.helpers import PROVISIONAL_RULE, FakeClock
from tests.dsl.helpers import dsl_panel

# 273 days of warm-up, 87 scored research days, 60 of validation, 60 of holdout.
LENGTHS = SplitLengths(research_days=360, validation_days=60, holdout_days=60, warmup_days=273)
N_DAYS = LENGTHS.total_days
MARKET = PartConfig(name="market", dataset="test-market", control=None)

# The selection rule as it was before the freeze of 2026-11-13 (D-69), kept as
# a fixture: these tests were written with it, and a provisional rule is still
# what a final run must refuse.
PROVISIONAL_SELECTION = SelectionRule(
    version="1-provisional", eligibility=PROVISIONAL_RULE, shortlist_size=5
)

# A selection rule that is not provisional, for the tests of final runs. The
# limits are the provisional ones under another name; nothing is decided here.
TEST_LIMITS = EligibilityRule(
    version="test", max_drawdown=0.30, max_turnover=24.0, min_exposure=0.20
)
TEST_RULE = SelectionRule(version="test", eligibility=TEST_LIMITS, shortlist_size=5)


def market(seed: int = 3) -> PricePanel:
    """A complete small market: research, validation and holdout."""
    return dsl_panel(seed=seed, n_days=N_DAYS)


def panel_hash(panel: PricePanel) -> str:
    digest = hashlib.sha256()
    for values in (panel.open, panel.close, panel.adj_close):
        digest.update(values.tobytes())
    return digest.hexdigest()


class FakeSource:
    """Datasets made by the test: one panel per part, or per (part, seed position).

    `protected` names the parts whose data is to be treated as protected.
    Every call is recorded in `loads`, as (part, seed position, upto).
    """

    def __init__(
        self,
        panels: dict[Any, PricePanel] | None = None,
        protected: tuple[str, ...] = (),
        lengths: SplitLengths = LENGTHS,
    ) -> None:
        self._panels = panels if panels is not None else {"market": market()}
        self._protected = protected
        self._lengths = lengths
        self.loads: list[tuple[str, int, str]] = []

    def load(self, part: PartConfig, seed_index: int, upto: str) -> Dataset:
        self.loads.append((part.name, seed_index, upto))
        panel = self._panels.get((part.name, seed_index), self._panels.get(part.name))
        assert panel is not None, f"the test has no panel for {part.name}, seed {seed_index}"
        content = panel_hash(panel)
        return cut(
            f"{part.name}-t{seed_index}-{content[:8]}",
            content,
            "f" * 64,
            "synthetic",
            part.name in self._protected,
            panel,
            make_splits_from_lengths(panel.n_days, self._lengths),
            upto,
        )


def make_config(**changes: Any) -> BenchmarkConfig:
    """A small benchmark: three systems, two seeds, twelve attempts, one part."""
    config = BenchmarkConfig(
        name="t",
        systems=SYSTEMS,
        seeds=(0, 1),
        n_attempts=12,
        commission_bps=0.0,
        slippage_bps=5.0,
        sensitivity_bps=(0.0, 10.0),
        selection_version=PROVISIONAL_SELECTION.version,
        llm="mock",
        parts=(MARKET,),
    )
    return dataclasses.replace(config, **changes)


def make_bench(directory: Path, **changes: Any) -> Benchmark:
    """A Benchmark in `directory` with a fake clock, a fake source and its own ledger."""
    settings: dict[str, Any] = {
        "directory": directory,
        "kind": EXPLORATORY,
        "config": make_config(),
        "rule": PROVISIONAL_SELECTION,
        "source": FakeSource(),
        "clock": FakeClock(),
        "code_version": "0.1.0",
        "git_commit": "0123abc",
        "ledger": directory / "holdout_ledger.jsonl",
        "tickers": ("SPY", "QQQ"),
    }
    settings.update(changes)
    return Benchmark(**settings)


def mock_llm(client: Any = None) -> LLMSettings:
    return LLMSettings(
        client=client if client is not None else MockLLM(DEMO_FAULTS),
        temperature=0.7,
        propose_max_tokens=400,
        reflect_max_tokens=300,
    )


def dev_control(seeds: tuple[int, ...], n_assets: int = 5) -> ControlConfig:
    """A control configuration with development seeds and the small shape of these tests."""
    blank = ControlConfig("control_dev", GENERATOR_VERSION, n_assets, LENGTHS, ())
    realisations = tuple(
        ControlRealisation(seed, generate_control(blank, seed)[1]) for seed in seeds
    )
    return dataclasses.replace(blank, realisations=realisations)


def control_toml(config: ControlConfig) -> str:
    """The text of a control configuration file (the format of configs/control.toml)."""
    lengths = config.lengths
    lines = [
        f'dataset_id = "{config.dataset_id}"',
        f"generator_version = {config.generator_version}",
        f"n_assets = {config.n_assets}",
        "[splits]",
        f"research_days = {lengths.research_days}",
        f"validation_days = {lengths.validation_days}",
        f"holdout_days = {lengths.holdout_days}",
        f"warmup_days = {lengths.warmup_days}",
    ]
    for realisation in config.realisations:
        lines += [
            "[[realisations]]",
            f"seed = {realisation.seed}",
            f'content_sha256 = "{realisation.content_sha256}"',
        ]
    return "\n".join(lines) + "\n"


# Metrics inside every limit; the tests of the summaries change the Sharpe ratio only.
FILLER = Score(
    cagr=0.08,
    volatility=0.12,
    sharpe=0.70,
    sortino=1.0,
    max_drawdown=0.15,
    calmar=0.5,
    turnover=4.0,
    exposure=1.0,
)


def logged(
    attempt: int,
    sharpe: float | None = None,
    status: str = OK,
    ineligible: tuple[str, ...] = (),
    elapsed_s: float = 0.0,
) -> AttemptRecord:
    """An attempt as the log stores it, written by hand.

    With status ok it has the research Sharpe `sharpe`; any other status has
    no metrics, as in a real log. `elapsed_s` is the run's running time when
    the attempt ended.
    """
    evaluated = status == OK
    assert evaluated == (sharpe is not None), "an evaluated attempt has a Sharpe ratio, no other"
    return AttemptRecord(
        attempt=attempt,
        status=status,
        errors=(),
        proposed=None,
        canonical={"n": attempt} if evaluated else None,
        canonical_hash=f"c{attempt}" if evaluated else None,
        behaviour_hash=f"b{attempt}" if evaluated else None,
        duplicate_of=None,
        metrics=dataclasses.replace(FILLER, sharpe=sharpe) if sharpe is not None else None,
        ineligible=ineligible,
        notes=None,
        calls=(),
        timing=Timing(utc="t", elapsed_s=elapsed_s, propose_s=0.0, evaluate_s=0.0),
    )
