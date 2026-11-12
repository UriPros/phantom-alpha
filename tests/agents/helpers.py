"""Shared tools for the tests of the research loop.

Nothing here is a mock of the engine: every test runs the real validator,
interpreter and backtester. What is faked is the clock (so that a log can be
compared byte for byte) and, where a test needs to plant a particular case, the
proposer.
"""

import dataclasses
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

from phantom_alpha.agents.eligibility import PROVISIONAL_RULE
from phantom_alpha.agents.evaluator import ResearchEvaluator
from phantom_alpha.agents.log import RunHeader
from phantom_alpha.agents.types import OK, Feedback, Proposal, Proposer
from phantom_alpha.data.demo import DEMO_SPLIT_LENGTHS, load_demo
from phantom_alpha.data.panel import PricePanel, truncate
from phantom_alpha.data.splits import IndexRange, Splits, make_splits_from_lengths
from phantom_alpha.dsl.validate import JsonObject
from tests.dsl.helpers import MOMENTUM, dsl_panel

# The small market most loop tests run on: 330 days, 5 assets, of which the
# last 57 are scored. One attempt takes a few milliseconds on it.
SMALL_RESEARCH = IndexRange(273, 330)

# MOMENTUM written differently: defaults spelled out, a float for a whole number.
MOMENTUM_RESPELLED: JsonObject = {
    "dsl_version": "1",
    "signal": {"op": "ret", "window": 252.0, "skip": 21},
    "portfolio": {"type": "top_k", "k": 3, "weighting": "equal", "min_score": None},
    "rebalance": {"every": 21},
}
# A different formula that holds the same positions: ranking the assets by their
# return picks the same three as taking the three highest returns.
MOMENTUM_RANKED: JsonObject = {
    "signal": {"op": "cs_rank", "x": {"op": "ret", "window": 252, "skip": 21}},
    "portfolio": {"k": 3},
    "rebalance": {"every": 21},
}
# A strategy that really is different: one-month return, one asset, weekly.
SHORT_TREND: JsonObject = {
    "signal": {"op": "ret", "window": 21},
    "portfolio": {"k": 1},
    "rebalance": {"every": 5},
}


class FakeClock:
    """A clock that moves a quarter of a second forward every time it is read.

    Two runs that read the clock the same number of times get the same
    readings, which is what lets a test compare two logs byte for byte.
    """

    def __init__(self) -> None:
        self.reads = 0

    def seconds(self) -> float:
        self.reads += 1
        return self.reads * 0.25

    def utc_now(self) -> str:
        self.reads += 1
        moment = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=self.reads * 0.25)
        return moment.isoformat(timespec="milliseconds")


def small_evaluator() -> ResearchEvaluator:
    """A fresh evaluator on the small market, cut at the end of its research period."""
    return ResearchEvaluator(dsl_panel(), SMALL_RESEARCH)


@cache
def demo_research() -> tuple[PricePanel, PricePanel, Splits]:
    """The bundled demo dataset: (cut at the end of research, complete, its splits)."""
    panel, _manifest = load_demo()
    splits = make_splits_from_lengths(panel.n_days, DEMO_SPLIT_LENGTHS)
    return truncate(panel, splits.research.end), panel, splits


def make_header(n_attempts: int = 10, seed: int = 0, **changes: Any) -> RunHeader:
    """The header of a run on the small market. `changes` replaces individual fields."""
    header = RunHeader(
        run_id="test-run",
        kind="exploratory",
        system="random",
        seed=seed,
        n_attempts=n_attempts,
        dataset_version="unit-t1-00000000",
        dataset_content_sha256="c" * 64,
        dataset_file_sha256="f" * 64,
        panel_days=SMALL_RESEARCH.end,
        n_assets=5,
        research_start=SMALL_RESEARCH.start,
        research_end=SMALL_RESEARCH.end,
        commission_bps=0.0,
        slippage_bps=5.0,
        eligibility=PROVISIONAL_RULE,
        dsl_version="1",
        proposer={"sampler_version": 1},
        code_version="0.1.0",
        git_commit="0123abc",
    )
    return dataclasses.replace(header, **changes)


class ScriptedProposer:
    """Returns prepared proposals in order and remembers every history it was given."""

    def __init__(self, proposals: Sequence[Proposal | JsonObject]) -> None:
        # A bare strategy in the list is shorthand for Proposal(candidate=strategy).
        self._proposals = [
            item if isinstance(item, Proposal) else Proposal(candidate=item) for item in proposals
        ]
        self.histories: list[tuple[Feedback, ...]] = []

    def propose(self, history: Sequence[Feedback]) -> Proposal:
        self.histories.append(tuple(history))
        return self._proposals[len(history)]


class Interrupted(Exception):
    """Stands for the process being killed in the middle of a run."""


class InterruptingProposer:
    """Behaves like `inner` until attempt number `stop_at` is asked for, then raises."""

    def __init__(self, inner: Proposer, stop_at: int) -> None:
        self._inner = inner
        self._stop_at = stop_at

    def propose(self, history: Sequence[Feedback]) -> Proposal:
        if len(history) + 1 == self._stop_at:
            raise Interrupted
        return self._inner.propose(history)


def dummy_feedback(attempt: int, status: str = OK) -> Feedback:
    """A Feedback with nothing in it but its number and status."""
    return Feedback(
        attempt=attempt,
        status=status,
        errors=(),
        proposed=None,
        canonical=None,
        metrics=None,
        ineligible=(),
        duplicate_of=None,
        notes=None,
    )


def log_lines(path: Path) -> list[dict[str, Any]]:
    """Every line of a log, parsed."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def attempt_lines(path: Path) -> list[dict[str, Any]]:
    """The attempt lines of a log, parsed, in file order."""
    return [line for line in log_lines(path) if line["record"] == "attempt"]


__all__ = [
    "MOMENTUM",
    "MOMENTUM_RANKED",
    "MOMENTUM_RESPELLED",
    "SHORT_TREND",
    "SMALL_RESEARCH",
    "FakeClock",
    "Interrupted",
    "InterruptingProposer",
    "ScriptedProposer",
    "attempt_lines",
    "demo_research",
    "dummy_feedback",
    "log_lines",
    "make_header",
    "small_evaluator",
]
