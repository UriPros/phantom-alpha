"""The analysis of the no-alpha control run (PLAN.md section 8.6).

In the control markets nothing can be found, and the generator is ours. Two
things follow that real data can never give:

    true Sharpe     what a strategy is really worth: its mean Sharpe ratio
                    over many FRESH markets from the same generator. The
                    Sharpe inflation of a selected strategy is its research
                    Sharpe minus this.
    reference       random search repeated on many more control markets than
                    the benchmark has seeds, to show how much the control's
                    rates move from one set of markets to another.

Both need markets that are generated for the purpose. Their seeds are written
in the benchmark configuration ([control_analysis]), so they are part of the
freeze: which fresh markets are used was fixed before any result existed. A
seed that is also one of the control part's own realisations is refused.

How the two are computed, and why this way:

    true Sharpe     each fresh market is cut at the end of its research
                    period and the strategy is scored on the research rows,
                    the same number of days its research Sharpe was computed
                    on. No row after the research period is ever held.
    reference       a small benchmark of its own, run through the SAME four
                    stages (bench/protocol.py) in a subdirectory: random
                    search only, one fresh market per seed. So the reference's
                    validation and holdout numbers are computed by the
                    validation and holdout stages and by nothing else.

The result is stored in control_analysis.json, named after the freeze it
belongs to, and is computed once.

Time: the true-Sharpe part holds research rows only. The reference holds what
its stages hold. Everything here is synthetic data made from seeds; none of it
is protected data.
"""

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.bench.config import SYSTEM_RANDOM, BenchmarkConfig, ControlAnalysis, PartConfig
from phantom_alpha.bench.datasets import GENERATED, RESEARCH, Dataset, cut
from phantom_alpha.bench.evaluate import BUY_AND_HOLD, PeriodEvaluator
from phantom_alpha.bench.freeze import FREEZE_FILE, HASH_KEY, read_manifest, write_atomically
from phantom_alpha.bench.protocol import (
    EXPLORATORY,
    HOLDOUT_FILE,
    Benchmark,
    ProtocolError,
    StageOrderError,
    bps_key,
    freeze_stage,
    holdout_stage,
    research_stage,
    validation_stage,
)
from phantom_alpha.data.config import ControlConfig, load_control
from phantom_alpha.data.control import control_label, generate_control
from phantom_alpha.data.panel import truncate
from phantom_alpha.data.snapshot import version_name
from phantom_alpha.data.splits import IndexRange, make_splits_from_lengths
from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.costs import CostModel

CONTROL_FILE = "control_analysis.json"
REFERENCE_DIR = "control_reference"
REFERENCE_PART = "reference"
REFERENCE_LEDGER = "holdout_ledger.jsonl"


def check_fresh_seeds(analysis: ControlAnalysis, control: ControlConfig) -> None:
    """Refuse a fresh-market seed that is one of the control part's own realisations.

    A strategy's true Sharpe must come from markets the search never saw, and
    the reference must not repeat a market of the benchmark itself.
    """
    used = {realisation.seed for realisation in control.realisations}
    clash = sorted(used & (set(analysis.true_sharpe_seeds()) | set(analysis.reference_seeds())))
    if clash:
        raise ProtocolError(
            f"control_analysis: the seeds {clash} are realisations of the control part itself; "
            "the fresh markets of the analysis must be other markets"
        )


@dataclass(frozen=True)
class TrueSharpe:
    """A strategy's Sharpe ratio over fresh markets.

    mean            the mean over the markets on which it is defined; NaN if none
    standard_error  of that mean: sample standard deviation / sqrt(defined)
    paths, defined  how many markets, and on how many the Sharpe was defined
                    (a strategy that never invests has none)
    """

    mean: float
    standard_error: float
    paths: int
    defined: int

    def to_json(self) -> dict[str, Any]:
        def number(value: float) -> float | None:
            return value if math.isfinite(value) else None

        return {
            "mean": number(self.mean),
            "standard_error": number(self.standard_error),
            "paths": self.paths,
            "defined": self.defined,
        }


def _summary(values: list[float]) -> TrueSharpe:
    defined = [value for value in values if not math.isnan(value)]
    if not defined:
        return TrueSharpe(math.nan, math.nan, len(values), 0)
    mean = sum(defined) / len(defined)
    if len(defined) < 2:
        return TrueSharpe(mean, math.nan, len(values), 1)
    variance = sum((value - mean) ** 2 for value in defined) / (len(defined) - 1)
    return TrueSharpe(mean, math.sqrt(variance / len(defined)), len(values), len(defined))


def true_sharpes(
    control: ControlConfig,
    seeds: range,
    strategies: Mapping[str, JsonObject],
    costs: CostModel,
    rule: EligibilityRule,
) -> dict[str, TrueSharpe]:
    """The true Sharpe ratio of each strategy, and of buy and hold.

    `strategies` maps a name (the canonical hash) to a strategy in canonical
    form. For every seed one market of the control's shape is generated and
    cut at the end of its research period; every strategy and the buy-and-hold
    baseline are scored on its research rows. The result has one entry per
    strategy and one under BUY_AND_HOLD.

    Time: only rows up to the end of the research period are held.
    """
    lengths = control.lengths
    rows = IndexRange(lengths.warmup_days, lengths.research_days)
    found: dict[str, list[float]] = {name: [] for name in (*strategies, BUY_AND_HOLD)}
    for seed in seeds:
        panel, _content_hash = generate_control(control, seed)
        evaluator = PeriodEvaluator(truncate(panel, rows.end), rows, costs, rule)
        for name, canonical in strategies.items():
            found[name].append(evaluator.strategy(canonical).period.score.sharpe)
        found[BUY_AND_HOLD].append(evaluator.baseline(BUY_AND_HOLD).period.score.sharpe)
    return {name: _summary(values) for name, values in found.items()}


class ReferenceSource:
    """The markets of the reference: one fresh control market per seed position.

    Position i gets the market generated from seed `first_seed + i`, with the
    shape of `control`. They are synthetic and not protected.
    """

    def __init__(self, control: ControlConfig, first_seed: int) -> None:
        self._control = control
        self._first_seed = first_seed

    def load(self, part: PartConfig, seed_index: int, upto: str) -> Dataset:
        seed = self._first_seed + seed_index
        panel, content_hash = generate_control(self._control, seed)
        splits = make_splits_from_lengths(panel.n_days, self._control.lengths)
        version = version_name(self._control.dataset_id, control_label(seed), content_hash)
        return cut(version, content_hash, GENERATED, "synthetic", False, panel, splits, upto)


def reference_benchmark(
    bench: Benchmark, analysis: ControlAnalysis, control_path: str
) -> Benchmark:
    """The reference as a benchmark of its own: random search, one fresh market per seed.

    Same budget, costs and selection rule as `bench`. It lives in a
    subdirectory of `bench`, is exploratory (its data is synthetic and not
    protected) and keeps its own ledger.
    """
    config = BenchmarkConfig(
        name=f"{bench.config.name}-reference",
        systems=(SYSTEM_RANDOM,),
        seeds=tuple(range(analysis.reference_realisations)),
        n_attempts=bench.config.n_attempts,
        commission_bps=bench.config.commission_bps,
        slippage_bps=bench.config.slippage_bps,
        sensitivity_bps=(),
        selection_version=bench.config.selection_version,
        llm=bench.config.llm,
        parts=(PartConfig(REFERENCE_PART, None, control_path),),
    )
    directory = bench.directory / REFERENCE_DIR
    return Benchmark(
        directory=directory,
        kind=EXPLORATORY,
        config=config,
        rule=bench.rule,
        source=ReferenceSource(load_control(Path(control_path)), analysis.reference_first_seed),
        clock=bench.clock,
        code_version=bench.code_version,
        git_commit=bench.git_commit,
        ledger=directory / REFERENCE_LEDGER,
        tickers=bench.tickers,
        environment=bench.environment,
    )


def _sharpe(entry: Mapping[str, Any], base: str, period: str) -> float | None:
    value = entry["metrics"][base][period]["metrics"]["sharpe"]
    return None if value is None else float(value)


def run_reference(reference: Benchmark) -> list[dict[str, Any]]:
    """Run the reference through the four stages; one entry per market.

    Each entry: the generator seed's position, what random search selected,
    and the research and holdout Sharpe of the selection and of buy and hold.
    Running it again computes nothing: every stage finds its own output.
    """
    if not (reference.directory / FREEZE_FILE).exists():
        research_stage(reference, None)
    freeze_stage(reference)
    validation_stage(reference)
    holdout = holdout_stage(reference)
    base = holdout["cost_bps"]
    entries = []
    for position, entry in enumerate(holdout["parts"][REFERENCE_PART]["seeds"]):
        selected = entry["systems"][SYSTEM_RANDOM]
        baseline = entry["baselines"][BUY_AND_HOLD]
        entries.append(
            {
                "position": position,
                "dataset_version": entry["dataset_version"],
                "selected": selected["selected"],
                "research": {
                    "selected": _sharpe(selected, base, RESEARCH),
                    "buy_and_hold": _sharpe(baseline, base, RESEARCH),
                },
                "holdout": {
                    "selected": _sharpe(selected, base, "holdout"),
                    "buy_and_hold": _sharpe(baseline, base, "holdout"),
                },
            }
        )
    return entries


def control_analysis(
    bench: Benchmark, progress: Callable[[str], None] = lambda message: None
) -> dict[str, Any] | None:
    """Compute, or read back, the control analysis of a benchmark. None if the
    configuration asks for none.

    It comes after the holdout: it needs to know what was selected.
    StageOrderError before that. `progress` is called with one line before
    each of the two computations, which take minutes on the real shape.
    """
    analysis = bench.config.control_analysis
    if analysis is None:
        return None
    manifest_path = bench.directory / FREEZE_FILE
    holdout_path = bench.directory / HOLDOUT_FILE
    if not manifest_path.exists() or not holdout_path.exists():
        raise StageOrderError(
            "the control analysis comes after the holdout: it measures the strategies that "
            f"were selected, and {holdout_path} does not exist"
        )
    freeze_hash = read_manifest(manifest_path)[HASH_KEY]
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    if holdout.get(HASH_KEY) != freeze_hash:
        raise ProtocolError(f"{holdout_path} belongs to another freeze")

    path = bench.directory / CONTROL_FILE
    if path.exists():
        stored: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if stored.get(HASH_KEY) != freeze_hash:
            raise ProtocolError(f"{path} belongs to another freeze")
        return stored

    part = next(part for part in bench.config.parts if part.name == analysis.part)
    assert part.control is not None  # checked when the configuration was built
    control = load_control(Path(part.control))
    check_fresh_seeds(analysis, control)

    # Every strategy the control part selected: the systems and the cuts of
    # the long random run. The same strategy selected twice is measured once.
    strategies: dict[str, JsonObject] = {}
    for entry in holdout["parts"][analysis.part]["seeds"]:
        for item in (*entry["systems"].values(), *entry.get("time_matched", {}).values()):
            if item["canonical"] is not None:
                strategies[item["canonical_hash"]] = item["canonical"]

    progress(
        f"control    true Sharpe of {len(strategies)} selected strategies over "
        f"{analysis.true_sharpe_paths} fresh markets"
    )
    measured = true_sharpes(
        control, analysis.true_sharpe_seeds(), strategies, bench.costs, bench.rule.eligibility
    )
    progress(
        f"control    reference: random search on {analysis.reference_realisations} fresh markets"
    )
    reference = reference_benchmark(bench, analysis, part.control)
    entries = run_reference(reference)

    content = {
        HASH_KEY: freeze_hash,
        "part": analysis.part,
        "cost_bps": bps_key(bench.config.total_bps),
        "true_sharpe": {
            "paths": analysis.true_sharpe_paths,
            "first_seed": analysis.true_sharpe_first_seed,
            "scored_rows": [control.lengths.warmup_days, control.lengths.research_days],
            BUY_AND_HOLD: measured[BUY_AND_HOLD].to_json(),
            "strategies": {name: measured[name].to_json() for name in strategies},
        },
        "reference": {
            "realisations": analysis.reference_realisations,
            "first_seed": analysis.reference_first_seed,
            "n_attempts": bench.config.n_attempts,
            "freeze_sha256": read_manifest(reference.directory / FREEZE_FILE)[HASH_KEY],
            "markets": entries,
        },
    }
    write_atomically(path, json.dumps(content, indent=1) + "\n")
    return content
