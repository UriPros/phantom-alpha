"""Which eligibility limit removes how many strategies? Evidence for the M7 stop.

Random search (the language's sampler, version 1) on the research period of
synthetic markets: the bundled demo market, and no-alpha markets with the
shape of the real research data, generated from DEVELOPMENT seeds. For each
market it counts how many of the evaluated strategies are eligible under the
provisional limits, which limit each ineligible one breaks, and how the count
changes when one limit is moved and the others stay.

What it does not touch: the real dataset, and the final control realisations
of configs/control.toml. It imports nothing from the benchmark layer and reads
no validation or holdout row: every panel is cut at the end of research first.

    uv run python scripts/eligibility_limits.py > docs/measurements/eligibility_limits_<date>.json

The output is a function of the seeds below: running it again gives the same
file.
"""

import json
import random
import sys

from phantom_alpha.agents.eligibility import EligibilityRule, ineligible_reasons
from phantom_alpha.agents.evaluator import ResearchEvaluator, SeenStrategies
from phantom_alpha.agents.types import OK
from phantom_alpha.data.demo import DEMO_SPLIT_LENGTHS, load_demo
from phantom_alpha.data.panel import PricePanel, truncate
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.data.synthetic import generate_panel, no_alpha_params
from phantom_alpha.dsl.sample import SAMPLER_VERSION, sample_strategy
from phantom_alpha.engine.backtest import run_backtest
from phantom_alpha.engine.baselines import buy_and_hold, xs_momentum
from phantom_alpha.engine.costs import DEFAULT_COSTS
from phantom_alpha.engine.scoring import Score, score

ATTEMPTS = 500
SEARCH_SEED = 0
DEVELOPMENT_SEEDS = (4242, 4243, 4244, 4245)  # not the seeds of configs/control.toml
# The shape of the real dataset (configs/control.toml): 10 assets, 5,283 days,
# research = the first 3,021 days, of which 273 are warm-up.
REAL_ASSETS, REAL_DAYS, REAL_RESEARCH_END, WARMUP = 10, 5283, 3021, 273
# The limits as they were when this measurement was made (2026-11-13, before
# the freeze of the same day, D-69). The script is kept as the record of how
# docs/measurements/eligibility_limits_2026-11-13.json was produced, so it
# measures against these and not against the rule that was frozen afterwards.
PROVISIONAL_RULE = EligibilityRule(
    version="1-provisional", max_drawdown=0.30, max_turnover=24.0, min_exposure=0.20
)

DRAWDOWN_LIMITS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 1.0)
TURNOVER_LIMITS = (6.0, 12.0, 24.0, 48.0, 1e9)  # 1e9 stands for "no limit"
EXPOSURE_MINIMA = (0.0, 0.10, 0.20, 0.30, 0.50)
KINDS = ("undefined", "drawdown", "turnover", "exposure")


def kinds_broken(metrics: Score) -> set[str]:
    """Which of KINDS the provisional rule objects to, for one strategy."""
    found = set()
    for reason in ineligible_reasons(metrics, PROVISIONAL_RULE):
        found.add(next((kind for kind in KINDS if kind in reason), "undefined"))
    return found


def study(name: str, panel: PricePanel, research: IndexRange) -> dict[str, object]:
    """Random search on one market cut at the end of research, and the counts."""
    evaluator = ResearchEvaluator(panel, research)
    rng = random.Random(SEARCH_SEED)
    seen = SeenStrategies()
    evaluated: list[Score] = []
    for attempt in range(1, ATTEMPTS + 1):
        outcome = evaluator.evaluate(sample_strategy(rng), seen)
        if outcome.status == OK:
            assert outcome.metrics is not None
            assert outcome.canonical_hash is not None and outcome.behaviour_hash is not None
            seen.add(attempt, outcome.canonical_hash, outcome.behaviour_hash)
            evaluated.append(outcome.metrics)

    def eligible(drawdown: float = 0.30, turnover: float = 24.0, exposure: float = 0.20) -> int:
        rule = EligibilityRule("x", drawdown, turnover, exposure)
        return sum(1 for metrics in evaluated if not ineligible_reasons(metrics, rule))

    broken = [kinds_broken(metrics) for metrics in evaluated]
    baselines = {}
    for label, weights in (
        ("buy_and_hold", buy_and_hold(panel)),
        ("momentum_12_1", xs_momentum(panel)),
    ):
        metrics = score(run_backtest(panel, weights, DEFAULT_COSTS), research)
        baselines[label] = {
            "sharpe": round(metrics.sharpe, 4),
            "max_drawdown": round(metrics.max_drawdown, 4),
            "turnover": round(metrics.turnover, 4),
            "eligible": not ineligible_reasons(metrics, PROVISIONAL_RULE),
        }
    return {
        "market": name,
        "attempts": ATTEMPTS,
        "evaluated": len(evaluated),
        "eligible": eligible(),
        "breaks_limit": {kind: sum(1 for item in broken if kind in item) for kind in KINDS},
        "breaks_only_that_limit": {
            kind: sum(1 for item in broken if item == {kind}) for kind in KINDS
        },
        "eligible_if_drawdown_limit": {f"{d:g}": eligible(drawdown=d) for d in DRAWDOWN_LIMITS},
        "eligible_if_turnover_limit": {f"{t:g}": eligible(turnover=t) for t in TURNOVER_LIMITS},
        "eligible_if_exposure_minimum": {f"{x:g}": eligible(exposure=x) for x in EXPOSURE_MINIMA},
        "baselines": baselines,
    }


def main() -> int:
    studies = []
    demo, _manifest = load_demo()
    demo_end = DEMO_SPLIT_LENGTHS.research_days
    studies.append(
        study("demo, research period", truncate(demo, demo_end), IndexRange(WARMUP, demo_end))
    )
    for seed in DEVELOPMENT_SEEDS:
        market = generate_panel(no_alpha_params(REAL_ASSETS, REAL_DAYS), seed)
        studies.append(
            study(
                f"no-alpha, real research shape, development seed {seed}",
                truncate(market, REAL_RESEARCH_END),
                IndexRange(WARMUP, REAL_RESEARCH_END),
            )
        )
    result = {
        "what": "random search on the research period of synthetic markets; "
        "counts of eligible strategies under the provisional limits and under moved limits",
        "sampler_version": SAMPLER_VERSION,
        "search_seed": SEARCH_SEED,
        "provisional_rule": {
            "max_drawdown": PROVISIONAL_RULE.max_drawdown,
            "max_turnover": PROVISIONAL_RULE.max_turnover,
            "min_exposure": PROVISIONAL_RULE.min_exposure,
        },
        "cost_bps": DEFAULT_COSTS.commission_bps + DEFAULT_COSTS.slippage_bps,
        "studies": studies,
    }
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
