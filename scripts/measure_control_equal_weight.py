"""True Sharpe of "all ten assets, equal weights, rebalanced" against buy and hold
in the no-alpha control, on development markets (seeds 7300001..7300100).
Also: how often the sampler draws such a strategy. Prints; writes nothing."""

import math
import random
from pathlib import Path

import numpy as np

from phantom_alpha.agents.eligibility import ELIGIBILITY_V1
from phantom_alpha.bench.evaluate import BUY_AND_HOLD, PeriodEvaluator
from phantom_alpha.data.config import load_control
from phantom_alpha.data.control import generate_control
from phantom_alpha.data.panel import truncate
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.dsl.canonical import canonicalize
from phantom_alpha.dsl.interpret import Interpreter
from phantom_alpha.dsl.sample import sample_strategy
from phantom_alpha.engine.costs import DEFAULT_COSTS

control = load_control(Path("configs/control.toml"))
lengths = control.lengths
rows = IndexRange(lengths.warmup_days, lengths.research_days)
flat = canonicalize(
    {"signal": {"op": "const", "value": 0}, "portfolio": {"k": 1}, "rebalance": {"every": 21}}
)
top5 = canonicalize(
    {"signal": {"op": "ret", "window": 126}, "portfolio": {"k": 5}, "rebalance": {"every": 21}}
)
diffs, diffs5, base = [], [], []
for seed in range(7300001, 7300101):
    panel, _ = generate_control(control, seed)
    evaluator = PeriodEvaluator(truncate(panel, rows.end), rows, DEFAULT_COSTS, ELIGIBILITY_V1)
    hold = evaluator.baseline(BUY_AND_HOLD).period.score.sharpe
    base.append(hold)
    diffs.append(evaluator.strategy(flat).period.score.sharpe - hold)
    diffs5.append(evaluator.strategy(top5).period.score.sharpe - hold)


def report(name, values):
    mean = sum(values) / len(values)
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))
    print(f"{name}: mean {mean:+.4f}, standard error {se:.4f}, n {len(values)}")


report("buy and hold, research Sharpe", base)
report("equal weights in all ten, rebalanced every 21 days, minus buy and hold", diffs)
report("top 5 by 126-day return, minus buy and hold", diffs5)

# How often the sampler draws a strategy that holds all ten assets in equal weights.
panel, _ = generate_control(control, 7300001)
interpreter = Interpreter(truncate(panel, 800))
rng = random.Random(0)
n, flat_count = 4000, 0
for _ in range(n):
    weights = interpreter.target_weights(sample_strategy(rng))
    decided = weights[273:][~np.isnan(weights[273:]).all(axis=1)]
    if decided.size and np.allclose(decided, 0.1):
        flat_count += 1
print(
    f"sampler: {flat_count} of {n} draws hold all ten assets in equal weights ({flat_count / n:.1%}); "
    f"at least one in 40 draws: {1 - (1 - flat_count / n) ** 40:.2f}"
)
