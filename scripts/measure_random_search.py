"""How many attempts of random search fit into a given running time?

The time-matched analysis (PLAN.md section 7.4, bench/timematch.py) cuts a long
random-search run at the running time of the LLM agents. Its budget has to be
chosen before the run, from speed alone. This script measures the speed: it
runs the real research loop (sampling, validation, both duplicate checks,
backtest, scoring, one log line pushed to the disk per attempt) on a no-alpha
market with the shape of the real research data, and prints the running time
after every few thousand attempts.

The market is generated from a DEVELOPMENT seed: it is not one of the final
control realisations and not real data.

    uv run python scripts/measure_random_search.py --attempts 40000 --out <dir> > <file>.json
"""

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from phantom_alpha import __version__
from phantom_alpha.agents.evaluator import ResearchEvaluator
from phantom_alpha.agents.log import LOG_FILE, RunHeader, open_log, read_log
from phantom_alpha.agents.loop import run_research
from phantom_alpha.agents.random_search import RandomProposer, random_settings
from phantom_alpha.bench.summary import status_counts
from phantom_alpha.data.panel import truncate
from phantom_alpha.data.splits import IndexRange
from phantom_alpha.data.synthetic import generate_panel, no_alpha_params
from phantom_alpha.dsl.spec import DSL_VERSION
from phantom_alpha.engine.costs import DEFAULT_COSTS

# The shape of the real dataset (configs/control.toml).
N_ASSETS, TOTAL_DAYS, RESEARCH_END, WARMUP = 10, 5283, 3021, 273
DEVELOPMENT_SEED = 4242


class Clock:
    """The real clock (a script, like cli.py, may read it)."""

    def utc_now(self) -> str:
        return datetime.now(UTC).isoformat(timespec="milliseconds")

    def seconds(self) -> float:
        return time.perf_counter()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attempts", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=2_500, help="report after this many attempts")
    parser.add_argument("--out", type=Path, required=True, help="directory for the attempt log")
    args = parser.parse_args()

    research = IndexRange(WARMUP, RESEARCH_END)
    panel = truncate(
        generate_panel(no_alpha_params(N_ASSETS, TOTAL_DAYS), DEVELOPMENT_SEED), RESEARCH_END
    )
    evaluator = ResearchEvaluator(panel, research, DEFAULT_COSTS)
    header = RunHeader(
        run_id="measure_random_search",
        kind="exploratory",
        system="random_long",
        seed=args.seed,
        n_attempts=args.attempts,
        dataset_version=f"development-control-s{DEVELOPMENT_SEED}",
        dataset_content_sha256="not recorded: a timing measurement",
        dataset_file_sha256="generated",
        panel_days=evaluator.n_days,
        n_assets=evaluator.n_assets,
        research_start=research.start,
        research_end=research.end,
        commission_bps=DEFAULT_COSTS.commission_bps,
        slippage_bps=DEFAULT_COSTS.slippage_bps,
        eligibility=evaluator.rule,
        dsl_version=DSL_VERSION,
        proposer=random_settings(),
        code_version=__version__,
        git_commit=None,
    )
    path = args.out / LOG_FILE
    clock = Clock()
    with open_log(path, header, clock) as log:
        run_research(RandomProposer(args.seed), evaluator, log, clock)

    _header, records = read_log(path)
    points = [
        {
            "attempts": count,
            "elapsed_s": round(records[count - 1].timing.elapsed_s, 2),
            **{
                name: value
                for name, value in status_counts(records[:count]).items()
                if name in ("ok", "duplicate_canonical", "duplicate_behaviour", "eligible")
            },
        }
        for count in range(args.every, len(records) + 1, args.every)
    ]
    json.dump(
        {
            "what": "running time of random search (the full research loop) by number of attempts",
            "market": f"no-alpha, real shape ({N_ASSETS} assets, {RESEARCH_END} research days), "
            f"development seed {DEVELOPMENT_SEED}",
            "search_seed": args.seed,
            "machine": platform.platform(),
            "python": sys.version.split()[0],
            "measured_utc": clock.utc_now(),
            "points": points,
        },
        sys.stdout,
        indent=1,
    )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
