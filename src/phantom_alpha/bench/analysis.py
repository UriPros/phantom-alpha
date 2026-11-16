"""Every number of the report, computed from the files of a benchmark run.

    analyse(directory) -> a JSON-compatible dict (stored as report.json)

It reads the attempt logs, freeze_manifest.json, validation.json, holdout.json
and control_analysis.json, and computes nothing from prices: the daily holdout
returns it resamples were stored by the holdout stage (D-65). The report
(bench/report.py) only formats what this module returns.

A run that has not been frozen yet (an exploratory run on protected data stops
after research) gets the research part only: how the attempts ended and the
best-so-far curves.

What is computed, per part (PLAN.md section 8.5):

    attempts          how the attempts of each system ended
    curves            best eligible research Sharpe after k attempts and after
                      t seconds: the median over the seeds, and each seed
    selected          per seed, what each system selected and its Sharpe ratio
                      on research, validation and holdout
    decay             the medians of those three, per system
    seed_spread       the spread of the holdout Sharpe across seeds, and a
                      bootstrap over seeds of its mean
    sharpe_intervals  a block-bootstrap interval for each selected strategy
    differences       system against system and against the baselines: the
                      mean difference in holdout Sharpe with two intervals,
                      one from resampling seeds and one from resampling days
                      (the same days for both sides: a paired bootstrap)
    rank_correlation  research against validation Sharpe across all candidates
    costs             the holdout Sharpe at the other cost levels

and for the no-alpha control part (PLAN.md section 8.6): the phantom-alpha
rate, the false-pass rate and the Sharpe inflation of each system.

Names. A "label" is what a row of the report is called: a system ("llm"), a
cut of the long random run ("random@llm": random search given the median
running time of the system "llm"), or a baseline.

A run that selected nothing holds cash. In every comparison and in the spread
across seeds it counts with a Sharpe ratio of 0 (summary.comparison_sharpe,
D-73), and the number of such runs is reported next to the result.

Time: no prices are held. Randomness: the bootstraps use the fixed seed of
BOOTSTRAP, so the same run directory gives the same report.
"""

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from phantom_alpha.agents.log import LOG_FILE, AttemptRecord, RunHeader, read_log
from phantom_alpha.bench.config import LLM_SYSTEMS, SYSTEM_RANDOM, SYSTEM_RANDOM_LONG
from phantom_alpha.bench.control import CONTROL_FILE
from phantom_alpha.bench.datasets import HOLDOUT, PERIODS, RESEARCH, VALIDATION
from phantom_alpha.bench.evaluate import BASELINES, BUY_AND_HOLD
from phantom_alpha.bench.freeze import FREEZE_FILE, HASH_KEY, file_sha256, read_manifest
from phantom_alpha.bench.protocol import (
    HOLDOUT_FILE,
    VALIDATION_FILE,
    ProtocolError,
    same_code,
)
from phantom_alpha.bench.stats import (
    percentile_interval,
    quantile,
    resampled_means,
    sharpe_rows,
    spearman,
    stationary_indices,
)
from phantom_alpha.bench.summary import (
    beats,
    best_so_far,
    comparison_sharpe,
    inflation,
    rate,
    status_counts,
    value_at,
)

REPORT_VERSION = 1
TIME_GRID_POINTS = 60  # where the best-so-far curve by time is read


@dataclass(frozen=True)
class BootstrapSettings:
    """How the intervals of the report are computed. Fixed in the code, so
    they are frozen with the git commit of the freeze.

    n_resamples    resamples per interval
    mean_block     mean block length in days of the main block bootstrap
    other_blocks   block lengths reported as a sensitivity check
    confidence     of every interval in the report
    seed           of every bootstrap
    """

    n_resamples: int = 2000
    mean_block: int = 21
    other_blocks: tuple[int, ...] = (10, 42)
    confidence: float = 0.95
    seed: int = 20261113


BOOTSTRAP = BootstrapSettings()


def time_matched_label(system: str) -> str:
    """The label of the long random run cut at the running time of `system`."""
    return f"{SYSTEM_RANDOM}@{system}"


def _number(value: float | None) -> float | None:
    """A float for JSON: None for a missing or undefined (NaN) value."""
    if value is None or math.isnan(value):
        return None
    return float(value)


def _median(values: Sequence[float | None]) -> float | None:
    """The median of the values that exist; None if there is none."""
    present = [value for value in values if value is not None and not math.isnan(value)]
    return float(statistics.median(present)) if present else None


def _median_never_falling(values: Sequence[float | None]) -> float | None:
    """The median of best-so-far values over the seeds, where a seed that has
    no eligible strategy yet counts as lower than every value.

    None while the middle seed (or one of the two middle seeds) has no value.
    Defined this way the median of curves that never fall never falls either.
    Taking the median of only the seeds that have a value would not do: the
    curve would drop whenever a seed found its first, modest strategy.

    Worked example: [0.5, None, 0.3] -> ordered None, 0.3, 0.5 -> 0.3;
    [0.5, None] -> None (one of the two middle values is missing).
    """
    if not values:
        return None
    present = sorted(value for value in values if value is not None)
    ordered: list[float | None] = [None] * (len(values) - len(present)) + list(present)
    lower, upper = ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]
    if lower is None or upper is None:
        return None
    return (lower + upper) / 2.0


# The order in which systems are listed when nothing else says: the common
# budget first, the long run last.
SYSTEM_ORDER = (SYSTEM_RANDOM, *LLM_SYSTEMS, SYSTEM_RANDOM_LONG)


# --- the research part: attempts and curves ------------------------------------------------------


def attempts_summary(runs: Sequence[Sequence[AttemptRecord]]) -> dict[str, Any]:
    """How the attempts of one system ended: per seed, and summed over the seeds."""
    per_seed = [status_counts(records) for records in runs]
    total = {name: sum(counts[name] for counts in per_seed) for name in per_seed[0]}
    return {
        "runs": len(runs),
        "attempts": sum(len(records) for records in runs),
        "total": total,
        "per_seed": per_seed,
    }


def curves_summary(
    runs: Sequence[Sequence[AttemptRecord]], by_attempt: bool = True
) -> dict[str, Any]:
    """The best-so-far curves of one system: by attempt and by running time.

    With `by_attempt` False the curve by attempt is left empty. That is for
    the long random run: it has tens of thousands of attempts, its attempt
    axis is not the one the systems share, and it belongs on the time axis.

    by attempt   entry k - 1 is the median over the seeds of the best eligible
                 research Sharpe after k attempts. A seed without an eligible
                 strategy yet counts as the lowest; the entry is None while
                 the middle seed has none (_median_never_falling).
    by time      the same, read at the moments of a grid that runs from the
                 first finished attempt of any seed to the end of the longest
                 run, evenly spaced on a logarithmic scale (random search
                 finishes an attempt in milliseconds, an agent in seconds).
    """
    curves = [best_so_far(records) for records in runs]
    times = [[record.timing.elapsed_s for record in records] for records in runs]
    longest = max(len(curve) for curve in curves)
    medians = [
        _median_never_falling(
            [curve[k] if k < len(curve) else curve[-1] for curve in curves if curve]
        )
        for k in range(longest if by_attempt else 0)
    ]
    seconds = [run[-1] for run in times if run]
    first = min((run[0] for run in times if run), default=0.0)
    last = max(seconds, default=0.0)
    grid: list[float] = []
    if last > 0.0:
        low = max(first, last / 1e6, 1e-6)
        ratio = last / low
        grid = [low * ratio ** (k / (TIME_GRID_POINTS - 1)) for k in range(TIME_GRID_POINTS)]
        grid[-1] = last  # exactly the end of the longest run, whatever the rounding
    by_time = [
        _median_never_falling(
            [value_at(run, curve, at) for run, curve in zip(times, curves, strict=True)]
        )
        for at in grid
    ]
    return {
        "by_attempt": {"median": medians, "seeds": curves if by_attempt else []},
        "by_time": {"grid": grid, "median": by_time},
        "run_seconds": seconds,
        "median_run_seconds": _median(seconds),
    }


# --- what was selected ---------------------------------------------------------------------------


def _sharpe(entry: Mapping[str, Any], cost: str, period: str) -> float | None:
    value = entry["metrics"][cost][period]["metrics"]["sharpe"]
    return None if value is None else float(value)


def labelled_entries(seed_entry: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The holdout entries of one seed by label: systems, cuts of the long run, baselines."""
    entries: dict[str, Mapping[str, Any]] = dict(seed_entry["systems"])
    for system, entry in seed_entry.get("time_matched", {}).items():
        entries[time_matched_label(system)] = entry
    entries.update(seed_entry["baselines"])
    return entries


def selected_table(
    seeds: Sequence[Mapping[str, Any]], cost: str
) -> dict[str, list[dict[str, Any]]]:
    """Per label, per seed: what was selected and its Sharpe ratio on the three periods.

    For a baseline "attempt" is None and "selected" is True: it is always held.
    """
    table: dict[str, list[dict[str, Any]]] = {}
    for seed_entry in seeds:
        for label, entry in labelled_entries(seed_entry).items():
            is_baseline = label in BASELINES
            row = {
                "seed": seed_entry["seed"],
                "attempt": None if is_baseline else entry["selected"],
                "selected": is_baseline or entry["selected"] is not None,
            }
            for period in PERIODS:
                row[period] = _sharpe(entry, cost, period)
            table.setdefault(label, []).append(row)
    return table


def decay_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The medians, over the seeds that selected a strategy, of its Sharpe
    ratio on research, validation and holdout."""
    chosen = [row for row in rows if row["selected"]]
    summary: dict[str, Any] = {"seeds": len(rows), "selected": len(chosen)}
    for period in PERIODS:
        summary[period] = _median([row[period] for row in chosen])
    return summary


def seed_spread(rows: Sequence[Mapping[str, Any]], settings: BootstrapSettings) -> dict[str, Any]:
    """The spread of the holdout Sharpe across seeds, and a bootstrap of its mean.

    A seed that selected nothing counts as 0. This says how repeatable a
    system is on this one market history, not how it would do on another.
    """
    values = [comparison_sharpe(row[HOLDOUT]) for row in rows]
    means = resampled_means(values, settings.n_resamples, settings.seed)
    low, high = percentile_interval(means.tolist(), settings.confidence)
    return {
        "seeds": len(values),
        "selected": sum(1 for row in rows if row["selected"]),
        "min": min(values),
        "q1": quantile(values, 0.25),
        "median": quantile(values, 0.5),
        "q3": quantile(values, 0.75),
        "max": max(values),
        "mean": sum(values) / len(values),
        "mean_low": low,
        "mean_high": high,
    }


# --- resampling days -----------------------------------------------------------------------------


class DayResampler:
    """Block-bootstrap Sharpe ratios of return series, with the same days for every series.

    One matrix of day numbers per (number of days, block length), drawn once
    from the settings' seed and reused for every series of that length. Two
    series resampled through the same object are therefore resampled on the
    same days, which is what makes a comparison between them paired.
    """

    def __init__(self, settings: BootstrapSettings) -> None:
        self._settings = settings
        self._indices: dict[tuple[int, int], NDArray[np.int64]] = {}

    def sharpes(self, returns: Sequence[float], block: int) -> NDArray[np.float64]:
        """The Sharpe ratio of each resample of `returns`; 0 where it is undefined (cash)."""
        series = np.asarray(returns, dtype=np.float64)
        key = (series.shape[0], block)
        if key not in self._indices:
            self._indices[key] = stationary_indices(
                series.shape[0], self._settings.n_resamples, block, self._settings.seed
            )
        resampled = sharpe_rows(series[self._indices[key]])
        # An undefined Sharpe (a run in cash) enters comparisons as 0 (D-73).
        return np.where(np.isnan(resampled), 0.0, resampled)


def sharpe_interval(
    returns: Sequence[float],
    sharpe: float | None,
    resampler: DayResampler,
    settings: BootstrapSettings,
) -> dict[str, Any]:
    """The holdout Sharpe of one strategy with a block-bootstrap interval at
    the main block length and at the others."""
    result: dict[str, Any] = {"sharpe": _number(sharpe), "blocks": {}}
    for block in (settings.mean_block, *settings.other_blocks):
        low, high = percentile_interval(
            resampler.sharpes(returns, block).tolist(), settings.confidence
        )
        result["blocks"][str(block)] = [low, high]
    return result


def difference(
    first: str,
    second: str,
    seeds: Sequence[Mapping[str, Any]],
    cost: str,
    resampler: DayResampler,
    settings: BootstrapSettings,
    secondary: bool = False,
) -> dict[str, Any]:
    """`first` minus `second`: the mean over the seeds of the difference in
    holdout Sharpe, with two intervals.

    seeds interval   resample the seeds: how much would the mean difference
                     move with other runs of the same systems on this history?
    days interval    resample the days, the same days for both sides and for
                     every seed: how much would it move over another stretch
                     of market history? Given at each block length.

    `distinguishable` is True only if the seeds interval and the days interval
    at the main block length both exclude zero. The two labels are compared
    seed by seed: seed i of one against seed i of the other, on the same data.
    """
    pairs = [(labelled_entries(entry)[first], labelled_entries(entry)[second]) for entry in seeds]
    per_seed = [
        comparison_sharpe(_sharpe(a, cost, HOLDOUT)) - comparison_sharpe(_sharpe(b, cost, HOLDOUT))
        for a, b in pairs
    ]
    mean = sum(per_seed) / len(per_seed)
    seed_means = resampled_means(per_seed, settings.n_resamples, settings.seed)
    seeds_low, seeds_high = percentile_interval(seed_means.tolist(), settings.confidence)

    days: dict[str, list[float]] = {}
    for block in (settings.mean_block, *settings.other_blocks):
        total = np.zeros(settings.n_resamples)
        for a, b in pairs:
            total += resampler.sharpes(a["holdout_returns"], block)
            total -= resampler.sharpes(b["holdout_returns"], block)
        low, high = percentile_interval((total / len(pairs)).tolist(), settings.confidence)
        days[str(block)] = [low, high]
    main_low, main_high = days[str(settings.mean_block)]

    def excludes_zero(low: float, high: float) -> bool:
        return low > 0.0 or high < 0.0

    def nothing(side: int) -> int:
        return sum(
            1 for pair in pairs if "selected" in pair[side] and pair[side]["selected"] is None
        )

    return {
        "first": first,
        "second": second,
        "secondary": secondary,
        "seeds": len(pairs),
        "per_seed": per_seed,
        "mean": mean,
        "seeds_interval": [seeds_low, seeds_high],
        "days_interval": days,
        "first_selected_nothing": nothing(0),
        "second_selected_nothing": nothing(1),
        "distinguishable": excludes_zero(seeds_low, seeds_high)
        and excludes_zero(main_low, main_high),
    }


def comparisons(systems: Sequence[str], matched: Sequence[str]) -> list[tuple[str, str, bool]]:
    """Which differences the report shows: (first, second, secondary).

    Fixed here, before any result, so that the number of comparisons is known
    and stated (PLAN.md section 8.5):
        each LLM system against random search with the same budget;
        the reflecting agent against the plain agent;
        every system against each baseline;
        and, as the secondary analysis, each LLM system against the long
        random run cut at that system's running time.
    """
    pairs: list[tuple[str, str, bool]] = []
    agents = [system for system in systems if system in LLM_SYSTEMS]
    if SYSTEM_RANDOM in systems:
        pairs += [(system, SYSTEM_RANDOM, False) for system in agents]
    if len(agents) == 2:
        pairs.append((agents[1], agents[0], False))
    pairs += [(system, baseline, False) for system in systems for baseline in BASELINES]
    pairs += [(system, time_matched_label(system), True) for system in agents if system in matched]
    return pairs


# --- research against validation -----------------------------------------------------------------


def rank_correlation(runs: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Spearman's correlation of research and validation Sharpe across the
    candidates of each run, and its median over the seeds.

    `runs` holds, per seed, the candidates of validation.json. A candidate
    enters only if both Sharpe ratios are defined. Near zero means the
    research ranking said little about the validation ranking.
    """
    per_seed: list[float | None] = []
    counts = []
    for candidates in runs:
        pairs = [
            (item[RESEARCH]["metrics"]["sharpe"], item[VALIDATION]["metrics"]["sharpe"])
            for item in candidates
        ]
        defined = [(x, y) for x, y in pairs if x is not None and y is not None]
        counts.append(len(defined))
        rho = spearman([x for x, _ in defined], [y for _, y in defined])
        per_seed.append(_number(rho))
    return {"per_seed": per_seed, "candidates": counts, "median": _median(per_seed)}


# --- the no-alpha control ------------------------------------------------------------------------


def _spread(values: Sequence[float]) -> dict[str, Any]:
    """How many values, their median, the smallest and the largest."""
    return {
        "seeds": len(values),
        "median": _median(values),
        "min": min(values, default=None),
        "max": max(values, default=None),
    }


def control_summary(
    seeds: Sequence[Mapping[str, Any]],
    cost: str,
    true_sharpe: Mapping[str, Mapping[str, Any]],
    true_baseline: float | None,
    confidence: float,
) -> dict[str, Any]:
    """The quantities of the control, per label (PLAN.md section 8.6).

    phantom_alpha   the share of seeds whose selected strategy has a higher
                    RESEARCH Sharpe than buy and hold on the same market.
                    Every such case is a false discovery.
    false_pass      the same on the HOLDOUT: what the protocol let through.
    inflation       research Sharpe minus true Sharpe of the selected
                    strategy: median, smallest and largest over the seeds
                    that selected one.
    edge_inflation  the same for the strategy's EDGE over buy and hold:
                    (research Sharpe - buy and hold's research Sharpe) minus
                    (true Sharpe - buy and hold's true Sharpe). The plain
                    inflation also contains the luck of the one market the
                    search ran on, which lifts or lowers every strategy and
                    the baseline alike; this number leaves that out (D-74).

    `true_sharpe` maps a canonical hash to the stored TrueSharpe of that
    strategy, `true_baseline` is the true Sharpe of buy and hold. A seed that
    selected nothing counts in both rates as "no" and has no inflation.
    """
    summary: dict[str, Any] = {}
    labels = [label for label in labelled_entries(seeds[0]) if label not in BASELINES]
    for label in labels:
        phantom, passed, inflations, edges = [], [], [], []
        for seed_entry in seeds:
            entry = labelled_entries(seed_entry)[label]
            baseline = seed_entry["baselines"][BUY_AND_HOLD]
            chosen = entry["selected"] is not None
            research = _sharpe(entry, cost, RESEARCH) if chosen else None
            holdout = _sharpe(entry, cost, HOLDOUT) if chosen else None
            baseline_research = _sharpe(baseline, cost, RESEARCH)
            phantom.append(beats(research, baseline_research))
            passed.append(beats(holdout, _sharpe(baseline, cost, HOLDOUT)))
            truth = true_sharpe.get(entry["canonical_hash"], {}).get("mean") if chosen else None
            gap = inflation(research, truth)
            if gap is not None:
                inflations.append(gap)
            # The edge over buy and hold: as reported by the search, and in truth.
            reported_edge = inflation(research, baseline_research)
            true_edge = inflation(truth, true_baseline)
            edge_gap = inflation(reported_edge, true_edge)
            if edge_gap is not None:
                edges.append(edge_gap)
        summary[label] = {
            "seeds": len(seeds),
            "selected": sum(
                1 for entry in seeds if labelled_entries(entry)[label]["selected"] is not None
            ),
            "phantom_alpha": asdict(rate(phantom, confidence)),
            "false_pass": asdict(rate(passed, confidence)),
            "inflation": _spread(inflations),
            "edge_inflation": _spread(edges),
        }
    return summary


def reference_summary(
    markets: Sequence[Mapping[str, Any]], group: int, confidence: float
) -> dict[str, Any]:
    """Random search on the reference markets: the two rates over all of them,
    and how much they move between disjoint groups of `group` markets (the
    number of seeds of the benchmark). Markets left over after the last full
    group are in the overall rates and in no group.
    """
    phantom = [beats(m[RESEARCH]["selected"], m[RESEARCH]["buy_and_hold"]) for m in markets]
    passed = [beats(m[HOLDOUT]["selected"], m[HOLDOUT]["buy_and_hold"]) for m in markets]

    def by_group(flags: Sequence[bool]) -> dict[str, Any]:
        shares = [
            sum(flags[start : start + group]) / group
            for start in range(0, len(flags) - group + 1, group)
        ]
        if not shares:
            return {"groups": 0, "min": None, "median": None, "max": None}
        return {
            "groups": len(shares),
            "min": min(shares),
            "median": float(statistics.median(shares)),
            "max": max(shares),
        }

    return {
        "markets": len(markets),
        "selected": sum(1 for m in markets if m["selected"] is not None),
        "group_size": group,
        "phantom_alpha": {**asdict(rate(phantom, confidence)), "by_group": by_group(phantom)},
        "false_pass": {**asdict(rate(passed, confidence)), "by_group": by_group(passed)},
    }


# --- reading a run directory ---------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return content


def _seed_number(path: Path) -> int:
    return int(path.parent.name.removeprefix("seed-"))


def find_logs(directory: Path) -> dict[str, dict[str, list[Path]]]:
    """The attempt logs under a run directory: part -> system -> paths, by seed number.

    Found by their place, <part>/<system>/seed-<n>/attempts.jsonl. The
    reference of the control analysis lives one level deeper and is not found.
    """
    found: dict[str, dict[str, list[Path]]] = {}
    for path in sorted(
        directory.glob(f"*/*/seed-*/{LOG_FILE}"), key=lambda p: (p.parts[-4:-2], _seed_number(p))
    ):
        part, system = path.parts[-4], path.parts[-3]
        found.setdefault(part, {}).setdefault(system, []).append(path)
    return found


def _model_facts(headers: Sequence[RunHeader]) -> dict[str, Any] | None:
    """What the run headers say about the model, from the first LLM run.

    The client's own settings (model name, digest, server version, request
    settings) and the proposer's, without the text of the system prompt, which
    is long and is identified by its hash.
    """
    for header in headers:
        if header.system not in LLM_SYSTEMS:
            continue
        facts: dict[str, Any] = {}
        client = header.proposer.get("client")
        sources = [client if isinstance(client, Mapping) else {}, header.proposer]
        for source in sources:
            for name, value in source.items():
                # Left out: the long prompt text, and what belongs to one
                # system and not to the model (whether it reflects).
                if name in ("system_prompt", "reflect", "notes_limit"):
                    continue
                if isinstance(value, str | int | float | bool):
                    facts[name] = value
        return facts
    return None


def analyse(
    directory: Path,
    settings: BootstrapSettings = BOOTSTRAP,
    report_commit: str | None = None,
) -> dict[str, Any]:
    """Every number of the report for the run in `directory`.

    `report_commit` is the commit of the code that is making the report (only
    cli.py asks git). It is recorded, with whether it is the code the run was
    made with: the statistics are frozen with the run's commit, and a report
    made by other code has to say so. None means "not recorded" (the demo,
    whose files must not depend on what is checked out).

    ProtocolError if the directory holds no attempt log, or if a file does
    not belong to the freeze that is stored there.
    """
    logs = find_logs(directory)
    if not logs:
        raise ProtocolError(f"{directory} holds no attempt log: it is not a benchmark run")
    manifest = None
    if (directory / FREEZE_FILE).exists():
        manifest = read_manifest(directory / FREEZE_FILE)
        frozen = {(run["part"], run["system"], run["seed"]): run for run in manifest["runs"]}

    part_names = list(logs)
    if manifest is not None:  # the order of the configuration, not of the alphabet
        part_names = [part["name"] for part in manifest["config"]["parts"]]

    headers: list[RunHeader] = []
    research: dict[str, dict[str, Any]] = {}
    for part in part_names:
        research[part] = {"attempts": {}, "curves": {}, "seeds": [], "datasets": []}
        found = logs.get(part, {})
        ordered = [system for system in SYSTEM_ORDER if system in found]
        ordered += [system for system in found if system not in SYSTEM_ORDER]
        for system in ordered:
            paths = found[system]
            runs = []
            for path in paths:
                header, records = read_log(path)
                if manifest is not None:
                    recorded = frozen.get((part, system, header.seed))
                    if recorded is None or recorded["log_sha256"] != file_sha256(path):
                        raise ProtocolError(f"{path} is not the log that was frozen")
                headers.append(header)
                runs.append(records)
                if header.dataset_version not in research[part]["datasets"]:
                    research[part]["datasets"].append(header.dataset_version)
            research[part]["seeds"] = [_seed_number(path) for path in paths]
            if any(runs):
                research[part]["attempts"][system] = attempts_summary(runs)
                research[part]["curves"][system] = curves_summary(
                    runs, by_attempt=system != SYSTEM_RANDOM_LONG
                )

    first = headers[0]
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "run": {
            "name": directory.name if manifest is None else manifest["run_id"],
            "kind": first.kind,
            "frozen": manifest is not None,
            "freeze_sha256": None if manifest is None else manifest[HASH_KEY],
            "code_version": first.code_version,
            "git_commit": first.git_commit,
            "environment": None if first.environment is None else dict(first.environment),
            "dsl_version": first.dsl_version,
            "model": _model_facts(headers),
            "eligibility": asdict(first.eligibility),
            "cost_bps": first.commission_bps + first.slippage_bps,
        },
        "settings": asdict(settings),
        "parts": [],
        "control": None,
        "comparisons": 0,
    }
    if manifest is not None:
        report["run"]["selection_rule"] = manifest["selection_rule"]
        report["run"]["config"] = manifest["config"]
        report["run"]["prompt_version"] = manifest["prompt_version"]
        report["run"]["sampler_version"] = manifest["sampler_version"]
        report["run"]["frozen_utc"] = manifest.get("timing", {}).get("frozen_utc")
    # The code the run names: the commit of the freeze, or of the first run
    # while nothing is frozen. `same_code` is None when there is nothing to
    # compare: the run names no commit, or the report's was not recorded.
    run_commit = first.git_commit if manifest is None else manifest["git_commit"]
    report["run"]["report_commit"] = report_commit
    report["run"]["same_code"] = (
        None if report_commit is None else same_code(run_commit, report_commit)
    )

    validation = holdout = None
    if manifest is not None and (directory / HOLDOUT_FILE).exists():
        validation = _load_json(directory / VALIDATION_FILE)
        holdout = _load_json(directory / HOLDOUT_FILE)
        for name, content in ((VALIDATION_FILE, validation), (HOLDOUT_FILE, holdout)):
            if content.get(HASH_KEY) != manifest[HASH_KEY]:
                raise ProtocolError(f"{directory / name} belongs to another freeze")
    report["run"]["evaluated"] = holdout is not None

    resampler = DayResampler(settings)
    for part in part_names:
        entry: dict[str, Any] = {"name": part, **research[part]}
        if holdout is not None and validation is not None and manifest is not None:
            cost = holdout["cost_bps"]
            seeds = holdout["parts"][part]["seeds"]
            validated = validation["parts"][part]["seeds"]
            systems = list(manifest["config"]["systems"])
            matched = list(seeds[0].get("time_matched", {}))
            table = selected_table(seeds, cost)
            entry["selected"] = table
            entry["decay"] = {label: decay_summary(rows) for label, rows in table.items()}
            entry["seed_spread"] = {
                label: seed_spread(rows, settings)
                for label, rows in table.items()
                if label not in BASELINES
            }
            entry["sharpe_intervals"] = {
                label: [
                    sharpe_interval(
                        labelled_entries(seed_entry)[label]["holdout_returns"],
                        _sharpe(labelled_entries(seed_entry)[label], cost, HOLDOUT),
                        resampler,
                        settings,
                    )
                    for seed_entry in seeds
                ]
                for label in table
            }
            pairs = comparisons(systems, matched)
            entry["differences"] = [
                difference(a, b, seeds, cost, resampler, settings, secondary)
                for a, b, secondary in pairs
            ]
            report["comparisons"] += len(pairs)
            entry["rank_correlation"] = {
                system: rank_correlation(
                    [seed_entry["systems"][system]["candidates"] for seed_entry in validated]
                )
                for system in systems
            }
            entry["costs"] = {
                label: {
                    level: _median(
                        [
                            comparison_sharpe(_sharpe(labelled_entries(e)[label], level, HOLDOUT))
                            for e in seeds
                        ]
                    )
                    for level in labelled_entries(seeds[0])[label]["metrics"]
                }
                for label in table
            }
            if matched:
                entry["time_matched"] = {
                    system: {
                        "limit_s": seeds[0]["time_matched"][system]["limit_s"],
                        "attempts": [e["time_matched"][system]["attempts"] for e in seeds],
                        "exhausted": sum(
                            1 for e in seeds if e["time_matched"][system]["exhausted"]
                        ),
                        "budget": manifest["config"].get("time_matched_attempts"),
                    }
                    for system in matched
                }
        report["parts"].append(entry)

    wanted = None if manifest is None else manifest["config"].get("control_analysis")
    if holdout is not None and wanted is not None and (directory / CONTROL_FILE).exists():
        stored = _load_json(directory / CONTROL_FILE)
        if stored.get(HASH_KEY) != holdout[HASH_KEY]:
            raise ProtocolError(f"{directory / CONTROL_FILE} belongs to another freeze")
        seeds = holdout["parts"][wanted["part"]]["seeds"]
        report["control"] = {
            "part": wanted["part"],
            "seeds": len(seeds),
            "systems": control_summary(
                seeds,
                holdout["cost_bps"],
                stored["true_sharpe"]["strategies"],
                stored["true_sharpe"][BUY_AND_HOLD]["mean"],
                settings.confidence,
            ),
            "true_sharpe": {
                "paths": stored["true_sharpe"]["paths"],
                BUY_AND_HOLD: stored["true_sharpe"][BUY_AND_HOLD],
            },
            "reference": reference_summary(
                stored["reference"]["markets"], len(seeds), settings.confidence
            ),
        }
    return report
