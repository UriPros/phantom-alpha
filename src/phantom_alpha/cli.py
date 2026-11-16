"""Command-line entry point: the `phantom-alpha` command.

Each milestone adds its own subcommand here (PLAN.md section 10). A subcommand
is only added once the code behind it exists, so `--help` never lists something
that does not work.

This module is deliberately thin: it parses arguments, calls into the layers
below and prints. It is also the only place that reads the clock (for the
"created" timestamp of a snapshot and the "timing" entries of an attempt log)
and the only place that asks git which commit the code is at, so everything
below stays deterministic. tests/test_architecture.py enforces the clock rule.
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any

from phantom_alpha import __version__
from phantom_alpha.agents.evaluator import ResearchEvaluator
from phantom_alpha.agents.llm import LLMClient, LLMResponse, LLMUnavailableError, Message
from phantom_alpha.agents.llm_config import load_llm_config
from phantom_alpha.agents.llm_proposer import LLMProposer
from phantom_alpha.agents.log import (
    LOG_FILE,
    AttemptRecord,
    LogError,
    RunHeader,
    open_log,
    read_log,
)
from phantom_alpha.agents.loop import run_research
from phantom_alpha.agents.mock_llm import DEMO_FAULTS, MockLLM
from phantom_alpha.agents.ollama import OllamaClient
from phantom_alpha.agents.prompts import TaskFacts
from phantom_alpha.agents.random_search import SYSTEM_NAME as RANDOM_SYSTEM
from phantom_alpha.agents.random_search import RandomProposer, random_settings
from phantom_alpha.agents.types import STATUSES, Proposer
from phantom_alpha.bench.analysis import analyse
from phantom_alpha.bench.archive import write_archive
from phantom_alpha.bench.config import (
    MOCK_LLM,
    BenchmarkConfig,
    config_from_json,
    load_benchmark_config,
)
from phantom_alpha.bench.control import control_analysis
from phantom_alpha.bench.datasets import HOLDOUT, RESEARCH, VALIDATION, DataSource
from phantom_alpha.bench.freeze import (
    FREEZE_FILE,
    HASH_KEY,
    FreezeError,
    read_manifest,
    write_atomically,
)
from phantom_alpha.bench.ledger import LedgerError
from phantom_alpha.bench.protocol import (
    EXPLORATORY,
    FINAL,
    HOLDOUT_FILE,
    Benchmark,
    ProtocolError,
    expected_runs,
    freeze_stage,
    holdout_stage,
    protected_datasets,
    research_stage,
    same_code,
    validation_stage,
)
from phantom_alpha.bench.report import render
from phantom_alpha.bench.selection import SELECTION_V1
from phantom_alpha.bench.systems import LLMSettings
from phantom_alpha.data.config import ConfigError, load_control, load_universe
from phantom_alpha.data.control import ControlMismatchError, build_control
from phantom_alpha.data.crosscheck import ReturnComparison, compare_tables, compare_with_csv_dir
from phantom_alpha.data.demo import DEMO_SPLIT_LENGTHS, demo_dir
from phantom_alpha.data.panel import PricePanel, truncate
from phantom_alpha.data.quality import QualityReport, quality_report
from phantom_alpha.data.snapshot import (
    DatasetManifest,
    SnapshotError,
    SnapshotExistsError,
    SnapshotMeta,
    canonical_table,
    content_sha256,
    list_snapshots,
    load_snapshot,
    load_snapshot_dir,
    load_snapshot_table,
    snapshot_dir,
    table_to_panel,
    version_name,
    write_snapshot,
)
from phantom_alpha.data.sources import (
    DownloadError,
    fetch_yahoo,
    library_versions,
    split_vendor_column,
)
from phantom_alpha.data.splits import IndexRange, Splits, make_splits, make_splits_from_lengths
from phantom_alpha.dsl.canonical import canonical_hash, canonicalize, expression_size
from phantom_alpha.dsl.interpret import behaviour_hash, to_target_weights
from phantom_alpha.dsl.reference import reference_markdown
from phantom_alpha.dsl.spec import DSL_VERSION, spec_text
from phantom_alpha.dsl.validate import validate
from phantom_alpha.engine.backtest import BacktestResult, run_backtest
from phantom_alpha.engine.baselines import buy_and_hold, xs_momentum
from phantom_alpha.engine.costs import CostModel
from phantom_alpha.engine.scoring import Score, score

DEFAULT_ROOT = Path("data")
DEFAULT_RUNS = Path("runs")
# The ledger of the final runs. It is committed: one line when a final run
# begins a search on protected data, one when validation results are written,
# one per holdout evaluation (bench/ledger.py).
DEFAULT_LEDGER = Path("results") / "holdout_ledger.jsonl"
RUN_LEDGER = "holdout_ledger.jsonl"  # an exploratory run keeps its ledger in its own directory
STAGES = ("research", "freeze", "validation", "holdout")
DEFAULT_RESULTS = Path("results")


def _now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class SystemClock:
    """The real clock, handed to the research loop (agents.types.Clock).

    It lives here because this module is the only one allowed to read the
    time. Tests pass a fake clock instead and get the same log twice.
    """

    def utc_now(self) -> str:
        return datetime.now(UTC).isoformat(timespec="milliseconds")

    def seconds(self) -> float:
        # perf_counter is a clock that only moves forward and is not changed
        # when the system time is corrected: the right one for durations.
        return time.perf_counter()


class DemoClock:
    """A simulated clock for the offline demo: it moves one millisecond every time it is read.

    Why not the real clock. The demo has to give the same numbers every time
    and on every machine (PLAN.md, milestone M9), and one part of the
    benchmark depends on running times: the time-matched random search. With
    this clock a "running time" is a count of clock readings, so it repeats
    exactly. The moments it reports are made up and look it: they start on
    2000-01-01.
    """

    def __init__(self) -> None:
        self._milliseconds = 0

    def seconds(self) -> float:
        self._milliseconds += 1
        return self._milliseconds / 1000.0

    def utc_now(self) -> str:
        self._milliseconds += 1
        moment = datetime(2000, 1, 1, tzinfo=UTC) + timedelta(milliseconds=self._milliseconds)
        return moment.isoformat(timespec="milliseconds")

    def advance(self, milliseconds: int) -> None:
        """Let simulated time pass without a reading."""
        self._milliseconds += milliseconds


class SlowMock:
    """The mock model with a made-up latency: every call moves the demo clock forward.

    A real model takes seconds per call and random search milliseconds per
    attempt. Without a latency the demo's "agents" would be as fast as random
    search and the time-matched analysis would have nothing to cut. This is a
    structural stand-in (it has the methods of agents.llm.LLMClient) and it
    changes no reply: the strategies are the mock model's.
    """

    def __init__(self, client: LLMClient, clock: DemoClock, milliseconds: int) -> None:
        self._client = client
        self._clock = clock
        self._milliseconds = milliseconds

    def chat(
        self,
        messages: Sequence[Message],
        *,
        seed: int,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
    ) -> LLMResponse:
        self._clock.advance(self._milliseconds)
        return self._client.chat(
            messages,
            seed=seed,
            temperature=temperature,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )

    def settings(self) -> dict[str, object]:
        return dict(self._client.settings())

    def prompt_limit(self, max_tokens: int) -> int:
        return self._client.prompt_limit(max_tokens)


# What a result depends on: the source, the configurations and the pinned
# dependencies. Documentation, tests and results/ are not code (D-81).
CODE_PATHS = ("src", "configs", "pyproject.toml", "uv.lock")


def code_commit(directory: Path) -> str | None:
    """The commit of the code in the repository that holds `directory`.

    It is the newest commit that changed one of CODE_PATHS, with "-dirty"
    appended if one of them has a change that is not committed (an untracked
    file counts). None if git is not installed, `directory` is not inside a
    repository, or no commit touches those paths.

    Why not simply the commit that is checked out. A final run writes its
    ledger line into results/, and the ledger and PROGRESS.md are committed
    while a benchmark is under way. If those counted, the "code" would change
    between the research and the report without one line of code changing,
    and the freeze could not hold a run to its code. Checking out the commit
    named here gives exactly the code that ran.

    (In a clone without history, as on the CI machine, the only commit there
    is touches every path, so the answer is that commit.)
    """

    def git(where: str, *arguments: str) -> str:
        completed = subprocess.run(
            ["git", "-C", where, *arguments],
            capture_output=True,
            text=True,
            check=True,  # raise CalledProcessError on a non-zero exit status
            timeout=10,
        )
        return completed.stdout.strip()

    try:
        root = git(str(directory), "rev-parse", "--show-toplevel")
        commit = git(root, "log", "-1", "--format=%H", "--", *CODE_PATHS)
        dirty = git(root, "status", "--porcelain", "--", *CODE_PATHS) != ""
    except (OSError, subprocess.SubprocessError):
        return None
    if not commit:
        return None
    return f"{commit}-dirty" if dirty else commit


def _environment() -> dict[str, str]:
    """What the code runs on, for the header of every run.

    The lockfile pins numpy and uv pins Python, so these should never differ
    from what the commit says; recording them turns "should" into something
    that can be read off a result. The platform is the operating system and
    the processor, e.g. "macOS-27.0.1-arm64-arm-64bit".
    """
    return {
        "python": platform.python_version(),
        "numpy": metadata.version("numpy"),
        "platform": platform.platform(),
    }


def _git_commit() -> str | None:
    """The commit of the code that is running (code_commit of this package).

    It goes into the header of every run, so a result can be traced to the
    code that produced it.
    """
    return code_commit(Path(__file__).resolve().parent)


def _dataset_dir(name: str, root: Path) -> Path:
    """'demo' is the dataset bundled with the package; anything else is a version under root."""
    return demo_dir() if name == "demo" else snapshot_dir(root, name)


def _print_manifest(manifest: DatasetManifest) -> None:
    print(f"dataset version  {manifest.dataset_version}")
    print(f"kind / source    {manifest.kind} / {manifest.source}")
    print(f"assets           {len(manifest.assets)}: {', '.join(manifest.assets)}")
    print(f"dates            {manifest.n_dates}: {manifest.first_date} .. {manifest.last_date}")
    print(f"created (UTC)    {manifest.created_utc}")
    print(f"content sha256   {manifest.content_sha256}")
    print(f"file sha256      {manifest.file_sha256}")


def _print_splits(splits: Splits, dates: list[str]) -> None:
    print(f"warm-up          rows 0..{splits.warmup - 1} (never scored)")
    for name, rows in (
        ("research", splits.research),
        ("validation", splits.validation),
        ("holdout", splits.holdout),
    ):
        first, last = dates[rows.start], dates[rows.end - 1]
        print(f"{name:<16} {rows.n_days} days: {first} .. {last}")


def _print_quality(report: QualityReport) -> None:
    def total(field: str) -> str:
        values = [getattr(asset, field) for asset in report.assets]
        return "not checked" if None in values else str(sum(values))

    print("quality checks (count of suspicious rows over all assets):")
    print(f"  high/low inconsistent with open/close   {total('ohlc_violations')}")
    print(f"  adjustment factor decreasing            {total('factor_decreases')}")
    print(f"  return differing from the vendor's      {total('vendor_return_mismatches')}")
    largest = [a.max_vendor_return_difference for a in report.assets]
    if None not in largest:
        print(f"  largest such difference (daily return)  {max(v or 0.0 for v in largest):.2e}")
    print(f"  zero-volume days                        {total('zero_volume_days')}")
    print(f"  close repeated from the previous day    {total('repeated_closes')}")
    print(f"  daily total returns beyond +-15%: {len(report.large_moves)}")
    for day, asset, value in report.large_moves:
        print(f"    {day} {asset} {value:+.1%}")
    print(f"  calendar gaps longer than 4 days: {len(report.calendar_gaps)}")
    for previous, day, length in report.calendar_gaps:
        print(f"    {previous} -> {day} ({length} days)")


def _print_comparisons(comparisons: list[ReturnComparison], tolerance: float) -> None:
    print(
        f"{'asset':<8}{'common days':>12}{'max |diff|':>13}{'over ' + format(tolerance, 'g'):>14}"
    )
    for item in comparisons:
        print(
            f"{item.asset:<8}{item.n_common_days:>12}"
            f"{item.max_abs_difference:>13.6f}{item.n_over_tolerance:>14}"
        )
        for day, first, second in item.worst:
            print(f"    {day}: {first:+.5f} against {second:+.5f}")


def _print_scores(period: str, rows: IndexRange, scores: list[tuple[str, Score]]) -> None:
    print()
    print(f"{period}: {rows.n_days} days, rows {rows.start}..{rows.end - 1}")
    header = ("CAGR", "vol", "Sharpe", "Sortino", "max DD", "Calmar", "turnover", "exposure")
    print(f"{'':<22}" + "".join(f"{name:>10}" for name in header))
    for label, s in scores:
        cells = (
            f"{s.cagr:>10.1%}{s.volatility:>10.1%}{s.sharpe:>10.2f}{s.sortino:>10.2f}"
            f"{s.max_drawdown:>10.1%}{s.calmar:>10.2f}{s.turnover:>10.2f}{s.exposure:>10.2f}"
        )
        print(f"{label:<22}{cells}")


# --- handlers: one function per subcommand. Each returns the process exit status. ---


def _data_fetch(args: argparse.Namespace) -> int:
    config = load_universe(args.config)
    print(f"downloading {len(config.tickers)} tickers, {config.start} .. {config.end}")
    downloaded = fetch_yahoo(config.tickers, config.start, config.end)
    # The vendor's own adjusted close is compared with ours and then dropped (D-30).
    table, vendor_adj_close = split_vendor_column(downloaded)
    frame = canonical_table(table, config.tickers)  # raises if the panel is incomplete
    report = quality_report(frame, config.tickers, vendor_adj_close)
    created = _now_utc()
    meta = SnapshotMeta(
        dataset_id=config.dataset_id,
        label=created[:10].replace("-", ""),  # download date, YYYYMMDD
        kind="market",
        source="Yahoo Finance daily bars via yfinance; adj_close derived (D-30)",
        assets=config.tickers,
        parameters={
            "tickers": list(config.tickers),
            "start": config.start.isoformat(),
            "end": config.end.isoformat(),
            "auto_adjust": False,
            "actions": True,
            "adj_close": "derived from close and dividend, phantom_alpha.data.adjust",
        },
        created_utc=created,
        library_versions=library_versions(),
    )
    try:
        manifest = write_snapshot(frame, meta, args.root)
        print("stored as a new snapshot")
    except SnapshotExistsError:
        # Same download date and same content: the snapshot is already there.
        version = version_name(meta.dataset_id, meta.label, content_sha256(frame, config.tickers))
        _, manifest = load_snapshot(version, args.root)
        print("this exact data is already stored; nothing was written")

    panel = table_to_panel(frame, config.tickers)
    splits = make_splits(panel.dates, config.split_config)
    dates = frame["date"].unique().tolist()
    summary = {
        "dataset_version": manifest.dataset_version,
        "content_sha256": manifest.content_sha256,
        "n_assets": len(manifest.assets),
        "n_dates": manifest.n_dates,
        "splits": {
            "warmup_days": splits.warmup,
            "research_days": splits.research.end,  # rows before validation, warm-up included
            "validation_days": splits.validation.n_days,
            "holdout_days": splits.holdout.n_days,
            "research_scored": [dates[splits.research.start], dates[splits.research.end - 1]],
            "validation": [dates[splits.validation.start], dates[splits.validation.end - 1]],
            "holdout": [dates[splits.holdout.start], dates[splits.holdout.end - 1]],
        },
        "quality": asdict(report),
    }
    report_path = args.root / "reports" / f"{manifest.dataset_version}-report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _print_manifest(manifest)
    _print_splits(splits, dates)
    _print_quality(report)
    print(f"report           {report_path}")
    return 0


def _data_verify(args: argparse.Namespace) -> int:
    frame, manifest = load_snapshot_table(_dataset_dir(args.dataset, args.root))
    _print_manifest(manifest)
    if args.dataset == "demo":
        splits = make_splits_from_lengths(manifest.n_dates, DEMO_SPLIT_LENGTHS)
        _print_splits(splits, frame["date"].unique().tolist())
    print("OK: file hash, content hash and version name all match the manifest")
    return 0


def _data_list(args: argparse.Namespace) -> int:
    versions = list_snapshots(args.root)
    for version in versions:
        print(version)
    if not versions:
        print(f"no snapshots under {args.root}")
    return 0


def _data_make_control(args: argparse.Namespace) -> int:
    config = load_control(args.config)
    builds = build_control(config, args.root, _now_utc(), library_versions())
    for build in builds:
        print(f"seed {build.seed}: {build.dataset_version}  ({build.status})")
    print(f"OK: {len(builds)} control realisations match the hashes in {args.config}")
    return 0


def _data_crosscheck(args: argparse.Namespace) -> int:
    frame, manifest = load_snapshot_table(_dataset_dir(args.dataset, args.root))
    comparisons, without_file = compare_with_csv_dir(
        frame, manifest.assets, args.csv_dir, args.column, args.tolerance
    )
    print(f"{manifest.dataset_version} ({args.column}) against the CSV files in {args.csv_dir}")
    _print_comparisons(comparisons, args.tolerance)
    if without_file:
        print(f"no CSV file found for: {', '.join(without_file)}")
    return 0


def _data_diff(args: argparse.Namespace) -> int:
    frame_a, manifest_a = load_snapshot_table(_dataset_dir(args.first, args.root))
    frame_b, manifest_b = load_snapshot_table(_dataset_dir(args.second, args.root))
    if manifest_a.assets != manifest_b.assets:
        print("error: the two snapshots hold different assets", file=sys.stderr)
        return 1
    print(f"{manifest_a.dataset_version} against {manifest_b.dataset_version} (adj_close returns)")
    _print_comparisons(
        compare_tables(frame_a, frame_b, manifest_a.assets, args.tolerance), args.tolerance
    )
    return 0


def _dataset_and_splits(args: argparse.Namespace) -> tuple[PricePanel, DatasetManifest, Splits]:
    """Load a complete dataset and work out where its three periods are."""
    panel, manifest = load_snapshot_dir(_dataset_dir(args.dataset, args.root))
    if args.dataset == "demo":
        splits = make_splits_from_lengths(panel.n_days, DEMO_SPLIT_LENGTHS)
    elif manifest.dataset_id == "control":
        lengths = load_control(args.control_config).lengths
        splits = make_splits_from_lengths(panel.n_days, lengths)
    else:
        splits = make_splits(panel.dates, load_universe(args.universe_config).split_config)
    return panel, manifest, splits


def _panel_and_periods(
    args: argparse.Namespace,
) -> tuple[PricePanel, DatasetManifest, list[tuple[str, IndexRange]]]:
    """Load a dataset for backtesting, together with the periods that may be shown."""
    panel, manifest, splits = _dataset_and_splits(args)
    if args.dataset == "demo":
        periods = [
            ("research", splits.research),
            ("validation", splits.validation),
            ("holdout", splits.holdout),
        ]
        return panel, manifest, periods
    # Anything but the bundled demo is protected by the protocol (PLAN.md
    # section 8.3): validation and holdout numbers come from the final
    # benchmark run only. The panel is cut at the end of research, so the
    # later rows are not even in memory here.
    return truncate(panel, splits.research.end), manifest, [("research", splits.research)]


def _research_setup(args: argparse.Namespace) -> tuple[PricePanel, DatasetManifest, IndexRange]:
    """What a research run may hold: the panel cut at the end of research.

    For every dataset, the bundled demo included. The complete panel exists
    only inside this function; when it returns, the rows after the research
    period are no longer referenced by anything.
    """
    panel, manifest, splits = _dataset_and_splits(args)
    return truncate(panel, splits.research.end), manifest, splits.research


def _costs(args: argparse.Namespace) -> CostModel | None:
    try:
        return CostModel(commission_bps=args.commission_bps, slippage_bps=args.slippage_bps)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return None


def _print_backtests(
    manifest: DatasetManifest,
    costs: CostModel,
    periods: list[tuple[str, IndexRange]],
    results: list[tuple[str, BacktestResult]],
) -> None:
    print(f"dataset  {manifest.dataset_version}")
    print(f"costs    {costs.commission_bps + costs.slippage_bps:g} bp per unit traded")
    for name, rows in periods:
        _print_scores(name, rows, [(label, score(result, rows)) for label, result in results])
    if len(periods) == 1:
        print()
        print("validation and holdout are not shown: on this dataset they may only be")
        print("evaluated by the final benchmark run (PLAN.md section 8.3).")


def _baseline(args: argparse.Namespace) -> int:
    costs = _costs(args)
    if costs is None:
        return 1
    panel, manifest, periods = _panel_and_periods(args)
    results = [
        ("buy and hold", run_backtest(panel, buy_and_hold(panel), costs)),
        ("momentum 12-1, top 3", run_backtest(panel, xs_momentum(panel), costs)),
    ]
    _print_backtests(manifest, costs, periods, results)
    return 0


def _dsl_check(args: argparse.Namespace) -> int:
    try:
        # The file is read as data and parsed as JSON; nothing in it is executed.
        candidate = json.loads(args.file.read_text(encoding="utf-8"))
    except OSError as error:
        print(f"error: cannot read {args.file}: {error}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as error:
        print(f"error: {args.file} is not valid JSON: {error}", file=sys.stderr)
        return 1

    errors = validate(candidate)
    if errors:
        print(f"INVALID: {len(errors)} problem(s)")
        for message in errors:
            print(f"  {message}")
        return 1

    canonical = canonicalize(candidate)
    depth, nodes = expression_size(canonical["signal"])
    print(f"VALID strategy, language version {canonical['dsl_version']}")
    print(f"expression      {nodes} node(s), {depth} level(s) deep")
    print(f"canonical hash  {canonical_hash(candidate)}")
    print("canonical form:")
    print(json.dumps(canonical, indent=2))
    if args.dataset is None:
        return 0

    costs = _costs(args)
    if costs is None:
        return 1
    panel, manifest, periods = _panel_and_periods(args)
    weights = to_target_weights(candidate, panel)
    research_end = periods[0][1].end
    print()
    print(f"behaviour hash  {behaviour_hash(weights, 0, research_end)}  (research decisions)")
    _print_backtests(
        manifest, costs, periods, [("this strategy", run_backtest(panel, weights, costs))]
    )
    return 0


def _dsl_reference(_args: argparse.Namespace) -> int:
    print(reference_markdown(), end="")
    return 0


def _dsl_spec(_args: argparse.Namespace) -> int:
    print(spec_text(), end="")
    return 0


def _print_search_summary(path: Path, header: RunHeader, records: list[AttemptRecord]) -> None:
    """What a research run found, read back from its log."""
    scored = header.research_end - header.research_start
    print(f"run       {header.run_id}  ({header.kind}: research period only)")
    print(f"system    {header.system}, seed {header.seed}")
    print(
        f"dataset   {header.dataset_version}, {header.n_assets} assets, research rows "
        f"{header.research_start}..{header.research_end - 1} ({scored} days)"
    )
    print(f"costs     {header.commission_bps + header.slippage_bps:g} bp per unit traded")
    rule = header.eligibility
    print(
        f"eligible  max drawdown <= {rule.max_drawdown:.0%}, turnover <= {rule.max_turnover:g} "
        f"per year, exposure >= {rule.min_exposure:.0%}  (rule {rule.version})"
    )
    print(f"log       {path}")
    print()
    print(f"attempts  {len(records)} of {header.n_attempts}")
    for status in STATUSES:
        count = sum(1 for record in records if record.status == status)
        if count or status == "ok":
            print(f"  {status:<20}{count:>6}")
    eligible = [record for record in records if record.eligible]
    print(f"  {'of the ok, eligible':<20}{len(eligible):>6}")
    if records:
        print(f"time      {records[-1].timing.elapsed_s:.1f} s")
    _print_model_calls(header, records)

    # Highest research Sharpe first; equal values in the order they were found.
    best = sorted(eligible, key=lambda record: (-_sharpe(record), record.attempt))[:5]
    if not best:
        return
    print()
    print("eligible strategies with the highest research Sharpe:")
    print(
        f"{'attempt':>8}{'Sharpe':>9}{'CAGR':>9}{'max DD':>9}{'turnover':>10}{'exposure':>10}"
        "  canonical hash"
    )
    for record in best:
        metrics = record.metrics
        assert metrics is not None and record.canonical_hash is not None
        print(
            f"{record.attempt:>8}{metrics.sharpe:>9.2f}{metrics.cagr:>9.1%}"
            f"{metrics.max_drawdown:>9.1%}{metrics.turnover:>10.2f}{metrics.exposure:>10.2f}"
            f"  {record.canonical_hash[:12]}"
        )
    print()
    print("These are research-period numbers of strategies picked for those very numbers:")
    print("the best of many tries looks better than it is. Nothing here is a result.")


def _print_model_calls(header: RunHeader, records: list[AttemptRecord]) -> None:
    """Model, number of calls, tokens and latency of an LLM run; nothing for random search."""
    calls = [call for record in records for call in record.calls]
    if not calls:
        return
    client = header.proposer.get("client")
    if isinstance(client, dict):
        described = ", ".join(
            f"{key} {client[key]}" for key in ("model", "digest", "ollama_version") if key in client
        )
        print(f"model     {described}")
    prompt_tokens = sum(call.prompt_tokens or 0 for call in calls)
    output_tokens = sum(call.output_tokens or 0 for call in calls)
    failed = sum(1 for call in calls if call.error is not None)
    print(
        f"calls     {len(calls)} ({failed} failed), {prompt_tokens:,} prompt tokens, "
        f"{output_tokens:,} output tokens"
    )
    for purpose in ("propose", "reflect"):
        walls = [
            call.timing["wall_s"]
            for call in calls
            if call.purpose == purpose and call.error is None and "wall_s" in call.timing
        ]
        if walls:
            print(
                f"  {purpose:<8} {len(walls):>4} calls, median {statistics.median(walls):.1f} s, "
                f"range {min(walls):.1f} to {max(walls):.1f} s"
            )


def _sharpe(record: AttemptRecord) -> float:
    assert record.metrics is not None
    return record.metrics.sharpe


# What the mock model is asked with. It ignores all three; they are fixed here so
# that the offline demo needs no configuration file.
MOCK_TEMPERATURE = 0.7
MOCK_PROPOSE_MAX_TOKENS = 400
MOCK_REFLECT_MAX_TOKENS = 300


def _search_options_ok(args: argparse.Namespace) -> bool:
    if args.attempts < 1 or args.seed < 0:
        print(
            "error: --attempts must be at least 1 and --seed must not be negative", file=sys.stderr
        )
        return False
    return True


def _run_search(
    args: argparse.Namespace,
    name: str,
    system: str,
    proposer: Proposer,
    settings: Mapping[str, object],
    evaluator: ResearchEvaluator,
    manifest: DatasetManifest,
) -> int:
    """Run one system through the research loop and print what it found.

    Shared by every `search` command, so that random search and the LLM agents
    are set up, logged and summarised by the same code.
    """
    default_name = f"{name}-{args.dataset}-s{args.seed}-n{args.attempts}"
    directory = args.out if args.out is not None else DEFAULT_RUNS / "exploratory" / default_name
    header = RunHeader(
        run_id=directory.name,
        kind="exploratory",
        system=system,
        seed=args.seed,
        n_attempts=args.attempts,
        dataset_version=manifest.dataset_version,
        dataset_content_sha256=manifest.content_sha256,
        dataset_file_sha256=manifest.file_sha256,
        panel_days=evaluator.n_days,
        n_assets=evaluator.n_assets,
        research_start=evaluator.research.start,
        research_end=evaluator.research.end,
        commission_bps=evaluator.costs.commission_bps,
        slippage_bps=evaluator.costs.slippage_bps,
        eligibility=evaluator.rule,
        dsl_version=DSL_VERSION,
        proposer=settings,
        code_version=__version__,
        git_commit=_git_commit(),
        environment=_environment(),
    )
    path = directory / LOG_FILE
    clock = SystemClock()
    # `with` closes the log when the block ends, also if the run is interrupted.
    with open_log(path, header, clock) as log:
        already_done = len(log.records)
        if already_done == header.n_attempts:
            print("this run is already complete; nothing was run again")
        elif log.resumed:
            print(f"continuing an interrupted run after attempt {already_done}")
        run_research(proposer, evaluator, log, clock)
    stored_header, records = read_log(path)
    _print_search_summary(path, stored_header, records)
    return 0


def _search_random(args: argparse.Namespace) -> int:
    costs = _costs(args)
    if costs is None or not _search_options_ok(args):
        return 1
    panel, manifest, research = _research_setup(args)
    evaluator = ResearchEvaluator(panel, research, costs)
    proposer = RandomProposer(args.seed)
    return _run_search(
        args, RANDOM_SYSTEM, RANDOM_SYSTEM, proposer, random_settings(), evaluator, manifest
    )


def _guard_names(args: argparse.Namespace, panel: PricePanel) -> tuple[str, ...]:
    """The names no prompt may contain: the universe's tickers and the panel's asset names.

    With the mock model nothing is sent anywhere, so a missing universe file
    is not an error there; with a real model it is.
    """
    try:
        tickers = load_universe(args.universe_config).tickers
    except ConfigError:
        if not args.mock:
            raise
        tickers = ()
    return (*tickers, *panel.assets)


def _search_llm(args: argparse.Namespace) -> int:
    costs = _costs(args)
    if costs is None or not _search_options_ok(args):
        return 1
    panel, manifest, research = _research_setup(args)
    evaluator = ResearchEvaluator(panel, research, costs)
    # Everything the prompt says about the task comes from here: counts, costs
    # and limits. No date, no asset name, no price.
    task = TaskFacts(
        n_assets=panel.n_assets,
        scored_days=research.n_days,
        warmup_days=research.start,
        n_attempts=args.attempts,
        cost_bps=costs.commission_bps + costs.slippage_bps,
        rule=evaluator.rule,
    )
    names = _guard_names(args, panel)

    client: LLMClient
    real_client: OllamaClient | None = None
    if args.mock:
        client = MockLLM(DEMO_FAULTS)
        temperature = MOCK_TEMPERATURE
        propose_max, reflect_max = MOCK_PROPOSE_MAX_TOKENS, MOCK_REFLECT_MAX_TOKENS
    else:
        config = load_llm_config(args.llm_config)  # refuses any host but this machine
        real_client = OllamaClient(config, SystemClock(), time.sleep)
        client = real_client
        temperature = config.temperature
        propose_max, reflect_max = config.propose_max_tokens, config.reflect_max_tokens
    try:
        proposer = LLMProposer(
            client, task, args.seed, args.reflect, temperature, propose_max, reflect_max, names
        )
        # settings() asks the server for its version and the model's digest, so
        # a server that is not running is noticed here, before a run is created.
        settings = proposer.settings()
        name = f"{proposer.system}-mock" if args.mock else proposer.system
        return _run_search(args, name, proposer.system, proposer, settings, evaluator, manifest)
    finally:  # runs whether the block ended normally or with an exception
        if real_client is not None:
            real_client.close()


def _cell(value: object, code: str = ".2f") -> str:
    """A number for a table; "-" for a metric that is undefined (null in the file)."""
    return "-" if value is None else format(value, code)


def _print_benchmark(config: BenchmarkConfig, holdout: Mapping[str, object]) -> None:
    """The Sharpe ratio of every selected strategy and baseline, period by period."""
    cost = str(holdout["cost_bps"])
    parts = holdout["parts"]
    assert isinstance(parts, dict)
    for part in config.parts:
        print()
        print(f"part {part.name}: Sharpe ratio at {cost} bp, by period")
        print(
            f"{'seed':>6}  {'':<18}{'selected':>9}{'research':>10}{'validation':>12}{'holdout':>9}"
        )
        for entry in parts[part.name]["seeds"]:
            rows = [(name, entry["baselines"][name], "") for name in entry["baselines"]]
            for system in config.systems:
                item = entry["systems"][system]
                chosen = "nothing" if item["selected"] is None else f"#{item['selected']}"
                rows.append((system, item, chosen))
            # The secondary analysis: the long random run, cut at each agent's time.
            for system, item in entry.get("time_matched", {}).items():
                chosen = "nothing" if item["selected"] is None else f"#{item['selected']}"
                rows.append((f"random@{system}", item, chosen))
            for label, item, chosen in rows:
                sharpes = [
                    _cell(item["metrics"][cost][period]["metrics"]["sharpe"])
                    for period in (RESEARCH, VALIDATION, HOLDOUT)
                ]
                print(
                    f"{entry['seed']:>6}  {label:<18}{chosen:>9}"
                    f"{sharpes[0]:>10}{sharpes[1]:>12}{sharpes[2]:>9}"
                )
    print()
    print('A run that selected "nothing" holds cash: it has no Sharpe ratio.')
    print("The research column is the number the strategy was chosen for and is biased upwards.")
    if config.time_matched_attempts is not None:
        print(
            '"random@<agent>" is the long random search cut at that agent\'s median running '
            "time (secondary analysis)."
        )


def _benchmark(args: argparse.Namespace) -> int:
    config = load_benchmark_config(args.config)
    kind = FINAL if args.final else EXPLORATORY
    directory = args.out if args.out is not None else DEFAULT_RUNS / kind / config.name
    if args.ledger is not None:
        ledger = args.ledger
    else:
        ledger = DEFAULT_LEDGER if args.final else directory / RUN_LEDGER

    # Which control markets are reserved for the final control run: without
    # this file an exploratory run could not tell, so its absence is an error.
    protected = [item.content_sha256 for item in load_control(args.control_config).realisations]
    try:
        universe = load_universe(args.universe_config)
    except ConfigError:
        universe = None  # the demo needs none; market data asks for it when it is loaded
    bench = Benchmark(
        directory=directory,
        kind=kind,
        config=config,
        rule=SELECTION_V1,
        source=DataSource(args.root, universe, protected),
        clock=SystemClock(),
        code_version=__version__,
        git_commit=_git_commit(),
        ledger=ledger,
        tickers=() if universe is None else universe.tickers,
        environment=_environment(),
    )
    if kind == FINAL and (args.out is not None or args.ledger is not None):
        # A final run on protected data has one place and one ledger, the
        # committed one. Elsewhere it would be a search and a look at the
        # holdout that the committed ledger never hears of (D-82).
        reserved = protected_datasets(bench)
        if reserved:
            names = ", ".join(sorted({version for _part, version in reserved}))
            raise ProtocolError(
                f"{names} is protected data: a final run on it is stored in "
                f"{DEFAULT_RUNS / FINAL / config.name} and recorded in {DEFAULT_LEDGER}. "
                "--out and --ledger are refused."
            )
    stages = STAGES if args.stage == "all" else (args.stage,)
    print(f"benchmark {config.name} ({kind}), selection rule {bench.rule.version}")
    print(f"directory {directory}")

    frozen = (directory / FREEZE_FILE).exists()
    if args.stage == "all" and frozen:
        # A frozen benchmark has finished its research by definition. Running
        # the whole command again shows the stored results; asking for the
        # research stage by name is still refused (bench/protocol.py).
        print("research   frozen: no run is made or continued")
    elif "research" in stages:
        llm: LLMSettings | None = None
        real_client: OllamaClient | None = None
        if config.uses_llm and config.llm == MOCK_LLM:
            llm = LLMSettings(
                MockLLM(DEMO_FAULTS),
                MOCK_TEMPERATURE,
                MOCK_PROPOSE_MAX_TOKENS,
                MOCK_REFLECT_MAX_TOKENS,
            )
        elif config.uses_llm:
            model = load_llm_config(Path(config.llm))  # refuses any host but this machine
            real_client = OllamaClient(model, SystemClock(), time.sleep)
            llm = LLMSettings(
                real_client, model.temperature, model.propose_max_tokens, model.reflect_max_tokens
            )
        try:
            research_stage(bench, llm, args.part)
        finally:  # runs whether the stage ended normally or with an exception
            if real_client is not None:
                real_client.close()
        per_system = len(config.seeds) * len(args.part or config.parts)
        runs = per_system * len(config.systems)
        print(f"research   {runs} runs of {config.n_attempts} attempts are complete")
        if config.time_matched_attempts is not None:
            print(
                f"           and {per_system} long random-search runs of "
                f"{config.time_matched_attempts} attempts (time-matched analysis)"
            )

    if args.stage == "all" and kind == EXPLORATORY:
        reserved = protected_datasets(bench)
        if reserved:
            names = ", ".join(sorted({version for _part, version in reserved}))
            print(f"stopped after research: {names} is protected data.")
            print("Its validation and holdout numbers are computed by the final run only")
            print("(PLAN.md section 8.3).")
            return 0
    if "freeze" in stages:
        manifest = freeze_stage(bench)
        print(f"freeze     {manifest[HASH_KEY]}")
    if "validation" in stages:
        validation_stage(bench)
        print(f"validation {directory / 'validation.json'}")
    if "holdout" in stages:
        holdout = holdout_stage(bench)
        print(f"holdout    {directory / 'holdout.json'}  (ledger: {ledger})")
        _print_benchmark(config, holdout)
    return 0


REPORT_HTML = "report.html"
REPORT_JSON = "report.json"
DEMO_DIRECTORY = DEFAULT_RUNS / "demo"
DEMO_LATENCY_MS = 5  # the made-up duration of one call of the mock model


def _write_report(directory: Path, out: Path, commit: str | None) -> dict[str, Any]:
    """Analyse the run in `directory` and write report.json and report.html into `out`.

    `commit` is the code that makes the report; it is recorded in both files.
    """
    report = analyse(directory, report_commit=commit)
    out.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: a NaN in the report would be a bug, and is not valid JSON.
    write_atomically(out / REPORT_JSON, json.dumps(report, indent=1, allow_nan=False) + "\n")
    write_atomically(out / REPORT_HTML, render(report))
    return report


def _demo(args: argparse.Namespace) -> int:
    """The offline demo: the whole protocol on synthetic data with the mock model, then the report.

    Research, freeze, validation, holdout, the control analysis and the report
    page, in one command, without a model server and without a network. The
    clock is simulated (DemoClock), so two runs of the demo give the same
    files, byte for byte. Running it again on a finished directory computes
    nothing and shows what is stored.
    """
    config = load_benchmark_config(args.config)
    if config.llm != MOCK_LLM:
        raise ConfigError(f'{args.config}: the demo runs on the mock model (llm = "{MOCK_LLM}")')
    directory: Path = args.out if args.out is not None else DEMO_DIRECTORY
    clock = DemoClock()
    protected = [item.content_sha256 for item in load_control(args.control_config).realisations]
    bench = Benchmark(
        directory=directory,
        kind=EXPLORATORY,
        config=config,
        rule=SELECTION_V1,
        source=DataSource(args.root, None, protected),
        clock=clock,
        code_version=__version__,
        # The commit is left out on purpose: the demo's files must not depend
        # on which commit happens to be checked out. Nor on the machine: no
        # environment is recorded either.
        git_commit=None,
        ledger=directory / RUN_LEDGER,
    )
    print("Phantom Alpha demo: synthetic markets and a mock model, offline.")
    print("The mock model's strategies are draws of the random sampler: the numbers below")
    print("show that the pipeline works and say nothing about any language model.")
    print(f"directory  {directory}")
    if (directory / FREEZE_FILE).exists():
        print("research   frozen: no run is made or continued")
    else:
        llm = LLMSettings(
            SlowMock(MockLLM(DEMO_FAULTS), clock, DEMO_LATENCY_MS),
            MOCK_TEMPERATURE,
            MOCK_PROPOSE_MAX_TOKENS,
            MOCK_REFLECT_MAX_TOKENS,
        )
        research_stage(bench, llm)
        print(f"research   {len(expected_runs(config))} runs are complete")
    manifest = freeze_stage(bench)
    print(f"freeze     {manifest[HASH_KEY]}")
    validation_stage(bench)
    holdout = holdout_stage(bench)
    print("validation and holdout: done (each has one line in the run's own ledger)")
    control_analysis(bench, print)
    _print_benchmark(config, holdout)
    # No commit here either, for the same reason as above.
    _write_report(directory, directory, None)
    print()
    print(f"report     {directory / REPORT_HTML}")
    print("Open that file in a browser: it needs no network and no other file.")
    return 0


def _report(args: argparse.Namespace) -> int:
    """Write the report of a benchmark run: report.json (every number) and report.html.

    Reads the files of the run and nothing else. For a run whose configuration
    asks for the control analysis and whose holdout has been evaluated, that
    analysis is computed first (once; it is stored in the run's directory).

    The statistics are part of what a freeze fixes, through its commit. So
    the report of a FINAL run is made by the code the run was frozen with and
    by no other: with other code, or with uncommitted changes, it is refused.
    For an exploratory run the report is made and says, on the page and in
    report.json, that other code made it.
    """
    directory: Path = args.run
    if not directory.is_dir():
        raise ProtocolError(f"{directory} is not a directory")
    commit = _git_commit()
    manifest_path = directory / FREEZE_FILE
    if manifest_path.exists():
        manifest = read_manifest(manifest_path)
        if same_code(manifest["git_commit"], commit) is False:
            if manifest["kind"] == FINAL:
                raise ProtocolError(
                    f"{directory} was frozen with the code at commit {manifest['git_commit']}; "
                    f"the code here is at {commit}. The report of a final run is made by the "
                    "code that was frozen: check that commit out, without uncommitted changes."
                )
            print(
                f"warning: the run was frozen with the code at commit {manifest['git_commit']}; "
                f"this report is made by the code at {commit}, and says so.",
                file=sys.stderr,
            )
    if manifest_path.exists() and (directory / HOLDOUT_FILE).exists():
        config = config_from_json(manifest["config"])
        if config.control_analysis is not None:
            bench = Benchmark(
                directory=directory,
                kind=manifest["kind"],
                config=config,
                rule=SELECTION_V1,  # refused if the run was made under another rule
                source=DataSource(args.root, None, ()),  # not used: the analysis makes its own data
                clock=SystemClock(),
                code_version=__version__,
                git_commit=commit,
                ledger=directory / RUN_LEDGER,
                environment=_environment(),
            )
            control_analysis(bench, print)
    out: Path = args.out if args.out is not None else directory
    report = _write_report(directory, out, commit)
    run = report["run"]
    state = "evaluated" if run["evaluated"] else "research only"
    print(f"report     {run['name']} ({run['kind']}, {state})")
    print(f"numbers    {out / REPORT_JSON}")
    print(f"page       {out / REPORT_HTML}")
    return 0


def _archive(args: argparse.Namespace) -> int:
    """Copy what cannot be made again from a frozen run into results/ (D-83).

    The attempt logs of the runs with the common budget, compressed, and the
    running times of the long random runs. Reads the run's files, computes
    nothing from a price, and never overwrites an archive.
    """
    directory: Path = args.run
    if not directory.is_dir():
        raise ProtocolError(f"{directory} is not a directory")
    out: Path = args.out if args.out is not None else DEFAULT_RESULTS / directory.name
    sizes, written = write_archive(directory, out)
    logs = [size for name, size in sizes.items() if name.startswith("logs/")]
    print(f"archive    {out}" + ("" if written else "  (already there, nothing was written)"))
    print(f"logs       {len(logs)} attempt logs, {sum(logs):,} bytes compressed")
    for name, size in sizes.items():
        if not name.startswith("logs/"):
            print(f"           {name}: {size:,} bytes")
    print(f"total      {sum(sizes.values()):,} bytes in {len(sizes)} files")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser. Kept separate from main() so tests can inspect it."""
    parser = argparse.ArgumentParser(
        prog="phantom-alpha",
        description="Benchmark of LLM research agents against a leakage-free backtesting engine.",
    )
    # action="version" prints the string and exits with status 0.
    parser.add_argument("--version", action="version", version=f"phantom-alpha {__version__}")
    commands = parser.add_subparsers(metavar="<command>")

    data = commands.add_parser("data", help="download, verify and generate datasets")
    actions = data.add_subparsers(metavar="<action>", required=True)

    def add(name: str, summary: str) -> argparse.ArgumentParser:
        sub = actions.add_parser(name, help=summary, description=summary)
        sub.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="data directory")
        return sub

    # set_defaults(handler=f) stores the function f in the parsed arguments,
    # like a function pointer; main() then calls whichever one was selected.
    fetch = add("fetch", "download the universe and store it as a new immutable snapshot")
    fetch.add_argument("--config", type=Path, default=Path("configs/universe.toml"))
    fetch.set_defaults(handler=_data_fetch)

    verify = add("verify", "re-check a snapshot against the hashes in its manifest")
    verify.add_argument("dataset", help="a dataset version, or 'demo' for the bundled dataset")
    verify.set_defaults(handler=_data_verify)

    add("list", "list the snapshot versions in the data directory").set_defaults(handler=_data_list)

    control = add("make-control", "generate the no-alpha control datasets and check their hashes")
    control.add_argument("--config", type=Path, default=Path("configs/control.toml"))
    control.set_defaults(handler=_data_make_control)

    cross = add("crosscheck", "compare a snapshot's returns with CSV files from another source")
    cross.add_argument("dataset")
    cross.add_argument("--csv-dir", type=Path, required=True, help="one <TICKER>.csv per asset")
    cross.add_argument("--column", choices=["adj_close", "close"], default="adj_close")
    cross.add_argument("--tolerance", type=float, default=0.002)
    cross.set_defaults(handler=_data_crosscheck)

    diff = add("diff", "compare the returns of two snapshots (what did the source revise?)")
    diff.add_argument("first")
    diff.add_argument("second")
    diff.add_argument("--tolerance", type=float, default=1e-6)
    diff.set_defaults(handler=_data_diff)

    def add_backtest_options(sub: argparse.ArgumentParser, dataset_required: bool) -> None:
        sub.add_argument(
            "--dataset", required=dataset_required, help="a dataset version, or 'demo'"
        )
        sub.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="data directory")
        sub.add_argument("--commission-bps", type=float, default=0.0)
        sub.add_argument("--slippage-bps", type=float, default=5.0)
        sub.add_argument("--universe-config", type=Path, default=Path("configs/universe.toml"))
        sub.add_argument("--control-config", type=Path, default=Path("configs/control.toml"))

    baseline = commands.add_parser(
        "baseline",
        help="backtest the two baselines (buy and hold, momentum) and print their metrics",
    )
    add_backtest_options(baseline, dataset_required=True)
    baseline.set_defaults(handler=_baseline)

    dsl = commands.add_parser("dsl", help="check a strategy file; print the language reference")
    dsl_actions = dsl.add_subparsers(metavar="<action>", required=True)
    check = dsl_actions.add_parser(
        "check",
        help="validate a strategy file and show its canonical form and hashes",
        description="Validate a strategy written as JSON. With --dataset, also backtest it.",
    )
    check.add_argument("file", type=Path, help="a JSON file holding one strategy")
    add_backtest_options(check, dataset_required=False)
    check.set_defaults(handler=_dsl_check)
    dsl_actions.add_parser(
        "reference", help="print the language reference (the content of docs/DSL.md)"
    ).set_defaults(handler=_dsl_reference)
    dsl_actions.add_parser(
        "spec", help="print the description of the language that is shown to the agents"
    ).set_defaults(handler=_dsl_spec)

    search = commands.add_parser(
        "search", help="run the research stage of one system (research period only)"
    )
    search_actions = search.add_subparsers(metavar="<system>", required=True)
    random_search = search_actions.add_parser(
        "random",
        help="random search: the draws of the language's sampler, in order",
        description="Random search on the research period of a dataset. The attempts are "
        "written to <out>/attempts.jsonl; running the same command again continues an "
        "interrupted run, and does nothing if the run is complete.",
    )
    random_search.add_argument("--attempts", type=int, default=50, help="the budget (default 50)")
    random_search.add_argument("--seed", type=int, default=0)
    random_search.add_argument(
        "--out",
        type=Path,
        default=None,
        help="directory of the run; default runs/exploratory/random-<dataset>-s<seed>-n<attempts>",
    )
    add_backtest_options(random_search, dataset_required=True)
    random_search.set_defaults(handler=_search_random)

    llm_search = search_actions.add_parser(
        "llm",
        help="the LLM agent, with or without reflection, on a local model or the mock",
        description="The LLM agent on the research period of a dataset. Without --mock it "
        "needs a local Ollama server (ollama serve). The attempts are written to "
        "<out>/attempts.jsonl; running the same command again continues an interrupted run.",
    )
    llm_search.add_argument("--attempts", type=int, default=40, help="the budget (default 40)")
    llm_search.add_argument("--seed", type=int, default=0)
    llm_search.add_argument(
        "--reflect",
        action="store_true",  # a flag: present means True
        help="the reflecting variant: a written critique before every attempt after the first",
    )
    llm_search.add_argument(
        "--mock",
        action="store_true",
        help="use the deterministic mock model instead of Ollama (offline, for tests and demos)",
    )
    llm_search.add_argument("--llm-config", type=Path, default=Path("configs/llm.toml"))
    llm_search.add_argument(
        "--out",
        type=Path,
        default=None,
        help="directory of the run; default runs/exploratory/<system>-<dataset>-s<seed>-n<N>",
    )
    add_backtest_options(llm_search, dataset_required=True)
    llm_search.set_defaults(handler=_search_llm)

    benchmark = commands.add_parser(
        "benchmark",
        help="run the protocol: research, freeze, validation, holdout",
        description="Run a benchmark configuration through the four stages of the protocol. "
        "Running the same command again continues an interrupted research stage and "
        "computes nothing twice. Without --final the run is exploratory: on protected data "
        "(real data, the final control markets) it stops after research.",
    )
    benchmark.add_argument("--config", type=Path, required=True, help="a benchmark configuration")
    benchmark.add_argument(
        "--final",
        action="store_true",
        help="the final run: the full protocol on protected data, recorded in the ledger",
    )
    benchmark.add_argument(
        "--stage", choices=["all", *STAGES], default="all", help="one stage only (default: all)"
    )
    benchmark.add_argument(
        "--part",
        action="append",  # may be given several times; the values are collected in a list
        default=None,
        help="limit the research stage to this part (the real run and the control run "
        "take hours each)",
    )
    benchmark.add_argument(
        "--out", type=Path, default=None, help="directory of the run; default runs/<kind>/<name>"
    )
    benchmark.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help=f"the ledger; default {DEFAULT_LEDGER} for a final run, a file in the run's "
        "directory otherwise. Refused, like --out, for a final run on protected data",
    )
    benchmark.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="data directory")
    benchmark.add_argument("--universe-config", type=Path, default=Path("configs/universe.toml"))
    benchmark.add_argument("--control-config", type=Path, default=Path("configs/control.toml"))
    benchmark.set_defaults(handler=_benchmark)

    report = commands.add_parser(
        "report",
        help="write the report of a benchmark run (report.html and report.json)",
        description="Build the report of a benchmark run from the files in its directory. "
        "The page is self-contained: it needs no network and no other file. A run that "
        "stopped after research gets the research part only.",
    )
    report.add_argument("run", type=Path, help="the directory of a benchmark run")
    report.add_argument(
        "--out", type=Path, default=None, help="where to write the two files; default: the run"
    )
    report.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="data directory")
    report.set_defaults(handler=_report)

    archive = commands.add_parser(
        "archive",
        help="copy what cannot be made again from a frozen run into results/",
        description="Archive a frozen benchmark run: the attempt logs of the runs with the "
        "common budget (what the model answered), compressed, and the running times of the "
        "long random runs (what the time-matched cut needs). Small enough to commit; "
        "an existing archive is never overwritten.",
    )
    archive.add_argument("run", type=Path, help="the directory of a frozen benchmark run")
    archive.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"where to write it; default {DEFAULT_RESULTS}/<name of the run's directory>",
    )
    archive.set_defaults(handler=_archive)

    demo = commands.add_parser(
        "demo",
        help="the offline demo: the whole protocol on synthetic data with a mock model",
        description="Run the whole benchmark on the bundled synthetic markets with the mock "
        "model, then write the report. No model server, no network, the same numbers every "
        "time. The numbers show that the pipeline works and nothing else.",
    )
    demo.add_argument("--config", type=Path, default=Path("configs/demo.toml"))
    demo.add_argument(
        "--out", type=Path, default=None, help=f"directory of the run; default {DEMO_DIRECTORY}"
    )
    demo.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="data directory")
    demo.add_argument("--control-config", type=Path, default=Path("configs/control.toml"))
    demo.set_defaults(handler=_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the process exit status (0 = success).

    `argv` is the argument list without the program name. `None` (the default)
    means "read the real command line", which is what the installed command
    does; tests pass a list instead. `Sequence[str] | None` is the type-hint
    way of writing "a list of strings or null".
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:  # no subcommand given
        parser.print_help()
        return 0
    try:
        return int(handler(args))
    except (
        SnapshotError,
        ConfigError,
        DownloadError,
        ControlMismatchError,
        LogError,
        ProtocolError,
        FreezeError,
        LedgerError,
    ) as error:
        # Expected failures get one clear line, not a stack trace.
        print(f"error: {error}", file=sys.stderr)
        return 1
    except LLMUnavailableError as error:
        print(f"error: {error}", file=sys.stderr)
        print("Nothing is lost: the same command continues the run from its log.", file=sys.stderr)
        return 1


# True only when this file is run directly (python -m phantom_alpha.cli), not
# when it is imported. It is Python's equivalent of `public static void main`.
if __name__ == "__main__":
    raise SystemExit(main())
