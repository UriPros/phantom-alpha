"""Command-line entry point: the `phantom-alpha` command.

Each milestone adds its own subcommand here (PLAN.md section 10). A subcommand
is only added once the code behind it exists, so `--help` never lists something
that does not work.

This module is deliberately thin: it parses arguments, calls into the layers
below and prints. It is also the only place that reads the clock (for the
"created" timestamp of a snapshot), so everything below stays deterministic.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from phantom_alpha import __version__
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
from phantom_alpha.dsl.spec import spec_text
from phantom_alpha.dsl.validate import validate
from phantom_alpha.engine.backtest import BacktestResult, run_backtest
from phantom_alpha.engine.baselines import buy_and_hold, xs_momentum
from phantom_alpha.engine.costs import CostModel
from phantom_alpha.engine.scoring import Score, score

DEFAULT_ROOT = Path("data")


def _now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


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


def _panel_and_periods(
    args: argparse.Namespace,
) -> tuple[PricePanel, DatasetManifest, list[tuple[str, IndexRange]]]:
    """Load a dataset for backtesting, together with the periods that may be shown."""
    panel, manifest = load_snapshot_dir(_dataset_dir(args.dataset, args.root))
    if args.dataset == "demo":
        splits = make_splits_from_lengths(panel.n_days, DEMO_SPLIT_LENGTHS)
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
    if manifest.dataset_id == "control":
        lengths = load_control(args.control_config).lengths
        splits = make_splits_from_lengths(panel.n_days, lengths)
    else:
        splits = make_splits(panel.dates, load_universe(args.universe_config).split_config)
    return truncate(panel, splits.research.end), manifest, [("research", splits.research)]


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
    except (SnapshotError, ConfigError, DownloadError, ControlMismatchError) as error:
        # Expected failures get one clear line, not a stack trace.
        print(f"error: {error}", file=sys.stderr)
        return 1


# True only when this file is run directly (python -m phantom_alpha.cli), not
# when it is imported. It is Python's equivalent of `public static void main`.
if __name__ == "__main__":
    raise SystemExit(main())
