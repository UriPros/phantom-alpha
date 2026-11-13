"""The benchmark configuration and where a benchmark gets its data."""

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phantom_alpha.agents.log import read_log
from phantom_alpha.bench.config import (
    SYSTEMS,
    BenchmarkConfig,
    PartConfig,
    load_benchmark_config,
)
from phantom_alpha.bench.datasets import (
    GENERATED,
    HOLDOUT,
    RESEARCH,
    VALIDATION,
    DataSource,
    period_rows,
)
from phantom_alpha.bench.protocol import (
    ProtectedDataError,
    freeze_stage,
    research_stage,
    validation_stage,
)
from phantom_alpha.data.config import ConfigError, UniverseConfig, load_control
from phantom_alpha.data.control import ControlMismatchError, generate_control
from phantom_alpha.data.demo import DEMO_SPLIT_LENGTHS, load_demo
from phantom_alpha.data.snapshot import SnapshotMeta, panel_to_table, write_snapshot
from phantom_alpha.data.splits import make_splits_from_lengths
from tests.bench.helpers import (
    LENGTHS,
    control_toml,
    dev_control,
    make_bench,
    make_config,
    market,
    mock_llm,
)

REPO = Path(__file__).resolve().parents[2]
DEMO_PART = PartConfig(name="market", dataset="demo", control=None)

GOOD = """
name = "pilot"
systems = ["random", "llm_reflect"]
seeds = [0, 1, 2]
n_attempts = 20
selection_version = "1-provisional"
llm = "mock"

[costs]
commission_bps = 0
slippage_bps = 5.0
sensitivity_bps = [0, 10]

[[parts]]
name = "market"
dataset = "demo"

[[parts]]
name = "control"
control = "configs/control_demo.toml"
"""


def load(tmp_path: Path, text: str) -> BenchmarkConfig:
    path = tmp_path / "bench.toml"
    path.write_text(text, encoding="utf-8")
    return load_benchmark_config(path)


# --- the configuration -----------------------------------------------------------------------


def test_a_configuration_is_read_into_a_record(tmp_path: Path) -> None:
    config = load(tmp_path, GOOD)
    assert config == BenchmarkConfig(
        name="pilot",
        systems=("random", "llm_reflect"),
        seeds=(0, 1, 2),
        n_attempts=20,
        commission_bps=0.0,
        slippage_bps=5.0,
        sensitivity_bps=(0.0, 10.0),
        selection_version="1-provisional",
        llm="mock",
        parts=(
            PartConfig("market", "demo", None),
            PartConfig("control", None, "configs/control_demo.toml"),
        ),
    )
    assert config.total_bps == 5.0 and config.uses_llm
    assert not dataclasses.replace(config, systems=("random",)).uses_llm


def test_the_hash_ignores_comments_and_spelling_and_nothing_else(tmp_path: Path) -> None:
    config = load(tmp_path, GOOD)
    respelled = GOOD.replace("slippage_bps = 5.0", "slippage_bps = 5   # five basis points")
    assert load(tmp_path, respelled).sha256() == config.sha256()
    for old, new in [
        ("n_attempts = 20", "n_attempts = 21"),
        ("seeds = [0, 1, 2]", "seeds = [0, 2, 1]"),  # the order decides the control market
        ('llm = "mock"', 'llm = "configs/llm.toml"'),
        ("sensitivity_bps = [0, 10]", "sensitivity_bps = [0, 20]"),
        ('dataset = "demo"', 'dataset = "etf10-x"'),
    ]:
        assert old in GOOD
        assert load(tmp_path, GOOD.replace(old, new)).sha256() != config.sha256()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('name = "pilot"', 'name = "../x"', "lower-case"),
        ('["random", "llm_reflect"]', '["random", "gpt"]', "unknown systems"),
        ('["random", "llm_reflect"]', '["random", "random"]', "distinct"),
        ('["random", "llm_reflect"]', "[]", "non-empty"),
        ("seeds = [0, 1, 2]", "seeds = [0, 0]", "distinct"),
        ("seeds = [0, 1, 2]", "seeds = [-1]", "between 0 and"),
        ("seeds = [0, 1, 2]", "seeds = [20000]", "between 0 and"),
        ("seeds = [0, 1, 2]", "seeds = [true]", "must be int"),
        ("n_attempts = 20", "n_attempts = 0", "n_attempts"),
        ("n_attempts = 20", 'n_attempts = "20"', "must be int"),
        ("slippage_bps = 5.0", "slippage_bps = -1", "basis points"),
        ("sensitivity_bps = [0, 10]", "sensitivity_bps = [5]", "differ from the benchmark"),
        ("sensitivity_bps = [0, 10]", "sensitivity_bps = [0, 0]", "distinct"),
        ('dataset = "demo"', 'dataset = "demo"\ncontrol = "x.toml"', "exactly one"),
        ('dataset = "demo"', "", "exactly one"),
        ('name = "control"', 'name = "market"', "distinct names"),
        ('llm = "mock"', "", "missing 'llm'"),
        ('llm = "mock"', 'llm = "mock"\nbudget = 3', "unknown keys"),
        ('dataset = "demo"', 'dataset = "demo"\nseed = 3', "unknown keys"),
    ],
)
def test_a_wrong_configuration_is_refused_with_the_reason(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    assert old in GOOD
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, GOOD.replace(old, new, 1))


def test_a_missing_or_broken_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_benchmark_config(tmp_path / "none.toml")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load(tmp_path, "name = ")


def test_the_demo_configuration_in_the_repository_loads() -> None:
    config = load_benchmark_config(REPO / "configs" / "demo.toml")
    assert config.name == "demo" and config.llm == "mock"
    assert config.systems == SYSTEMS
    assert [part.name for part in config.parts] == ["market", "control"]
    assert config.parts[0].dataset == "demo"
    # Its control markets are development markets, not the final ones.
    control = load_control(REPO / str(config.parts[1].control))
    final = load_control(REPO / "configs" / "control.toml")
    assert len(control.realisations) >= len(config.seeds)
    assert not {r.seed for r in control.realisations} & {r.seed for r in final.realisations}
    assert not {r.content_sha256 for r in control.realisations} & {
        r.content_sha256 for r in final.realisations
    }
    assert control.lengths == DEMO_SPLIT_LENGTHS  # the shape of the demo market
    for realisation in control.realisations:
        assert generate_control(control, realisation.seed)[1] == realisation.content_sha256


# --- the data ----------------------------------------------------------------------------------


def test_a_stage_gets_the_demo_data_cut_at_the_end_of_its_period() -> None:
    source = DataSource(Path("unused"), None, ())
    full, manifest = load_demo()
    ends = {RESEARCH: 900, VALIDATION: 1200, HOLDOUT: 1500}
    for upto, end in ends.items():
        dataset = source.load(DEMO_PART, 0, upto)
        assert dataset.panel.n_days == end == period_rows(dataset.splits, upto).end
        assert np.array_equal(dataset.panel.adj_close, full.adj_close[:end])
        assert (dataset.version, dataset.content_sha256) == (
            manifest.dataset_version,
            manifest.content_sha256,
        )
        assert (dataset.kind, dataset.protected, dataset.upto) == ("synthetic", False, upto)
    # Every seed shares the one dataset.
    assert source.load(DEMO_PART, 5, RESEARCH).version == manifest.dataset_version


def control_part(tmp_path: Path, seeds: tuple[int, ...] = (41, 42, 43)) -> tuple[PartConfig, Any]:
    config = dev_control(seeds)
    path = tmp_path / "control.toml"
    path.write_text(control_toml(config), encoding="utf-8")
    return PartConfig(name="control", dataset=None, control=str(path)), config


def test_seed_number_i_gets_control_realisation_number_i(tmp_path: Path) -> None:
    part, config = control_part(tmp_path)
    source = DataSource(tmp_path, None, ())
    versions = []
    for index, realisation in enumerate(config.realisations):
        dataset = source.load(part, index, HOLDOUT)
        expected, content = generate_control(config, realisation.seed)
        assert content == realisation.content_sha256 == dataset.content_sha256
        assert np.array_equal(dataset.panel.adj_close, expected.adj_close)
        assert dataset.version == f"control_dev-g1s{realisation.seed}-{content[:8]}"
        assert (dataset.file_sha256, dataset.kind, dataset.protected) == (
            GENERATED,
            "synthetic",
            False,
        )
        assert dataset.splits.research.end == LENGTHS.research_days
        assert source.load(part, index, RESEARCH).panel.n_days == LENGTHS.research_days
        versions.append(dataset.version)
    assert len(set(versions)) == 3  # three different markets


def test_a_benchmark_gives_seed_i_of_every_system_control_realisation_i(tmp_path: Path) -> None:
    # PLAN.md section 5.7: the systems are compared on identical data seed by
    # seed, and every seed has a market of its own.
    part, config = control_part(tmp_path)
    bench = make_bench(
        tmp_path / "run",
        source=DataSource(tmp_path, None, ()),
        config=make_config(parts=(part,), seeds=(7, 3, 5), n_attempts=4),
    )
    research_stage(bench, mock_llm())
    for index, seed in enumerate((7, 3, 5)):
        realisation = config.realisations[index]
        hashes = set()
        for system in SYSTEMS:
            header, _records = read_log(bench.log_path("control", system, seed))
            assert header.seed == seed
            assert header.dataset_content_sha256 == realisation.content_sha256
            assert header.dataset_version.startswith(f"control_dev-g1s{realisation.seed}-")
            hashes.add(header.dataset_content_sha256)
        assert len(hashes) == 1
    manifest = freeze_stage(bench)
    assert [run["dataset_version"].split("-")[1] for run in manifest["runs"]] == (
        ["g1s41"] * 3 + ["g1s42"] * 3 + ["g1s43"] * 3
    )
    assert validation_stage(bench)["parts"]["control"]["seeds"][1]["seed"] == 3


def test_more_seeds_than_control_markets_is_refused(tmp_path: Path) -> None:
    part, _config = control_part(tmp_path, seeds=(41, 42))
    with pytest.raises(ConfigError, match="lists 2 realisations"):
        DataSource(tmp_path, None, ()).load(part, 2, RESEARCH)


def test_a_control_market_that_does_not_match_its_hash_is_refused(tmp_path: Path) -> None:
    config = dev_control((41,))
    wrong = dataclasses.replace(
        config, realisations=(dataclasses.replace(config.realisations[0], content_sha256="0" * 64),)
    )
    path = tmp_path / "control.toml"
    path.write_text(control_toml(wrong), encoding="utf-8")
    part = PartConfig(name="control", dataset=None, control=str(path))
    with pytest.raises(ControlMismatchError, match="differs from the expected"):
        DataSource(tmp_path, None, ()).load(part, 0, RESEARCH)


def test_the_final_control_realisations_are_protected_like_real_data(tmp_path: Path) -> None:
    # The hashes of the final realisations are what configs/control.toml
    # holds. Here two development markets stand in for them: listed as
    # protected, they are refused by an exploratory run exactly as real data.
    part, config = control_part(tmp_path, seeds=(41, 42))
    final_hashes = [realisation.content_sha256 for realisation in config.realisations]
    source = DataSource(tmp_path, None, final_hashes)
    assert source.load(part, 0, RESEARCH).protected and source.load(part, 1, RESEARCH).protected
    bench = make_bench(
        tmp_path / "run", source=source, config=make_config(parts=(part,), n_attempts=3)
    )
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    with pytest.raises(ProtectedDataError, match="control_dev-g1s41"):
        validation_stage(bench)
    # One protected realisation among open ones is enough.
    only_second = DataSource(tmp_path, None, final_hashes[1:])
    assert not only_second.load(part, 0, RESEARCH).protected
    with pytest.raises(ProtectedDataError, match="control_dev-g1s42"):
        validation_stage(dataclasses.replace(bench, source=only_second))


def test_the_committed_final_control_hashes_are_the_ones_the_command_protects() -> None:
    # The benchmark command reads the protected hashes from configs/control.toml.
    final = load_control(REPO / "configs" / "control.toml")
    assert len(final.realisations) == 8 and final.dataset_id == "control"


def test_a_snapshot_that_does_not_exist_is_an_error(tmp_path: Path) -> None:
    part = PartConfig(name="market", dataset="etf10-00000000-deadbeef", control=None)
    with pytest.raises(Exception, match="etf10-00000000-deadbeef"):
        DataSource(tmp_path, None, ()).load(part, 0, RESEARCH)


# --- real data ---------------------------------------------------------------------------------


def stored_market(tmp_path: Path, kind: str) -> tuple[PartConfig, UniverseConfig]:
    """A small snapshot stored the way a download is, and a universe file's content for it."""
    panel = market()
    meta = SnapshotMeta(
        dataset_id="etf_test",
        label="20260101",
        kind=kind,
        source="test",
        assets=panel.assets,
        parameters={},
        created_utc="2026-01-01T00:00:00+00:00",
        library_versions={},
    )
    manifest = write_snapshot(panel_to_table(panel), meta, tmp_path / "data")

    def day(row: int) -> Any:
        return panel.dates[row].astype("datetime64[D]").astype(object)  # a datetime.date

    universe = UniverseConfig(
        dataset_id="etf_test",
        source="test",
        tickers=panel.assets,
        asset_classes=("x",) * panel.n_assets,
        start=day(0),
        end=day(-1),
        research_end=day(LENGTHS.research_days - 1),
        validation_end=day(LENGTHS.research_days + LENGTHS.validation_days - 1),
        holdout_end=day(-1),
        warmup_days=LENGTHS.warmup_days,
    )
    return PartConfig(name="market", dataset=manifest.dataset_version, control=None), universe


def test_real_market_data_is_protected(tmp_path: Path) -> None:
    # The rule the whole protocol leans on (PLAN.md section 8.3): a snapshot of
    # kind "market" is protected whatever else is configured, and an
    # exploratory run on it stops after research.
    part, universe = stored_market(tmp_path, "market")
    source = DataSource(tmp_path / "data", universe, ())
    dataset = source.load(part, 0, RESEARCH)
    assert dataset.kind == "market" and dataset.protected
    assert dataset.version == part.dataset and len(dataset.file_sha256) == 64
    # The periods come from the dates of the universe configuration.
    assert dataset.splits == make_splits_from_lengths(LENGTHS.total_days, LENGTHS)
    assert dataset.panel.n_days == LENGTHS.research_days
    assert source.load(part, 3, HOLDOUT).panel.n_days == LENGTHS.total_days

    config = make_config(parts=(part,), n_attempts=3, seeds=(0,))
    bench = make_bench(tmp_path / "run", source=source, config=config)
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    with pytest.raises(ProtectedDataError, match="etf_test-20260101"):
        validation_stage(bench)
    assert not (tmp_path / "run" / "validation.json").exists()


def test_market_data_needs_the_universe_configuration(tmp_path: Path) -> None:
    part, _universe = stored_market(tmp_path, "market")
    with pytest.raises(ConfigError, match="needs the universe configuration"):
        DataSource(tmp_path / "data", None, ()).load(part, 0, RESEARCH)


def test_a_synthetic_snapshot_cannot_be_passed_off_as_the_dataset(tmp_path: Path) -> None:
    # Only market data and the bundled demo are named with `dataset`. A stored
    # control snapshot would get its periods from the wrong place.
    part, universe = stored_market(tmp_path, "synthetic")
    with pytest.raises(ConfigError, match="is not market data"):
        DataSource(tmp_path / "data", universe, ()).load(part, 0, RESEARCH)
