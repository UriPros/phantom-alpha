"""Tests for the config files, the bundled demo dataset and the control datasets."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from phantom_alpha.data.config import ConfigError, ControlConfig, load_control, load_universe
from phantom_alpha.data.control import (
    ControlMismatchError,
    build_control,
    control_params,
    generate_control,
)
from phantom_alpha.data.demo import (
    DEMO_PARAMS,
    DEMO_SEED,
    DEMO_SPLIT_LENGTHS,
    demo_dir,
    demo_meta,
    load_demo,
)
from phantom_alpha.data.snapshot import (
    MANIFEST_FILE,
    PRICES_FILE,
    canonical_table,
    content_sha256,
    list_snapshots,
    load_snapshot,
    panel_to_table,
    version_name,
)
from phantom_alpha.data.splits import SplitLengths, make_splits_from_lengths
from phantom_alpha.data.synthetic import GENERATOR_VERSION, generate_panel

REPO = Path(__file__).resolve().parents[2]
UNIVERSE = REPO / "configs" / "universe.toml"
CONTROL = REPO / "configs" / "control.toml"
# Manifest and report of the real dataset the project uses, kept in git so that
# anyone can compare a fresh download against them. (Prices are not in git.)
REAL_DATASET = REPO / "docs" / "datasets" / "etf10-20261111-a0f9ff85"

# --- configs/universe.toml -----------------------------------------------------------


def test_universe_config_is_the_one_in_the_plan() -> None:
    config = load_universe(UNIVERSE)
    assert config.dataset_id == "etf10"
    assert config.tickers == ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ")
    assert len(config.asset_classes) == 10
    assert (config.start, config.end) == (date(2005, 1, 3), date(2025, 12, 31))
    assert config.research_end == date(2016, 12, 30)
    assert config.validation_end == date(2020, 12, 31)
    assert config.holdout_end == date(2025, 12, 31)
    assert config.warmup_days == 252 + 21  # longest feature window + longest skip
    assert config.split_config.research_end == np.datetime64("2016-12-30")


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


VALID_UNIVERSE = """
dataset_id = "x"
source = "yahoo"
start = 2020-01-01
end = 2020-12-31
[splits]
research_end = 2020-06-30
validation_end = 2020-09-30
holdout_end = 2020-12-31
warmup_days = 10
[[assets]]
ticker = "AAA"
asset_class = "a"
[[assets]]
ticker = "BBB"
asset_class = "b"
"""


def test_a_valid_universe_config_loads(tmp_path: Path) -> None:
    assert load_universe(write_config(tmp_path, VALID_UNIVERSE)).tickers == ("AAA", "BBB")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('dataset_id = "x"\n', "", "missing 'dataset_id'"),
        ("warmup_days = 10", 'warmup_days = "ten"', "must be int"),
        ("warmup_days = 10", "warmup_days = true", "must be int"),
        ("warmup_days = 10", "warmup_days = -1", "must not be negative"),
        ("research_end = 2020-06-30", "research_end = 2020-10-15", "dates must satisfy"),
        ("holdout_end = 2020-12-31", "holdout_end = 2021-03-31", "dates must satisfy"),
        ("start = 2020-01-01", 'start = "2020-01-01"', "must be date"),
        ('ticker = "BBB"', 'ticker = "AAA"', "distinct"),
        ("[splits]", "[spilts]", "missing"),
    ],
)
def test_broken_universe_configs_are_rejected(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    assert old in VALID_UNIVERSE
    with pytest.raises(ConfigError, match=message):
        load_universe(write_config(tmp_path, VALID_UNIVERSE.replace(old, new)))


def test_missing_and_malformed_files_are_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_universe(tmp_path / "nothing.toml")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_universe(write_config(tmp_path, "this is = = not toml"))


# --- the bundled demo dataset ----------------------------------------------------------


def test_demo_dataset_loads_and_passes_its_integrity_checks() -> None:
    panel, manifest = load_demo()
    assert manifest.dataset_version == "demo-g1s20261111-8d3a40ef"
    assert (panel.n_days, panel.n_assets) == (1500, 8)
    assert manifest.kind == "synthetic"


def test_demo_directory_holds_exactly_the_snapshot() -> None:
    names = {p.name for p in demo_dir().iterdir() if p.name != "__pycache__"}
    assert names == {"__init__.py", PRICES_FILE, MANIFEST_FILE}


def test_demo_file_is_what_the_generator_produces_today() -> None:
    # If this fails after a library upgrade, the generator's output has
    # changed. The committed file stays the source of truth (D-16), but the
    # control datasets, which are regenerated rather than committed, would
    # change too: see test_control_realisations_reproduce_their_recorded_hashes.
    _, manifest = load_demo()
    panel = generate_panel(DEMO_PARAMS, DEMO_SEED)
    frame = canonical_table(panel_to_table(panel), panel.assets)
    assert content_sha256(frame, panel.assets) == manifest.content_sha256


def test_demo_manifest_records_how_the_file_was_made() -> None:
    _, manifest = load_demo()
    expected = demo_meta({})
    assert manifest.label == expected.label
    assert manifest.assets == expected.assets
    # JSON has no tuples, so compare through JSON (tuples become lists).
    assert manifest.parameters == json.loads(json.dumps(expected.parameters))


def test_demo_splits_cover_the_whole_dataset() -> None:
    panel, _ = load_demo()
    splits = make_splits_from_lengths(panel.n_days, DEMO_SPLIT_LENGTHS)
    assert splits.holdout.end == panel.n_days
    assert (splits.research.n_days, splits.validation.n_days, splits.holdout.n_days) == (
        627,
        300,
        300,
    )


# --- the no-alpha control ---------------------------------------------------------------


def test_control_config_loads() -> None:
    config = load_control(CONTROL)
    assert config.dataset_id == "control"
    assert config.generator_version == GENERATOR_VERSION
    assert len(config.realisations) == 8
    assert all(len(r.content_sha256) == 64 for r in config.realisations)


def test_control_has_the_shape_of_the_real_dataset() -> None:
    config = load_control(CONTROL)
    universe = load_universe(UNIVERSE)
    real = json.loads((REAL_DATASET / "report.json").read_text())
    real_manifest = json.loads((REAL_DATASET / MANIFEST_FILE).read_text())

    assert real_manifest["assets"] == list(universe.tickers)
    assert config.n_assets == real["n_assets"] == len(universe.tickers)
    assert config.lengths.total_days == real["n_dates"]
    assert config.lengths.research_days == real["splits"]["research_days"]
    assert config.lengths.validation_days == real["splits"]["validation_days"]
    assert config.lengths.holdout_days == real["splits"]["holdout_days"]
    assert config.lengths.warmup_days == real["splits"]["warmup_days"] == universe.warmup_days


def test_control_realisations_reproduce_their_recorded_hashes() -> None:
    # Regenerates all eight final control datasets (about a second) and checks
    # each against the hash committed in configs/control.toml. Only the hash is
    # looked at; no strategy is run and no return is inspected.
    config = load_control(CONTROL)
    for realisation in config.realisations:
        panel, content_hash = generate_control(config, realisation.seed)
        assert content_hash == realisation.content_sha256, f"seed {realisation.seed}"
        assert (panel.n_days, panel.n_assets) == (config.lengths.total_days, config.n_assets)


def small_control(tmp_path: Path, seeds: tuple[int, ...] = (1, 2)) -> ControlConfig:
    """A tiny control config (development seeds) with correct hashes."""
    lengths = SplitLengths(research_days=40, validation_days=10, holdout_days=10, warmup_days=5)
    unhashed = ControlConfig("control", GENERATOR_VERSION, 3, lengths, ())
    lines = [
        'dataset_id = "control"',
        f"generator_version = {GENERATOR_VERSION}",
        "n_assets = 3",
        "[splits]",
        "research_days = 40",
        "validation_days = 10",
        "holdout_days = 10",
        "warmup_days = 5",
    ]
    for seed in seeds:
        _, content_hash = generate_control(unhashed, seed)
        lines += ["[[realisations]]", f"seed = {seed}", f'content_sha256 = "{content_hash}"']
    return load_control(write_config(tmp_path, "\n".join(lines) + "\n"))


def test_building_the_control_writes_verifiable_snapshots(tmp_path: Path) -> None:
    config = small_control(tmp_path)
    builds = build_control(config, tmp_path, "2026-01-01T00:00:00+00:00", {"numpy": "x"})

    assert [b.status for b in builds] == ["written", "written"]
    assert list_snapshots(tmp_path) == sorted(b.dataset_version for b in builds)
    for build, realisation in zip(builds, config.realisations, strict=True):
        expected = version_name("control", f"g1s{realisation.seed}", realisation.content_sha256)
        assert build.dataset_version == expected
        panel, manifest = load_snapshot(build.dataset_version, tmp_path)
        assert (panel.n_days, panel.n_assets) == (60, 3)
        assert manifest.parameters["seed"] == realisation.seed
        assert manifest.parameters["momentum_strength"] == 0.0


def test_building_the_control_twice_writes_nothing_new(tmp_path: Path) -> None:
    config = small_control(tmp_path)
    build_control(config, tmp_path, "2026-01-01T00:00:00+00:00", {})
    again = build_control(config, tmp_path, "2027-01-01T00:00:00+00:00", {})
    assert [b.status for b in again] == ["already present, verified"] * 2


def test_a_control_that_does_not_match_its_recorded_hash_is_refused(tmp_path: Path) -> None:
    config = small_control(tmp_path)
    wrong = ControlConfig(
        config.dataset_id,
        config.generator_version,
        config.n_assets,
        config.lengths,
        (config.realisations[0], type(config.realisations[1])(seed=2, content_sha256="0" * 64)),
    )
    with pytest.raises(ControlMismatchError, match="seed 2"):
        build_control(wrong, tmp_path / "out", "2026-01-01T00:00:00+00:00", {})


def test_a_config_for_another_generator_version_is_refused(tmp_path: Path) -> None:
    config = small_control(tmp_path)
    other = ControlConfig(
        config.dataset_id,
        GENERATOR_VERSION + 1,
        config.n_assets,
        config.lengths,
        config.realisations,
    )
    with pytest.raises(ControlMismatchError, match="generator version"):
        control_params(other)


def test_control_seeds_must_be_distinct(tmp_path: Path) -> None:
    text = (
        'dataset_id = "control"\ngenerator_version = 1\nn_assets = 3\n'
        "[splits]\nresearch_days = 40\nvalidation_days = 10\nholdout_days = 10\nwarmup_days = 5\n"
        '[[realisations]]\nseed = 1\ncontent_sha256 = "a"\n'
        '[[realisations]]\nseed = 1\ncontent_sha256 = "b"\n'
    )
    with pytest.raises(ConfigError, match="distinct"):
        load_control(write_config(tmp_path, text))
