"""The configuration of the final run, and of the pilot, checked without running anything.

configs/benchmark.toml is the file the one final run will be started with. A
typo in it would cost hours or, worse, give an experiment that is not the one
that was planned. These tests read the file and compare it with what the plan
and the frozen decisions say. They load no market data and call no model.
"""

from pathlib import Path

from phantom_alpha.agents.llm_config import load_llm_config
from phantom_alpha.bench.config import load_benchmark_config
from phantom_alpha.bench.control import check_fresh_seeds
from phantom_alpha.bench.selection import SELECTION_V1
from phantom_alpha.data.config import load_control
from phantom_alpha.data.control import generate_control

REPO = Path(__file__).resolve().parents[1]
FINAL = load_benchmark_config(REPO / "configs" / "benchmark.toml")
PILOT = load_benchmark_config(REPO / "configs" / "pilot.toml")
# Every seed a run was ever made with during development (PROGRESS.md):
# benchmark seeds, and generator seeds of development markets.
DEVELOPMENT_RUN_SEEDS = {0, 1, 2, 11, 12}
DEVELOPMENT_MARKET_SEEDS = {51, 52, 900, 950, 4242, 4243, 4244, 4245, 4246, 4247, 7101, 7102, 7103}


def test_the_final_run_is_the_one_that_was_planned() -> None:
    # PLAN.md section 9.2: the 9B model, 8 seeds, 40 attempts, both LLM systems.
    assert FINAL.systems == ("random", "llm", "llm_reflect")
    assert len(FINAL.seeds) == 8 and FINAL.n_attempts == 40
    # Costs: 5 basis points, and 0 and 10 for the selected strategies (PLAN.md 6.1).
    assert (FINAL.commission_bps, FINAL.slippage_bps) == (0.0, 5.0)
    assert FINAL.sensitivity_bps == (0.0, 10.0)
    # The frozen selection rule (D-69).
    assert FINAL.selection_version == SELECTION_V1.version == "1"
    assert not SELECTION_V1.provisional


def test_the_final_run_uses_seeds_no_development_run_used() -> None:
    assert not set(FINAL.seeds) & DEVELOPMENT_RUN_SEEDS
    assert list(FINAL.seeds) == sorted(FINAL.seeds)


def test_the_final_run_has_the_real_market_and_the_final_control_markets() -> None:
    market, control = FINAL.parts
    assert (market.name, market.control) == ("market", None)
    # The dataset whose manifest is committed (docs/datasets/, D-32).
    assert market.dataset is not None
    assert (REPO / "docs" / "datasets" / market.dataset / "manifest.json").exists()
    assert (control.name, control.control) == ("control", "configs/control.toml")
    # One control market per seed: seed number i runs on realisation number i.
    realisations = load_control(REPO / "configs" / "control.toml").realisations
    assert len(realisations) == len(FINAL.seeds)


def test_the_final_run_uses_the_pinned_local_model() -> None:
    assert FINAL.llm == "configs/llm.toml"
    model = load_llm_config(REPO / FINAL.llm)  # refuses a remote host and an unpinned tag
    assert model.model == "qwen3.5:9b-q4_K_M"
    assert model.host.startswith("http://127.0.0.1")


def test_the_fresh_markets_of_the_final_analysis_are_nobody_elses() -> None:
    analysis = FINAL.control_analysis
    assert analysis is not None and analysis.part == "control"
    # PLAN.md section 8.6, frozen with the rule (D-69): 200 and 200.
    assert (analysis.true_sharpe_paths, analysis.reference_realisations) == (200, 200)
    control = load_control(REPO / "configs" / "control.toml")
    check_fresh_seeds(analysis, control)  # not one of the eight final control markets
    fresh = set(analysis.true_sharpe_seeds()) | set(analysis.reference_seeds())
    assert len(fresh) == 400
    assert not fresh & DEVELOPMENT_MARKET_SEEDS
    assert not fresh & {realisation.seed for realisation in control.realisations}


def test_the_long_random_run_has_the_approved_budget() -> None:
    # 40,000 attempts (D-79, approved in D-80). This test pins that number and
    # nothing else. Whether it is long enough for the agents' running times is
    # a measurement, not something a test of a file can show: the run itself
    # says so (`exhausted` in validation.json). What was measured
    # (docs/measurements/): 822 s for 40,000 attempts on a market of the real
    # shape (188 s for the first 7,500: later attempts are cheaper, because
    # more of them are duplicates), and 191 to 197 s for 8,000 attempts inside
    # the pilot, which agrees with it. The reflecting agent's 40 attempts
    # took 669 to 673 s.
    assert FINAL.time_matched_attempts == 40_000
    assert FINAL.budget("random_long") == 40_000 and FINAL.budget("llm") == 40


def test_the_pilot_differs_from_the_final_run_in_data_and_size_only() -> None:
    assert PILOT.systems == FINAL.systems and PILOT.llm == FINAL.llm
    assert PILOT.selection_version == FINAL.selection_version
    assert (PILOT.commission_bps, PILOT.slippage_bps, PILOT.sensitivity_bps) == (
        FINAL.commission_bps,
        FINAL.slippage_bps,
        FINAL.sensitivity_bps,
    )
    assert PILOT.time_matched_attempts is not None and PILOT.control_analysis is not None
    # Its seeds are not the final run's, and its data is not protected data.
    assert not set(PILOT.seeds) & set(FINAL.seeds)
    assert [part.dataset for part in PILOT.parts] == ["demo", None]
    assert PILOT.parts[1].control == "configs/control_pilot.toml"


def test_the_pilots_markets_are_development_markets_of_the_real_shape() -> None:
    pilot = load_control(REPO / "configs" / "control_pilot.toml")
    final = load_control(REPO / "configs" / "control.toml")
    assert pilot.lengths == final.lengths and pilot.n_assets == final.n_assets
    final_seeds = {realisation.seed for realisation in final.realisations}
    final_hashes = {realisation.content_sha256 for realisation in final.realisations}
    for realisation in pilot.realisations:
        assert realisation.seed not in final_seeds
        assert realisation.content_sha256 not in final_hashes  # so they are not protected
        # The committed hash is the hash of what the generator makes.
        assert generate_control(pilot, realisation.seed)[1] == realisation.content_sha256
    assert PILOT.control_analysis is not None
    check_fresh_seeds(PILOT.control_analysis, pilot)
