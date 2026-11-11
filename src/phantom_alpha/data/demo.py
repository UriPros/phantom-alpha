"""The bundled synthetic demo dataset (PLAN.md section 5.6).

The dataset is a snapshot (prices.parquet + manifest.json) committed inside the
package, in src/phantom_alpha/demo_data/. The committed file is the source of
truth, loaded through the same hash-checking loader as real data.
scripts/make_demo_data.py shows how it was produced from the constants below.

The demo market has something to find on purpose: a weak momentum effect
(assets that did relatively well over the last 126 days get a slightly higher
expected return). It also has unequal assets and volatility regimes, to look
like a market. None of that is in the no-alpha control.
"""

from importlib import resources
from pathlib import Path

from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.snapshot import DatasetManifest, SnapshotMeta, load_snapshot_dir
from phantom_alpha.data.splits import SplitLengths
from phantom_alpha.data.synthetic import GENERATOR_VERSION, SyntheticParams, synthetic_assets

DEMO_SEED = 20261111
DEMO_PARAMS = SyntheticParams(
    n_assets=8,
    n_days=1500,
    annual_drift=(0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09),
    annual_vol=(0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.21, 0.24),
    correlation=0.3,
    overnight_share=0.3,
    regime_vol_multipliers=(0.8, 1.8),
    regime_persistence=0.98,
    momentum_strength=0.0003,
    momentum_lookback=126,
    dividend_every=63,
    dividend_yield=0.004,
    start_price=100.0,
)
# 900 research days (the first 273 are warm-up), 300 validation, 300 holdout.
DEMO_SPLIT_LENGTHS = SplitLengths(
    research_days=900, validation_days=300, holdout_days=300, warmup_days=273
)
# Fixed, so that rebuilding the file gives the same manifest text.
DEMO_CREATED_UTC = "2026-11-11T00:00:00+00:00"


def demo_meta(library_versions: dict[str, str]) -> SnapshotMeta:
    """The metadata the demo snapshot is written with."""
    return SnapshotMeta(
        dataset_id="demo",
        label=f"g{GENERATOR_VERSION}s{DEMO_SEED}",
        kind="synthetic",
        source="phantom_alpha.data.synthetic.generate_panel",
        assets=synthetic_assets(DEMO_PARAMS.n_assets),
        parameters={
            "generator_version": GENERATOR_VERSION,
            "seed": DEMO_SEED,
            **DEMO_PARAMS.as_dict(),  # ** unpacks a dict's entries into this one
        },
        created_utc=DEMO_CREATED_UTC,
        library_versions=library_versions,
    )


def demo_dir() -> Path:
    """Where the bundled snapshot lives once the package is installed.

    importlib.resources finds files that ship inside a package, wherever the
    package was installed, instead of guessing paths relative to this file.
    """
    return Path(str(resources.files("phantom_alpha.demo_data")))


def load_demo() -> tuple[PricePanel, DatasetManifest]:
    """Load the bundled demo snapshot, verifying both hashes."""
    return load_snapshot_dir(demo_dir())
