"""Build and verify the no-alpha control datasets (PLAN.md section 5.7, D-18).

configs/control.toml lists one seed per realisation together with the content
hash that seed must produce. Building is therefore also a check: if a library
upgrade ever changed the random stream, the hashes would stop matching and the
build would refuse, instead of silently producing a different control.

The realisations listed in the config are the ones the final control run uses.
They are protected like real data: nothing may be tuned on them. Tests and
development use other seeds.
"""

from dataclasses import dataclass
from pathlib import Path

from phantom_alpha.data.config import ControlConfig
from phantom_alpha.data.panel import PricePanel
from phantom_alpha.data.snapshot import (
    SnapshotMeta,
    canonical_table,
    content_sha256,
    load_snapshot,
    panel_to_table,
    snapshot_dir,
    version_name,
    write_snapshot,
)
from phantom_alpha.data.synthetic import (
    GENERATOR_VERSION,
    SyntheticParams,
    generate_panel,
    no_alpha_params,
    synthetic_assets,
)


class ControlMismatchError(Exception):
    """A generated control realisation does not have the hash the config expects."""


@dataclass(frozen=True)
class ControlBuild:
    seed: int
    dataset_version: str
    content_sha256: str
    status: str  # "written" or "already present, verified"


def control_params(config: ControlConfig) -> SyntheticParams:
    if config.generator_version != GENERATOR_VERSION:
        raise ControlMismatchError(
            f"config is for generator version {config.generator_version}, "
            f"this code is version {GENERATOR_VERSION}"
        )
    return no_alpha_params(config.n_assets, config.lengths.total_days)


def control_label(seed: int) -> str:
    return f"g{GENERATOR_VERSION}s{seed}"


def generate_control(config: ControlConfig, seed: int) -> tuple[PricePanel, str]:
    """Generate one realisation and return it with its content hash."""
    panel = generate_panel(control_params(config), seed)
    frame = canonical_table(panel_to_table(panel), panel.assets)
    return panel, content_sha256(frame, panel.assets)


def build_control(
    config: ControlConfig, root: Path, created_utc: str, library_versions: dict[str, str]
) -> list[ControlBuild]:
    """Generate every realisation in the config, check its hash, store it if new."""
    params = control_params(config)
    builds: list[ControlBuild] = []
    for realisation in config.realisations:
        panel, content_hash = generate_control(config, realisation.seed)
        if content_hash != realisation.content_sha256:
            raise ControlMismatchError(
                f"seed {realisation.seed}: generated content hash {content_hash} differs from "
                f"the expected {realisation.content_sha256}. The generator or a library changed."
            )
        label = control_label(realisation.seed)
        version = version_name(config.dataset_id, label, content_hash)
        if snapshot_dir(root, version).exists():
            load_snapshot(version, root)  # raises if the stored files were altered
            status = "already present, verified"
        else:
            meta = SnapshotMeta(
                dataset_id=config.dataset_id,
                label=label,
                kind="synthetic",
                source="phantom_alpha.data.synthetic.generate_panel (no-alpha control)",
                assets=synthetic_assets(config.n_assets),
                parameters={
                    "generator_version": GENERATOR_VERSION,
                    "seed": realisation.seed,
                    **params.as_dict(),
                },
                created_utc=created_utc,
                library_versions=library_versions,
            )
            write_snapshot(panel_to_table(panel), meta, root)
            status = "written"
        builds.append(ControlBuild(realisation.seed, version, content_hash, status))
    return builds
