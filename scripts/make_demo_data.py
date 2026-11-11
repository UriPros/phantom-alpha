#!/usr/bin/env python3
"""Rebuild the bundled demo dataset in src/phantom_alpha/demo_data/.

The committed files are the source of truth (D-16). This script documents
where they came from and lets anyone check that the generator still produces
the same table: tests/data/test_demo.py does that check on every test run.

    uv run python scripts/make_demo_data.py

It refuses to overwrite existing files. Delete them first if a new demo
dataset is really intended, and expect every demo number to change.
"""

import shutil
import sys
import tempfile
from pathlib import Path

from phantom_alpha.data.demo import DEMO_PARAMS, DEMO_SEED, demo_meta
from phantom_alpha.data.snapshot import (
    MANIFEST_FILE,
    PRICES_FILE,
    panel_to_table,
    snapshot_dir,
    write_snapshot,
)
from phantom_alpha.data.sources import library_versions
from phantom_alpha.data.synthetic import generate_panel

TARGET = Path(__file__).resolve().parents[1] / "src" / "phantom_alpha" / "demo_data"


def main() -> int:
    existing = [name for name in (PRICES_FILE, MANIFEST_FILE) if (TARGET / name).exists()]
    if existing:
        print(f"refusing to overwrite {existing} in {TARGET}", file=sys.stderr)
        return 1
    panel = generate_panel(DEMO_PARAMS, DEMO_SEED)
    # Write a normal snapshot into a temporary directory, then copy its two
    # files into the package. `with` deletes the temporary directory afterwards.
    with tempfile.TemporaryDirectory() as scratch:
        manifest = write_snapshot(
            panel_to_table(panel), demo_meta(library_versions()), Path(scratch)
        )
        source = snapshot_dir(Path(scratch), manifest.dataset_version)
        for name in (PRICES_FILE, MANIFEST_FILE):
            shutil.copyfile(source / name, TARGET / name)
    print(f"wrote {manifest.dataset_version} to {TARGET}")
    print(f"content sha256 {manifest.content_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
