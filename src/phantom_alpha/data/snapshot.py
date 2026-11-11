"""Immutable, hash-checked dataset snapshots (PLAN.md section 5.4).

A snapshot is a directory holding two files:

    prices.parquet   one row per (date, asset): the price table
    manifest.json    where the data came from, and two SHA-256 hashes

The two hashes answer different questions:
    file_sha256      "are these the exact bytes that were written?"
    content_sha256   "is this the same table?", computed from a canonical text
                     rendering of the values, so it does not change if a newer
                     parquet library writes the same numbers differently.

The dataset version is `<dataset id>-<label>-<first 8 hex of content hash>`, so
the name itself changes whenever one number changes. Writing never overwrites
(rule 8 in CLAUDE.md) and loading always re-checks both hashes.

Time: nothing here looks across rows; this module only stores and retrieves.
"""

import hashlib
import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from phantom_alpha.data.panel import PricePanel

SCHEMA_VERSION = 1
REQUIRED_COLUMNS = ("date", "asset", "open", "close", "adj_close")
PRICE_COLUMNS = ("open", "close", "adj_close")
OPTIONAL_COLUMNS = ("high", "low", "volume", "dividend", "split")
PRICES_FILE = "prices.parquet"
MANIFEST_FILE = "manifest.json"

# Names go into directory names and into comma-separated text, so keep them plain.
_NAME_PATTERN = re.compile(r"[A-Za-z0-9._]+")


class SnapshotError(Exception):
    """A table cannot be stored as a snapshot, or a snapshot cannot be read."""


class SnapshotExistsError(SnapshotError):
    """The snapshot version already exists. Snapshots are never overwritten."""


class SnapshotIntegrityError(SnapshotError):
    """The files of a snapshot do not match the hashes in its manifest."""


@dataclass(frozen=True)
class SnapshotMeta:
    """What the caller knows about a table before it is stored.

    created_utc is passed in by the caller instead of being read from the clock
    here, so that this module stays deterministic. It is metadata only and has
    no influence on the hashes or on the version name.
    """

    dataset_id: str  # "etf10", "demo", "control"
    label: str  # download date such as "20261111", or a generator label such as "seed7"
    kind: str  # "market" or "synthetic"
    source: str
    assets: tuple[str, ...]  # column order of the panel
    parameters: Mapping[str, object]  # download or generator parameters; must be JSON-compatible
    created_utc: str
    library_versions: Mapping[str, str]


@dataclass(frozen=True)
class DatasetManifest:
    """The contents of manifest.json."""

    schema_version: int
    dataset_version: str
    dataset_id: str
    label: str
    kind: str
    source: str
    assets: tuple[str, ...]
    columns: tuple[str, ...]
    first_date: str
    last_date: str
    n_dates: int
    n_rows: int
    parameters: Mapping[str, object]
    created_utc: str
    library_versions: Mapping[str, str]
    file_sha256: str
    content_sha256: str


# --- canonical form and hashes -------------------------------------------------


def canonical_table(table: pd.DataFrame, assets: tuple[str, ...]) -> pd.DataFrame:
    """Validate a price table and put it in the one canonical form.

    Canonical form: known columns in a fixed order; `date` as "YYYY-MM-DD"
    text; numbers as float64; rows sorted by date, then by the asset's position
    in `assets`. Raises SnapshotError if the table is not a complete panel:
    every asset must have exactly one row on every date, with finite, positive
    prices. Missing data is an error to be reported, never something to fill in.
    """
    for name in assets:
        if not _NAME_PATTERN.fullmatch(name):
            raise SnapshotError(f"asset name {name!r} must use only letters, digits, '.' and '_'")
    if len(set(assets)) != len(assets) or not assets:
        raise SnapshotError("assets must be a non-empty list of distinct names")

    present = list(table.columns)
    missing = [c for c in REQUIRED_COLUMNS if c not in present]
    unknown = [c for c in present if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS]
    if missing or unknown:
        raise SnapshotError(f"bad columns: missing {missing}, unknown {unknown}")
    columns = [c for c in REQUIRED_COLUMNS + OPTIONAL_COLUMNS if c in present]

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(table["date"]).dt.strftime("%Y-%m-%d").astype(str),
            "asset": table["asset"].astype(str),
        }
    )
    for column in columns[2:]:
        frame[column] = table[column].astype("float64")

    found = set(frame["asset"].unique().tolist())
    if found != set(assets):
        raise SnapshotError(
            f"assets in the table {sorted(found)} differ from the expected {sorted(assets)}"
        )
    if bool(frame.duplicated(["date", "asset"]).any()):
        raise SnapshotError("the table has more than one row for some (date, asset)")

    position = {name: index for index, name in enumerate(assets)}
    frame["_position"] = frame["asset"].map(position)
    # mergesort is a stable sort; with no duplicate keys any sort gives the same
    # result, but naming it keeps the order independent of pandas' default.
    frame = frame.sort_values(["date", "_position"], kind="mergesort")
    frame = frame.drop(columns="_position").reset_index(drop=True)

    n_dates = int(frame["date"].nunique())
    if len(frame) != n_dates * len(assets):
        per_asset = frame.groupby("asset").size()
        short = {str(k): int(v) for k, v in per_asset.items() if int(v) != n_dates}
        raise SnapshotError(
            f"not a complete panel: {n_dates} dates in total, but rows per asset are {short}"
        )
    for column in PRICE_COLUMNS:
        values = frame[column].to_numpy(dtype=np.float64)
        if not bool(np.all(np.isfinite(values))) or not bool(np.all(values > 0.0)):
            raise SnapshotError(f"column {column!r} has a missing or non-positive price")
    return frame


def content_sha256(frame: pd.DataFrame, assets: tuple[str, ...]) -> str:
    """SHA-256 of the canonical text rendering of a canonical table.

    One header (schema, asset order, columns) and one line per row. Floats are
    written with repr(), which gives the shortest text that reads back as
    exactly the same 64-bit value, on every platform.
    """
    columns = list(frame.columns)
    hasher = hashlib.sha256()
    header = (
        f"phantom-alpha snapshot schema {SCHEMA_VERSION}\n"
        f"assets: {','.join(assets)}\n"
        f"columns: {','.join(columns)}\n"
    )
    hasher.update(header.encode("utf-8"))
    values_by_column = [frame[column].tolist() for column in columns]
    # zip(*lists) walks the columns in parallel, giving one tuple per row.
    for row in zip(*values_by_column, strict=True):
        line = ",".join(repr(v) if isinstance(v, float) else str(v) for v in row)
        hasher.update(line.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, read in chunks so large files need little memory."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        # iter(callable, sentinel) calls handle.read(...) until it returns b"".
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def version_name(dataset_id: str, label: str, content_hash: str) -> str:
    return f"{dataset_id}-{label}-{content_hash[:8]}"


# --- conversion between the stored table and the engine's arrays ---------------


def table_to_panel(frame: pd.DataFrame, assets: tuple[str, ...]) -> PricePanel:
    """Turn a canonical table into (T, N) arrays.

    Because the rows are sorted by date and then by asset position, the values
    of a column are already in row-major order: reshape is all it takes.
    """
    n_assets = len(assets)
    n_dates = len(frame) // n_assets
    dates = np.array(frame["date"].to_numpy()[::n_assets], dtype="datetime64[D]")

    def column(name: str) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        return frame[name].to_numpy(dtype=np.float64).reshape(n_dates, n_assets)

    return PricePanel(
        dates=dates,
        assets=assets,
        open=column("open"),
        close=column("close"),
        adj_close=column("adj_close"),
    )


def panel_to_table(panel: PricePanel) -> pd.DataFrame:
    """The inverse of table_to_panel, for panels that were generated in memory."""
    dates = np.datetime_as_string(panel.dates, unit="D")
    return pd.DataFrame(
        {
            "date": np.repeat(dates, panel.n_assets),
            "asset": np.tile(np.array(panel.assets), panel.n_days),
            "open": panel.open.reshape(-1),
            "close": panel.close.reshape(-1),
            "adj_close": panel.adj_close.reshape(-1),
        }
    )


# --- writing ---------------------------------------------------------------------


def snapshot_dir(root: Path, dataset_version: str) -> Path:
    return root / "snapshots" / dataset_version


def write_snapshot(table: pd.DataFrame, meta: SnapshotMeta, root: Path) -> DatasetManifest:
    """Store a table as a new snapshot under root/snapshots/<dataset_version>/.

    Raises SnapshotExistsError if that version already exists: the same data
    is never written twice and different data can never take over a name.
    The files are written to a temporary directory and renamed at the end, so
    an interrupted write cannot leave a half-finished snapshot behind.
    """
    for part in (meta.dataset_id, meta.label):
        if not _NAME_PATTERN.fullmatch(part):
            raise SnapshotError(f"{part!r} must use only letters, digits, '.' and '_'")

    frame = canonical_table(table, meta.assets)
    content_hash = content_sha256(frame, meta.assets)
    version = version_name(meta.dataset_id, meta.label, content_hash)
    final_dir = snapshot_dir(root, version)
    if final_dir.exists():
        raise SnapshotExistsError(f"snapshot {version} already exists at {final_dir}")

    partial_dir = final_dir.with_name(f".{version}.partial")
    if partial_dir.exists():
        shutil.rmtree(partial_dir)  # left over from an interrupted write
    partial_dir.mkdir(parents=True)

    prices_path = partial_dir / PRICES_FILE
    frame.to_parquet(prices_path, engine="pyarrow", index=False)

    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        dataset_version=version,
        dataset_id=meta.dataset_id,
        label=meta.label,
        kind=meta.kind,
        source=meta.source,
        assets=meta.assets,
        columns=tuple(frame.columns),
        first_date=str(frame["date"].iloc[0]),
        last_date=str(frame["date"].iloc[-1]),
        n_dates=len(frame) // len(meta.assets),
        n_rows=len(frame),
        parameters=dict(meta.parameters),
        created_utc=meta.created_utc,
        library_versions=dict(meta.library_versions),
        file_sha256=file_sha256(prices_path),
        content_sha256=content_hash,
    )
    manifest_path = partial_dir / MANIFEST_FILE
    # asdict turns the dataclass into a plain dict; sort_keys makes the file
    # identical however the fields happen to be ordered.
    manifest_path.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for path in (prices_path, manifest_path):
        path.chmod(0o444)  # read-only for everyone
    partial_dir.rename(final_dir)
    return manifest


# --- reading ---------------------------------------------------------------------


def read_manifest(directory: Path) -> DatasetManifest:
    """Read manifest.json. This checks nothing; load_snapshot_dir does the checking."""
    path = directory / MANIFEST_FILE
    if not path.is_file():
        raise SnapshotError(f"no manifest at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        return DatasetManifest(
            schema_version=int(raw["schema_version"]),
            dataset_version=str(raw["dataset_version"]),
            dataset_id=str(raw["dataset_id"]),
            label=str(raw["label"]),
            kind=str(raw["kind"]),
            source=str(raw["source"]),
            assets=tuple(str(a) for a in raw["assets"]),
            columns=tuple(str(c) for c in raw["columns"]),
            first_date=str(raw["first_date"]),
            last_date=str(raw["last_date"]),
            n_dates=int(raw["n_dates"]),
            n_rows=int(raw["n_rows"]),
            parameters=dict(raw["parameters"]),
            created_utc=str(raw["created_utc"]),
            library_versions={str(k): str(v) for k, v in raw["library_versions"].items()},
            file_sha256=str(raw["file_sha256"]),
            content_sha256=str(raw["content_sha256"]),
        )
    except KeyError as error:
        raise SnapshotError(f"manifest at {path} lacks the field {error}") from error


def load_snapshot_table(directory: Path) -> tuple[pd.DataFrame, DatasetManifest]:
    """Read a snapshot directory as a canonical table, verifying everything.

    Raises SnapshotIntegrityError if the file bytes, the table contents, the
    version name or the row counts disagree with the manifest.
    """
    manifest = read_manifest(directory)
    if manifest.schema_version != SCHEMA_VERSION:
        raise SnapshotError(f"unsupported snapshot schema {manifest.schema_version}")
    prices_path = directory / PRICES_FILE
    if not prices_path.is_file():
        raise SnapshotIntegrityError(f"{prices_path} is missing")
    if file_sha256(prices_path) != manifest.file_sha256:
        raise SnapshotIntegrityError(
            f"{prices_path} does not match the file hash in its manifest: "
            "the file was changed or replaced after the snapshot was written"
        )
    frame = canonical_table(pd.read_parquet(prices_path, engine="pyarrow"), manifest.assets)
    content_hash = content_sha256(frame, manifest.assets)
    if content_hash != manifest.content_sha256:
        raise SnapshotIntegrityError(
            f"the table in {prices_path} does not match the content hash in its manifest"
        )
    expected_version = version_name(manifest.dataset_id, manifest.label, content_hash)
    if manifest.dataset_version != expected_version:
        raise SnapshotIntegrityError(
            f"manifest names version {manifest.dataset_version}, "
            f"but its contents are version {expected_version}"
        )
    if len(frame) != manifest.n_rows or tuple(frame.columns) != manifest.columns:
        raise SnapshotIntegrityError("row count or columns differ from the manifest")
    return frame, manifest


def load_snapshot_dir(directory: Path) -> tuple[PricePanel, DatasetManifest]:
    """Read and verify a snapshot directory, returning the engine's arrays."""
    frame, manifest = load_snapshot_table(directory)
    return table_to_panel(frame, manifest.assets), manifest


def load_snapshot(dataset_version: str, root: Path) -> tuple[PricePanel, DatasetManifest]:
    """Load root/snapshots/<dataset_version>/, verifying hashes and the version name."""
    directory = snapshot_dir(root, dataset_version)
    if not directory.is_dir():
        raise SnapshotError(f"no snapshot {dataset_version} under {root}")
    panel, manifest = load_snapshot_dir(directory)
    if manifest.dataset_version != dataset_version:
        raise SnapshotIntegrityError(
            f"directory {directory} contains version {manifest.dataset_version}"
        )
    return panel, manifest


def list_snapshots(root: Path) -> list[str]:
    """Names of the snapshot versions under root, sorted. Nothing is verified."""
    base = root / "snapshots"
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / MANIFEST_FILE).is_file())
