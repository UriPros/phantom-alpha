"""Tests for the snapshot store: immutability, integrity, canonical hashing."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phantom_alpha.data.snapshot import (
    MANIFEST_FILE,
    PRICES_FILE,
    SnapshotError,
    SnapshotExistsError,
    SnapshotIntegrityError,
    SnapshotMeta,
    canonical_table,
    content_sha256,
    file_sha256,
    list_snapshots,
    load_snapshot,
    load_snapshot_dir,
    panel_to_table,
    snapshot_dir,
    table_to_panel,
    write_snapshot,
)
from tests.data.helpers import ASSETS, make_meta, make_table

# --- round trip ----------------------------------------------------------------


def test_write_then_load_returns_the_same_prices(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    # tmp_path is a pytest fixture: a fresh empty directory for this one test.
    manifest = write_snapshot(table, meta, tmp_path)
    panel, loaded = load_snapshot(manifest.dataset_version, tmp_path)

    assert loaded == manifest
    assert panel.assets == ASSETS
    np.testing.assert_array_equal(
        panel.dates, np.array(["2020-01-02", "2020-01-03", "2020-01-06"], dtype="datetime64[D]")
    )
    # Column 0 is AAA, column 1 is BBB; one row per date.
    np.testing.assert_array_equal(panel.open, [[10.0, 20.0], [10.5, 19.0], [11.0, 19.5]])
    np.testing.assert_array_equal(panel.close, [[10.2, 19.5], [10.8, 19.2], [11.5, 20.0]])
    np.testing.assert_array_equal(panel.adj_close, [[9.9, 19.0], [10.5, 18.9], [11.5, 20.0]])


def test_manifest_describes_the_table(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    manifest = write_snapshot(table, meta, tmp_path)
    assert manifest.dataset_version == f"unit-t1-{manifest.content_sha256[:8]}"
    assert (manifest.first_date, manifest.last_date) == ("2020-01-02", "2020-01-06")
    assert (manifest.n_dates, manifest.n_rows) == (3, 6)
    assert manifest.columns == ("date", "asset", "open", "close", "adj_close")
    assert manifest.parameters == {"note": "hand-written table"}
    directory = snapshot_dir(tmp_path, manifest.dataset_version)
    assert manifest.file_sha256 == file_sha256(directory / PRICES_FILE)


def test_panel_and_table_convert_both_ways(table: pd.DataFrame) -> None:
    frame = canonical_table(table, ASSETS)
    again = canonical_table(panel_to_table(table_to_panel(frame, ASSETS)), ASSETS)
    pd.testing.assert_frame_equal(again, frame)


# --- immutability --------------------------------------------------------------


def test_the_same_data_cannot_be_written_twice(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    manifest = write_snapshot(table, meta, tmp_path)
    prices = snapshot_dir(tmp_path, manifest.dataset_version) / PRICES_FILE
    before = prices.read_bytes()
    with pytest.raises(SnapshotExistsError):
        write_snapshot(table, meta, tmp_path)
    assert prices.read_bytes() == before


def test_different_data_gets_a_different_version_and_both_survive(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    first = write_snapshot(table, meta, tmp_path)
    changed = table.copy()
    changed.loc[0, "close"] = 10.3
    second = write_snapshot(changed, meta, tmp_path)
    assert first.dataset_version != second.dataset_version
    assert list_snapshots(tmp_path) == sorted([first.dataset_version, second.dataset_version])
    load_snapshot(first.dataset_version, tmp_path)  # the first one is untouched and still valid


def test_snapshot_files_are_read_only(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    manifest = write_snapshot(table, meta, tmp_path)
    directory = snapshot_dir(tmp_path, manifest.dataset_version)
    for name in (PRICES_FILE, MANIFEST_FILE):
        mode = (directory / name).stat().st_mode & 0o777  # the permission bits
        assert mode == 0o444


def test_a_leftover_partial_directory_does_not_block_writing(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    version = f"unit-t1-{content_sha256(canonical_table(table, ASSETS), ASSETS)[:8]}"
    leftover = tmp_path / "snapshots" / f".{version}.partial"
    leftover.mkdir(parents=True)
    (leftover / "junk").write_text("from an interrupted run")
    manifest = write_snapshot(table, meta, tmp_path)
    assert manifest.dataset_version == version
    assert not leftover.exists()
    assert list_snapshots(tmp_path) == [version]


def test_the_timestamp_does_not_change_the_version_or_the_hashes(
    tmp_path: Path, table: pd.DataFrame
) -> None:
    first = write_snapshot(
        table, make_meta(created_utc="2026-01-01T00:00:00+00:00"), tmp_path / "a"
    )
    second = write_snapshot(
        table, make_meta(created_utc="2030-06-30T12:00:00+00:00"), tmp_path / "b"
    )
    assert first.dataset_version == second.dataset_version
    assert first.content_sha256 == second.content_sha256


# --- the canonical content hash --------------------------------------------------


def test_content_hash_is_the_sha256_of_a_documented_text() -> None:
    # Pins the format: if this test has to change, every dataset version changes.
    frame = canonical_table(make_table(), ASSETS)
    text = (
        "phantom-alpha snapshot schema 1\n"
        "assets: AAA,BBB\n"
        "columns: date,asset,open,close,adj_close\n"
        "2020-01-02,AAA,10.0,10.2,9.9\n"
        "2020-01-02,BBB,20.0,19.5,19.0\n"
        "2020-01-03,AAA,10.5,10.8,10.5\n"
        "2020-01-03,BBB,19.0,19.2,18.9\n"
        "2020-01-06,AAA,11.0,11.5,11.5\n"
        "2020-01-06,BBB,19.5,20.0,20.0\n"
    )
    assert content_sha256(frame, ASSETS) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_content_hash_ignores_row_and_column_order_of_the_input(table: pd.DataFrame) -> None:
    expected = content_sha256(canonical_table(table, ASSETS), ASSETS)
    shuffled = table.iloc[[5, 2, 0, 3, 1, 4]][["close", "asset", "adj_close", "date", "open"]]
    assert content_sha256(canonical_table(shuffled, ASSETS), ASSETS) == expected


def test_content_hash_depends_on_the_asset_order(table: pd.DataFrame) -> None:
    # The order is the column order of the panel, which breaks ties between assets.
    one = content_sha256(canonical_table(table, ("AAA", "BBB")), ("AAA", "BBB"))
    other = content_sha256(canonical_table(table, ("BBB", "AAA")), ("BBB", "AAA"))
    assert one != other


def test_content_hash_sees_the_smallest_possible_change(table: pd.DataFrame) -> None:
    changed = table.copy()
    # nextafter gives the next representable double: a change in the last bit.
    changed.loc[3, "adj_close"] = np.nextafter(changed.loc[3, "adj_close"], np.inf)
    assert content_sha256(canonical_table(changed, ASSETS), ASSETS) != content_sha256(
        canonical_table(table, ASSETS), ASSETS
    )


def test_dates_given_as_timestamps_hash_like_dates_given_as_text(table: pd.DataFrame) -> None:
    as_timestamps = table.copy()
    as_timestamps["date"] = pd.to_datetime(as_timestamps["date"])
    assert content_sha256(canonical_table(as_timestamps, ASSETS), ASSETS) == content_sha256(
        canonical_table(table, ASSETS), ASSETS
    )


# --- tables that are not complete panels ------------------------------------------


def test_a_missing_row_is_refused(table: pd.DataFrame) -> None:
    with pytest.raises(SnapshotError, match="not a complete panel"):
        canonical_table(table.drop(index=3), ASSETS)


def test_a_duplicate_row_is_refused(table: pd.DataFrame) -> None:
    with pytest.raises(SnapshotError, match="more than one row"):
        canonical_table(pd.concat([table, table.iloc[[0]]]), ASSETS)


@pytest.mark.parametrize("bad_value", [np.nan, 0.0, -1.0, np.inf])
def test_a_bad_price_is_refused(table: pd.DataFrame, bad_value: float) -> None:
    table.loc[2, "open"] = bad_value
    with pytest.raises(SnapshotError, match="missing or non-positive"):
        canonical_table(table, ASSETS)


def test_unknown_and_missing_columns_are_refused(table: pd.DataFrame) -> None:
    with pytest.raises(SnapshotError, match="unknown"):
        canonical_table(table.assign(surprise=1.0), ASSETS)
    with pytest.raises(SnapshotError, match="missing"):
        canonical_table(table.drop(columns="adj_close"), ASSETS)


def test_assets_must_match_the_expected_list(table: pd.DataFrame) -> None:
    with pytest.raises(SnapshotError, match="differ from the expected"):
        canonical_table(table, ("AAA", "CCC"))
    with pytest.raises(SnapshotError, match="letters, digits"):
        canonical_table(table.replace({"asset": {"BBB": "B,B"}}), ("AAA", "B,B"))


def test_optional_columns_are_stored_and_may_hold_missing_values(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    table["volume"] = [100.0, 200.0, np.nan, 150.0, 120.0, 90.0]
    table["dividend"] = [0.0, 0.0, 0.1, 0.0, 0.0, 0.0]
    manifest = write_snapshot(table, meta, tmp_path)
    assert manifest.columns == ("date", "asset", "open", "close", "adj_close", "volume", "dividend")
    load_snapshot(manifest.dataset_version, tmp_path)


# --- tampering -------------------------------------------------------------------


def _tampered_copy(directory: Path, fix_file_hash: bool, fix_content_hash: bool) -> None:
    """Change one price in a stored snapshot, optionally also "repairing" the manifest."""
    prices_path = directory / PRICES_FILE
    manifest_path = directory / MANIFEST_FILE
    frame = pd.read_parquet(prices_path)
    frame.loc[0, "close"] = 10.21  # was 10.2
    for path in (prices_path, manifest_path):
        path.chmod(0o644)  # make the read-only files writable again
    frame.to_parquet(prices_path, index=False)
    manifest = json.loads(manifest_path.read_text())
    if fix_file_hash:
        manifest["file_sha256"] = file_sha256(prices_path)
    if fix_content_hash:
        manifest["content_sha256"] = content_sha256(canonical_table(frame, ASSETS), ASSETS)
    manifest_path.write_text(json.dumps(manifest))


def test_a_changed_file_is_refused(tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta) -> None:
    manifest = write_snapshot(table, meta, tmp_path)
    directory = snapshot_dir(tmp_path, manifest.dataset_version)
    _tampered_copy(directory, fix_file_hash=False, fix_content_hash=False)
    with pytest.raises(SnapshotIntegrityError, match="file hash"):
        load_snapshot_dir(directory)


def test_a_changed_table_with_a_repaired_file_hash_is_refused(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    manifest = write_snapshot(table, meta, tmp_path)
    directory = snapshot_dir(tmp_path, manifest.dataset_version)
    _tampered_copy(directory, fix_file_hash=True, fix_content_hash=False)
    with pytest.raises(SnapshotIntegrityError, match="content hash"):
        load_snapshot_dir(directory)


def test_a_changed_table_with_both_hashes_repaired_no_longer_matches_its_name(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    # Whoever rewrites everything consistently has made a different dataset,
    # and the version name, which experiments record, gives it away.
    manifest = write_snapshot(table, meta, tmp_path)
    directory = snapshot_dir(tmp_path, manifest.dataset_version)
    _tampered_copy(directory, fix_file_hash=True, fix_content_hash=True)
    with pytest.raises(SnapshotIntegrityError, match="version"):
        load_snapshot_dir(directory)


def test_a_snapshot_under_the_wrong_directory_name_is_refused(
    tmp_path: Path, table: pd.DataFrame, meta: SnapshotMeta
) -> None:
    manifest = write_snapshot(table, meta, tmp_path)
    directory = snapshot_dir(tmp_path, manifest.dataset_version)
    directory.rename(directory.with_name("unit-t1-00000000"))
    with pytest.raises(SnapshotIntegrityError):
        load_snapshot("unit-t1-00000000", tmp_path)


def test_missing_snapshots_and_manifests_are_reported(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="no snapshot"):
        load_snapshot("unit-t1-12345678", tmp_path)
    with pytest.raises(SnapshotError, match="no manifest"):
        load_snapshot_dir(tmp_path)
    assert list_snapshots(tmp_path) == []
