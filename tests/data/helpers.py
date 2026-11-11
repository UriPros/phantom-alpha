"""Small hand-written tables shared by the data tests."""

import pandas as pd

from phantom_alpha.data.snapshot import SnapshotMeta

ASSETS = ("AAA", "BBB")
DATES = ["2020-01-02", "2020-01-03", "2020-01-06"]


def make_table() -> pd.DataFrame:
    """A complete 3-day, 2-asset price table with easy numbers.

    Rows: (day 1, AAA), (day 1, BBB), (day 2, AAA), (day 2, BBB), ...
    """
    return pd.DataFrame(
        {
            "date": [DATES[0], DATES[0], DATES[1], DATES[1], DATES[2], DATES[2]],
            "asset": ["AAA", "BBB", "AAA", "BBB", "AAA", "BBB"],
            "open": [10.0, 20.0, 10.5, 19.0, 11.0, 19.5],
            "close": [10.2, 19.5, 10.8, 19.2, 11.5, 20.0],
            "adj_close": [9.9, 19.0, 10.5, 18.9, 11.5, 20.0],
        }
    )


def make_meta(label: str = "t1", created_utc: str = "2026-01-01T00:00:00+00:00") -> SnapshotMeta:
    return SnapshotMeta(
        dataset_id="unit",
        label=label,
        kind="synthetic",
        source="test",
        assets=ASSETS,
        parameters={"note": "hand-written table"},
        created_utc=created_utc,
        library_versions={"pandas": "x"},
    )
