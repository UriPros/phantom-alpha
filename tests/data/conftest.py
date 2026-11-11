"""Fixtures for the data tests.

conftest.py is a file pytest loads automatically for every test in this
directory. A function marked @pytest.fixture is a "fixture": a test receives
its return value simply by naming it as a parameter.
"""

import pandas as pd
import pytest

from phantom_alpha.data.snapshot import SnapshotMeta
from tests.data.helpers import make_meta, make_table


@pytest.fixture
def table() -> pd.DataFrame:
    return make_table()


@pytest.fixture
def meta() -> SnapshotMeta:
    return make_meta()
