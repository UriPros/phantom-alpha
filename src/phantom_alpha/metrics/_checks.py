"""Input checks shared by every metric (rules 1 and 2 of conventions.py).

The leading underscore in the file name is Python's convention for "private":
nothing outside the metrics package should import this module.
"""

import numpy as np
from numpy.typing import NDArray


def require_dimensions(values: NDArray[np.float64], ndim: int, name: str) -> None:
    """Rule 1: raise ValueError unless `values` has exactly `ndim` dimensions."""
    if values.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-D array, got shape {values.shape}")


def require_positive_periods(periods_per_year: int) -> None:
    """Rule 1: raise ValueError unless periods_per_year is positive."""
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}")


def contains_nan(values: NDArray[np.float64]) -> bool:
    """Rule 2: True if any element is NaN.

    np.isnan gives an array of booleans; .any() is True if at least one is.
    bool(...) converts numpy's own boolean type to a plain Python bool.
    """
    return bool(np.isnan(values).any())
