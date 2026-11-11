"""Chronological splits: research, validation, holdout (PLAN.md section 5.3).

A split is a range of row indices into a PricePanel. The three ranges are
contiguous and in time order by construction: each one starts where the
previous one ends, so they cannot overlap and nothing can fall between them.

Time: this module only looks at the dates, never at prices.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class IndexRange:
    """Rows start, start + 1, ..., end - 1 (half-open, like Python's range)."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"empty or negative index range: [{self.start}, {self.end})")

    @property
    def n_days(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Splits:
    """The three scoring periods of a panel.

    warmup      rows [0, warmup) are feature warm-up and are never scored
    research    [warmup, end of research): the only rows research code may score on
    validation  the rows after research
    holdout     the rows after validation

    A panel truncated at `research.end` contains everything research code is
    allowed to see.
    """

    warmup: int
    research: IndexRange
    validation: IndexRange
    holdout: IndexRange

    def __post_init__(self) -> None:
        if self.research.start != self.warmup:
            raise ValueError("research must start where the warm-up ends")
        if self.validation.start != self.research.end:
            raise ValueError("validation must start where research ends")
        if self.holdout.start != self.validation.end:
            raise ValueError("holdout must start where validation ends")


@dataclass(frozen=True)
class SplitConfig:
    """Split boundaries as calendar dates. Each `*_end` is the last day of its split."""

    research_end: np.datetime64
    validation_end: np.datetime64
    holdout_end: np.datetime64
    warmup_days: int


@dataclass(frozen=True)
class SplitLengths:
    """Split boundaries as numbers of trading days, for synthetic panels.

    research_days counts every row before validation, warm-up included.
    """

    research_days: int
    validation_days: int
    holdout_days: int
    warmup_days: int

    @property
    def total_days(self) -> int:
        return self.research_days + self.validation_days + self.holdout_days


def make_splits_from_lengths(n_days: int, lengths: SplitLengths) -> Splits:
    """Splits for a panel of `n_days` rows, from day counts."""
    if lengths.total_days > n_days:
        raise ValueError(f"splits need {lengths.total_days} days, the panel has {n_days}")
    research_end = lengths.research_days
    validation_end = research_end + lengths.validation_days
    holdout_end = validation_end + lengths.holdout_days
    return Splits(
        warmup=lengths.warmup_days,
        research=IndexRange(lengths.warmup_days, research_end),
        validation=IndexRange(research_end, validation_end),
        holdout=IndexRange(validation_end, holdout_end),
    )


def make_splits(dates: NDArray[np.datetime64], cfg: SplitConfig) -> Splits:
    """Splits for a panel with these dates, from calendar boundaries.

    Research runs from the first row to the last row dated on or before
    `research_end`, and so on. Rows after `holdout_end` belong to no split.
    """
    days = np.asarray(dates, dtype="datetime64[D]")

    def rows_up_to(boundary: np.datetime64) -> int:
        # searchsorted on a sorted array is a binary search. side="right"
        # returns the number of dates <= boundary.
        return int(np.searchsorted(days, np.datetime64(boundary, "D"), side="right"))

    lengths = SplitLengths(
        research_days=rows_up_to(cfg.research_end),
        validation_days=rows_up_to(cfg.validation_end) - rows_up_to(cfg.research_end),
        holdout_days=rows_up_to(cfg.holdout_end) - rows_up_to(cfg.validation_end),
        warmup_days=cfg.warmup_days,
    )
    return make_splits_from_lengths(int(days.shape[0]), lengths)
