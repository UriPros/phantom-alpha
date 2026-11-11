"""Tests for the chronological splits."""

import numpy as np
import pytest

from phantom_alpha.data.splits import (
    IndexRange,
    SplitConfig,
    SplitLengths,
    Splits,
    make_splits,
    make_splits_from_lengths,
)


def weekdays(first: str, last: str) -> np.ndarray:
    """Every weekday from first to last inclusive (a stand-in for a trading calendar)."""
    one_day = np.timedelta64(1, "D")
    days = np.arange(np.datetime64(first, "D"), np.datetime64(last, "D") + one_day, one_day)
    return days[np.is_busday(days)]


def test_splits_from_lengths() -> None:
    splits = make_splits_from_lengths(100, SplitLengths(60, 25, 15, 10))
    assert splits.warmup == 10
    assert (splits.research.start, splits.research.end) == (10, 60)
    assert (splits.validation.start, splits.validation.end) == (60, 85)
    assert (splits.holdout.start, splits.holdout.end) == (85, 100)
    assert splits.research.n_days == 50  # 60 research rows minus 10 warm-up rows


def test_splits_longer_than_the_panel_are_rejected() -> None:
    with pytest.raises(ValueError):
        make_splits_from_lengths(99, SplitLengths(60, 25, 15, 10))


def test_splits_are_contiguous_and_disjoint() -> None:
    splits = make_splits_from_lengths(100, SplitLengths(60, 25, 15, 10))
    research = set(range(splits.research.start, splits.research.end))
    validation = set(range(splits.validation.start, splits.validation.end))
    holdout = set(range(splits.holdout.start, splits.holdout.end))
    # `&` on sets is the intersection; an empty set is "falsy".
    assert not (research & validation) and not (validation & holdout) and not (research & holdout)
    assert max(research) < min(validation) and max(validation) < min(holdout)
    assert research | validation | holdout == set(range(10, 100))


def test_splits_from_dates_use_inclusive_end_dates() -> None:
    dates = weekdays("2020-01-01", "2020-03-31")
    cfg = SplitConfig(
        research_end=np.datetime64("2020-01-31"),
        validation_end=np.datetime64("2020-02-28"),
        holdout_end=np.datetime64("2020-03-31"),
        warmup_days=5,
    )
    splits = make_splits(dates, cfg)
    assert dates[splits.research.end - 1] == np.datetime64("2020-01-31")  # last research day
    assert dates[splits.validation.start] == np.datetime64("2020-02-03")  # the next weekday
    assert dates[splits.validation.end - 1] == np.datetime64("2020-02-28")
    assert dates[splits.holdout.start] == np.datetime64("2020-03-02")
    assert dates[splits.holdout.end - 1] == np.datetime64("2020-03-31")
    assert splits.research.start == 5


def test_a_boundary_on_a_weekend_ends_the_split_on_the_friday_before() -> None:
    dates = weekdays("2020-01-01", "2020-03-31")
    cfg = SplitConfig(
        research_end=np.datetime64("2020-02-01"),  # a Saturday
        validation_end=np.datetime64("2020-03-01"),  # a Sunday
        holdout_end=np.datetime64("2020-03-31"),
        warmup_days=0,
    )
    splits = make_splits(dates, cfg)
    assert dates[splits.research.end - 1] == np.datetime64("2020-01-31")
    assert dates[splits.validation.end - 1] == np.datetime64("2020-02-28")


def test_rows_after_the_holdout_end_belong_to_no_split() -> None:
    dates = weekdays("2020-01-01", "2020-04-30")
    cfg = SplitConfig(
        research_end=np.datetime64("2020-01-31"),
        validation_end=np.datetime64("2020-02-28"),
        holdout_end=np.datetime64("2020-03-31"),
        warmup_days=0,
    )
    splits = make_splits(dates, cfg)
    assert splits.holdout.end < dates.shape[0]
    assert dates[splits.holdout.end] == np.datetime64("2020-04-01")


def test_project_split_dates_on_a_weekday_calendar() -> None:
    # The project's boundaries (configs/universe.toml) on a plain weekday
    # calendar: the three periods are in order and the first validation and
    # holdout days are the first weekdays of 2017 and 2021.
    dates = weekdays("2005-01-03", "2025-12-31")
    cfg = SplitConfig(
        research_end=np.datetime64("2016-12-30"),
        validation_end=np.datetime64("2020-12-31"),
        holdout_end=np.datetime64("2025-12-31"),
        warmup_days=273,
    )
    splits = make_splits(dates, cfg)
    assert dates[splits.validation.start] == np.datetime64("2017-01-02")
    assert dates[splits.holdout.start] == np.datetime64("2021-01-01")
    assert splits.holdout.end == dates.shape[0]


def test_an_empty_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        IndexRange(5, 5)
    with pytest.raises(ValueError):
        IndexRange(6, 5)


def test_splits_must_be_contiguous() -> None:
    with pytest.raises(ValueError):
        Splits(
            warmup=0,
            research=IndexRange(0, 10),
            validation=IndexRange(11, 20),  # skips row 10
            holdout=IndexRange(20, 30),
        )
    with pytest.raises(ValueError):
        Splits(
            warmup=0,
            research=IndexRange(0, 10),
            validation=IndexRange(8, 20),  # overlaps research
            holdout=IndexRange(20, 30),
        )


def test_a_split_emptied_by_the_warm_up_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_splits_from_lengths(100, SplitLengths(10, 50, 40, 10))  # research is all warm-up
