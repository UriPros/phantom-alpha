"""Conventions shared by every metric. Read this file first.

INPUTS
    `returns` is a 1-D numpy array of *simple* returns, one per period, oldest
    first. 0.01 means the portfolio gained 1% in that period; -0.02 means it
    lost 2%. The array has n elements. In this project a period is one trading
    day.

    Assumption: every return is >= -1 (a long-only portfolio without leverage
    cannot lose more than everything). The functions do not have to check this.

TIME
    A metric summarises a period that is already over. It may use every element
    of the array it is given, in any order. Which days go into the array is the
    caller's decision; a metric never fetches data by itself.

ANNUALISATION
    `periods_per_year` says how many periods make one year. The default, 252,
    is the usual number of trading days in a year.

THREE RULES EVERY FUNCTION FOLLOWS (tested in tests/metrics/test_9_contract.py)
    1. Invalid arguments raise ValueError:
         - an array with the wrong number of dimensions;
         - periods_per_year <= 0.
       "Invalid" means the caller made a programming mistake.
    2. If the input array contains a NaN anywhere, the result is NaN. A NaN is
       never skipped or treated as zero: a missing return must not be hidden.
    3. If the metric is mathematically undefined for this input (each function
       lists its cases), the result is NaN, never an exception and never
       infinity. The benchmark treats a strategy with a NaN metric as
       ineligible.
    The checks apply in that order: rule 1, then rule 2, then rule 3.

OTHER CONVENTIONS
    - The result is a plain Python `float`. numpy functions return numpy's own
      number types, so convert at the end with `float(...)`.
    - The input array is never modified.
    - "Standard deviation" always means the *sample* standard deviation, which
      divides by n - 1 (numpy calls this `ddof=1`).
"""

# A standard deviation, downside deviation or drawdown at or below this value
# counts as zero, which makes the ratio that divides by it undefined (NaN).
#
# Why not test `== 0.0`? Floating-point arithmetic: three returns of exactly 0.1
# have a computed standard deviation of about 1.7e-17, not 0, because their
# mean is not exactly 0.1. Dividing by 1.7e-17 would report a Sharpe ratio in
# the quadrillions. Real daily volatilities are around 1e-3 to 1e-2, so 1e-12
# cannot be mistaken for a real one.
ZERO_TOLERANCE = 1e-12
