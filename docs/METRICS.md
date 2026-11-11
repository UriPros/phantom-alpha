# Metrics

Eight pure functions in `src/phantom_alpha/metrics/`. Each takes an array and
returns one number. The exact formulas and a worked example are in each
function's docstring; the rules they all follow are in `conventions.py`; the
tests in `tests/metrics/` derive every expected value by hand in a comment.

This file explains what each metric is for and why it is defined the way it is,
then lists the Python and numpy used in the code next to the C or Java
equivalent.

## 1. What each metric measures, and why it is computed that way

**CAGR (compound annual growth rate).** The constant yearly return that would
have turned the starting wealth into the final wealth. It multiplies the
returns instead of averaging them because returns compound: +100% followed by
−50% leaves you where you started, although the average of the two is +25%.

**Volatility.** How widely the daily returns scatter around their average,
scaled to a year. It uses the sample standard deviation (dividing by n − 1)
because the mean is itself estimated from the same data, and it scales by
√252, not 252, because the variances of independent days add up, so the
standard deviation grows with the square root of time.

**Sharpe ratio.** Average return above the risk-free rate, per unit of
volatility: how much reward was earned for each unit of risk taken. Dividing by
volatility makes strategies with different amounts of risk comparable, since
doubling every position doubles both the return and the volatility and leaves
the ratio unchanged. It is the benchmark's selection objective.

**Sortino ratio.** The same idea as Sharpe, but only returns below a target
(zero here) count as risk, so a strategy is not penalised for large gains. The
downside deviation divides by the number of all days, not only the losing ones;
otherwise a strategy with one bad day would look riskier than one with many
equally bad days.

**Maximum drawdown.** The largest fall from a previous high in wealth to a
later low, as a positive fraction: the worst loss an investor who bought at the
worst moment would have sat through. The starting wealth counts as the first
high, so a loss on day one is a drawdown; it is measured on compounded wealth,
because that is what an investor actually experiences.

**Calmar ratio.** CAGR divided by maximum drawdown: yearly growth earned per
unit of the worst loss suffered. It complements Sharpe, which treats all
volatility alike, by asking about the one episode that makes people abandon a
strategy.

**Turnover.** How much is traded per year, purchases plus sales, as a multiple
of the portfolio's value (the average daily traded fraction times 252);
replacing the whole portfolio once is 2. It matters because every trade pays costs, and
because a backtest that needs very high turnover is the most common way a
strategy looks good on paper and fails in practice; the benchmark caps it.

**Exposure.** The average fraction of the portfolio that is invested rather than
sitting in cash. It uses absolute weights ("gross") so that a short position
could not cancel a long one, and it lets the benchmark reject a strategy that
gets a good-looking ratio by being in the market only a few days.

## 2. The rules every metric follows

From `conventions.py`, checked for every function in
`tests/metrics/test_9_contract.py`, and applied in this order:

1. **Invalid arguments raise `ValueError`**: an array with the wrong number of
   dimensions, or `periods_per_year <= 0`. A caller's bug should be loud.
2. **A NaN in the input gives NaN.** Skipping it would hide a missing return.
3. **An undefined metric gives NaN**, never infinity and never an exception:
   Sharpe with zero variance, Sortino with no return below the target, Calmar
   with no drawdown, anything on an empty array. The benchmark treats a NaN
   metric as "this strategy is ineligible".

"Zero" means at or below `ZERO_TOLERANCE = 1e-12`. Three returns of exactly 0.1
have a computed standard deviation of about 1.7e-17, because their mean is not
exactly 0.1 in floating point; dividing by that would report a Sharpe ratio in
the quadrillions.

The functions never modify the array they are given, and they return a plain
Python `float`.

## 3. Reading the code: Python next to C and Java

| Python | C / Java | Note |
|---|---|---|
| indentation | `{ }` | The indentation *is* the block. Four spaces. No semicolons. |
| `def f(x: float) -> float:` | `double f(double x)` | Type hints are checked by `mypy`, not when the program runs. |
| `x = 3` | `int x = 3;` | No declaration; a name is created by assigning to it. |
| `if a and not b:` / `elif` / `else:` | `if (a && !b) {} else if {} else {}` | `and`, `or`, `not` are words. |
| `for r in returns:` | `for (double r : returns)` | Loops over the elements. |
| `x ** 0.5` | `Math.pow(x, 0.5)` | Power operator. |
| `a / b` | `(double) a / b` | Always floating-point division. `a // b` is integer division. |
| `raise ValueError("why")` | `throw new IllegalArgumentException("why")` | |
| `math.nan` | `Double.NaN` | Test with `math.isnan(x)`. `x == nan` is always false. |
| `None` | `null` | |
| `"""text"""` under `def` | Javadoc | The docstring. |
| `from a.b import f` | `import static a.b.f` | A `.py` file is a module; there is no header file. |
| a file or function named `_x` | `private` | A convention, not enforced by the language. |

## 4. The numpy used

`numpy` (imported as `np`) provides arrays of `double` with operations that
work on the whole array at once, so most loops disappear.

Given `a = np.array([1.0, 2.0, 4.0])`:

| Expression | Result | Meaning |
|---|---|---|
| `a.size` | `3` | number of elements |
| `a.ndim` | `1` | number of dimensions (2 for a table) |
| `a.shape` | `(3,)` | size along each dimension; a 4 × 2 table has `(4, 2)` |
| `a + 1` | `[2, 3, 5]` | arithmetic applies to every element; **creates a new array** |
| `a * a` | `[1, 4, 16]` | element by element, not a matrix product |
| `np.sum(a)` | `7.0` | |
| `np.mean(a)` | `2.333…` | |
| `np.prod(a)` | `8.0` | product of all elements |
| `np.cumprod(a)` | `[1, 2, 8]` | running product |
| `np.max(a)` | `4.0` | |
| `np.maximum.accumulate(a)` | `[1, 2, 4]` | running maximum |
| `np.minimum(a, 2)` | `[1, 2, 2]` | element-wise minimum against a number |
| `np.abs(a)` | `[1, 2, 4]` | element-wise absolute value |
| `np.std(a, ddof=1)` | `1.527…` | standard deviation dividing by n − 1; the default `ddof=0` divides by n |
| `np.isnan(a).any()` | `False` | is at least one element NaN? |
| `float(np.mean(a))` | `2.333…` | converts numpy's number type to a plain Python `float` |

For a 2-D array `w` of shape `(T, N)`, `axis` picks the direction:
`np.sum(w, axis=1)` adds along each row and gives `T` numbers;
`np.sum(w, axis=0)` adds down each column and gives `N` numbers.

## 5. Mistakes the tests are built to catch

Each of these was tried on purpose, and at least one test fails for each:

- averaging returns instead of compounding them (CAGR);
- dividing by n instead of n − 1, or annualising by 252 instead of √252 (volatility);
- treating the risk-free rate as yearly instead of per period, or testing the
  standard deviation with `== 0` (Sharpe);
- dividing the downside by the number of losing days or by n − 1, or measuring
  it from the mean instead of the target (Sortino);
- forgetting that the starting wealth is a peak, reporting the worst single day,
  or reporting a negative number (maximum drawdown);
- summing weights without absolute values, or averaging all cells of the table
  instead of summing across assets first (exposure);
- skipping NaN values, accepting a 2-D array where a 1-D one is required, or
  modifying the caller's array (all of them).
