# Metrics guide

For Oriol. You are implementing eight small functions. This guide covers how to
work, the Python you need (next to its C or Java equivalent), and the traps the
tests are designed to catch. It does not contain the solutions.

## 1. The job

| | |
|---|---|
| Where the code goes | `src/phantom_alpha/metrics/performance.py` and `activity.py` |
| What to replace | each `raise NotImplementedError(...)` line, with the function body |
| What defines "correct" | the docstring of each function, plus `conventions.py` (read that one first) |
| What checks it | `tests/metrics/`, one file per function, numbered in the suggested order |

Rules of the game:

- Change the bodies only. Signatures and docstrings are the contract the rest of
  the project is built against.
- Do not edit a test to make it pass. If you think a test is wrong, say so: it
  may well be, and then the test gets fixed in its own commit with the reason.
- You may add private helper functions (by convention their names start with an
  underscore, such as `_check_inputs`). Several functions need the same checks.

## 2. The working loop

Suggested order, easiest first:

| # | Function | Test file | New idea it introduces |
|---|---|---|---|
| 1 | `exposure` | `test_1_exposure.py` | 2-D arrays, summing along one axis |
| 2 | `turnover` | `test_2_turnover.py` | annualising |
| 3 | `cagr` | `test_3_cagr.py` | compounding, powers |
| 4 | `volatility` | `test_4_volatility.py` | sample standard deviation |
| 5 | `sharpe` | `test_5_sharpe.py` | dividing safely by something that may be zero |
| 6 | `max_drawdown` | `test_6_max_drawdown.py` | a running maximum |
| 7 | `sortino` | `test_7_sortino.py` | a definition with details that matter |
| 8 | `calmar` | `test_8_calmar.py` | reusing your own functions |
| 9 | all of them | `test_9_contract.py` | invalid input, NaN, not modifying the input |

For each function:

```bash
uv run pytest tests/metrics/test_1_exposure.py -q
```

Read the first failure, write or fix the body, run again. Useful variations:

```bash
uv run pytest tests/metrics/test_1_exposure.py -q -x
```

`-x` stops at the first failure, so you see one problem at a time.

```bash
uv run pytest tests/metrics -q -k exposure
```

`-k exposure` runs every test with "exposure" in its name, including the
shared rules in `test_9_contract.py`. Do this before moving to the next function.

### Reading a failure

Before you write anything, every test fails like this:

```
    def exposure(held_weights: NDArray[np.float64]) -> float:
        ...
>       raise NotImplementedError("exposure: to be implemented by Oriol")
E       NotImplementedError: exposure: to be implemented by Oriol
```

Once there is a body, a wrong result looks like this:

```
>       assert exposure(held_weights) == pytest.approx(0.625)
E       assert 0.3125 == 0.625 ± 6.2e-07
```

Left of `==` is what your function returned, right is what was expected. The
comment above the `assert` in the test file shows how the expected number was
worked out by hand, so you can find the step where yours differs.

Lines starting with `E` are the error; `>` marks the line that failed.

## 3. Python for someone who knows C and Java

| Python | C / Java | Note |
|---|---|---|
| indentation | `{ }` | The indentation *is* the block. Four spaces. No semicolons. |
| `def f(x: float) -> float:` | `double f(double x)` | Type hints are checked by `mypy`, not when the program runs. |
| `x = 3` | `int x = 3;` | No declaration; a name is created by assigning to it. |
| `if a and not b:` / `elif` / `else:` | `if (a && !b) {} else if {} else {}` | `and`, `or`, `not` are words. |
| `for r in returns:` | `for (double r : returns)` | Loops over the elements. |
| `for i in range(n):` | `for (int i = 0; i < n; i++)` | `range(n)` is 0 .. n-1. |
| `x ** 0.5` | `Math.pow(x, 0.5)` | Power operator. |
| `a / b` | `(double) a / b` | Always floating-point division. `a // b` is integer division. |
| `raise ValueError("why")` | `throw new IllegalArgumentException("why")` | |
| `float("nan")` or `math.nan` | `Double.NaN` | Test with `math.isnan(x)`. `x == nan` is always false. |
| `None` | `null` | |
| `True`, `False` | `true`, `false` | Capitalised. |
| `"""text"""` under `def` | Javadoc | The docstring. Leave the existing ones in place. |
| `import math` | `import java.lang.Math` | Then `math.sqrt(x)`. |

There is no `main`, no class and no header file here. A `.py` file is a module;
its functions are used by importing them, as the tests do.

## 4. The numpy you need

`numpy` (imported as `np`) provides arrays of `double` with operations that
work on the whole array at once. That is the main difference from C: you
usually do not write the loop.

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
| `np.isnan(a)` | `[False, False, False]` | element-wise test |
| `np.isnan(a).any()` | `False` | is at least one element NaN? |
| `float(np.mean(a))` | `2.333…` | converts numpy's number type to a plain Python `float` |

For a 2-D array `w` of shape `(T, N)`, `axis` picks the direction:
`np.sum(w, axis=1)` adds along each row and gives `T` numbers;
`np.sum(w, axis=0)` adds down each column and gives `N` numbers.

**A plain `for` loop is a perfectly good first version.** Get the tests green
in the style you know, then replace loops with array operations where it reads
better. Both styles are discussed in the review.

## 5. Traps the tests are waiting for

1. **Changing the caller's array.** Arrays are passed by reference. `a += 1`
   modifies the array in place, so the caller's data changes; `b = a + 1`
   creates a new array and leaves `a` alone. A metric must never modify its
   input.
2. **Floating point is not exact.** The standard deviation of `[0.1, 0.1, 0.1]`
   comes out as about `1.7e-17`, not `0`. Never test a computed float with
   `== 0`; compare against `ZERO_TOLERANCE` from `conventions.py`, as each
   docstring says.
3. **numpy warns where C would crash or return garbage.** `np.std` of a single
   number, or a division by zero inside an array operation, prints a warning
   and returns `nan` or `inf`. In this project a warning during a test is a
   failure (configured in `pyproject.toml`). Check the sizes yourself and
   return NaN explicitly before calling a function that would warn.
4. **NaN hides in comparisons.** `x > peak` is false whenever `x` is NaN, so a
   loop that tracks a maximum silently skips NaN values. The contract says a
   NaN in the input gives NaN out; the simplest way is to check for it first.
5. **The order of the checks** is fixed in `conventions.py`: invalid arguments
   (raise `ValueError`), then NaN in the input, then "undefined for this input".
6. **Returning numpy's number type.** `np.mean(a)` returns a numpy scalar. The
   tests accept it, but `mypy` does not when the function promises `float`.
   Wrap the final result in `float(...)`.

## 6. Done means

All four of these succeed:

```bash
uv run pytest tests/metrics -q
```

```bash
uv run mypy
```

```bash
uv run ruff check .
```

```bash
uv run ruff format .
```

The last one reformats your code in the project's style; it changes layout
only. Then commit, push, and ask for the review. The review looks at
correctness against the contract, numerical behaviour, readability, and where
a loop or an array operation is the better choice. Until then, the "metrics"
job in GitHub Actions is red on purpose: it turns green when your functions
pass.
