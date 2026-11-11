# Data

What the project's data is, where it comes from, how to get exactly the same
data again, and what is wrong with it.

## 1. The dataset in use

| | |
|---|---|
| Dataset version | `etf10-20261111-a0f9ff85` |
| Content SHA-256 | `a0f9ff85c754700c42c0450a82380a2bae67ffdbbbe70d8a34316224999c830d` |
| Assets | SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ (in this order) |
| Days | 5,283 trading days, 2005-01-03 to 2025-12-31 |
| Source | Yahoo Finance daily bars through `yfinance` 1.8.0, downloaded 2026-11-11 |

Its manifest and its quality report are in git, in
[`docs/datasets/etf10-20261111-a0f9ff85/`](datasets/etf10-20261111-a0f9ff85/).
The prices themselves are not: they are not ours to redistribute.

To get the data:

```bash
uv run phantom-alpha data fetch
```

This downloads the universe of `configs/universe.toml`, checks it, and stores
it under `data/snapshots/<dataset version>/`. **If the content SHA-256 it
prints equals the one above, you have exactly the data the project used**,
whatever download date appears in the version name. Section 4 explains why
that is possible and when it stops being true.

```bash
uv run phantom-alpha data verify etf10-20261111-a0f9ff85
```

re-reads a stored snapshot and re-checks both of its hashes.

## 2. Splits

Fixed in `configs/universe.toml` before any experiment (D-7).

| Split | Dates | Trading days |
|---|---|---|
| Warm-up (never scored) | 2005-01-03 to 2006-02-01 | 273 |
| Research | 2006-02-02 to 2016-12-30 | 2,748 |
| Validation | 2017-01-03 to 2020-12-31 | 1,007 |
| Holdout | 2021-01-04 to 2025-12-31 | 1,255 |

## 3. Fields

One row per (date, asset). The engine uses three columns; the others are kept
for the quality checks.

| Column | Meaning |
|---|---|
| `open`, `high`, `low`, `close` | Prices of the day as quoted, adjusted by the vendor for stock splits only. |
| `adj_close` | Close adjusted for dividends: a total-return price. **Derived by this project** from `close` and `dividend` (section 4), not taken from the vendor. |
| `volume` | Shares traded. Not used by the engine. |
| `dividend` | Cash paid per share with this ex-dividend date. |
| `split` | Split ratio on this date (none occurred in this universe and period). |

## 4. The adjusted close, and why it is derived here (D-30)

A dividend makes the raw price drop without the shareholder losing anything.
The adjusted close removes those drops, so that its day-to-day ratios are total
returns. The standard method scales every earlier price down by the fraction
that each later dividend paid out:

```
factor[last day] = 1
factor[t - 1]    = factor[t] * (1 - dividend[t] / close[t - 1])
adj_close[t]     = close[t] * factor[t]
```

The return of an ex-dividend day is then `close[t] / (close[t-1] - dividend[t]) - 1`:
the dividend is treated as reinvested, with no tax.

Yahoo publishes its own adjusted close, computed the same way. The project does
not use it, because it is not stable. **Measured on 2026-11-11:** three
downloads of the same 21 years within a quarter of an hour gave three different
adjusted-close columns. In one comparison 39,375 of 52,830 values differed, by
up to 1.9 parts in a million, while every raw price, volume and dividend was
identical. (Four later downloads agreed with each other; the noise comes and
goes.) Yahoo computes that column in single precision.

Deriving the column here, in double precision and in a fixed order, has two
effects:

- The dataset depends only on raw prices and dividends. Five downloads on
  2026-11-11 all produced the same content hash, so a second person can
  download the data and verify that it is identical to ours.
- Yahoo's column becomes a free cross-check instead of an input. Over all ten
  assets and 21 years, the largest difference between our daily return and
  Yahoo's is 2.1e-6 (0.02 basis points), and no day differs by more than one
  basis point.

**What "adjusted" does to time.** `factor[t]` depends on dividends paid after
day `t`. An adjusted price *level* is therefore something nobody could have
known on day `t`: it changes every time a dividend is paid later. *Ratios* of
adjusted prices inside a past window do not change, because the later dividends
cancel. This is why every feature in the engine is a ratio of prices, and why a
test multiplies all prices by a constant and requires identical features.

## 5. Quality checks on the dataset in use

Run automatically by `data fetch`; full output in the report file next to the
manifest. They test whether the table is consistent with itself. They cannot
prove the prices are right.

| Check | Result |
|---|---|
| Every asset has a row on every date; all prices positive | passed (otherwise no snapshot is written) |
| High and low enclose open and close | 0 violations |
| Adjustment factor never decreases | 0 violations |
| Our daily return against Yahoo's adjusted close | 0 days beyond 1 basis point; largest difference 2.1e-6 |
| Days with zero volume | 0 |
| Close equal to the previous day's close | 308 of 52,830 rows (prices are quoted in cents; bond funds move little) |
| Daily total returns beyond ±15% | 9, all in October 2008 to March 2009 and on 2020-03-16 (EEM, EFA, VNQ) |
| Gaps of more than four calendar days | 2: 2006-12-29 to 2007-01-03 and 2012-10-26 to 2012-10-31 |

The two gaps are real market closures (the day of mourning for President Ford
on 2007-01-02, and Hurricane Sandy on 2012-10-29 and 30). The nine large moves
are in the two best-known crises of the period and were left as they are.

## 6. Independent cross-check: not done, and not planned for the MVP

The plan called for a second source, Stooq, to compare returns against. **This
has not been done, and the reason is not technical.** On 2026-11-11 Stooq
answers scripted downloads with a browser-verification page, and Nasdaq's
historical-quote endpoint refuses them (HTTP 403). The project does not work
around bot checks, and every other source found needs an account or a key,
which the zero-cost rule excludes (D-29).

What exists instead:

- the internal checks of section 5, including the comparison with Yahoo's own
  adjusted close, which is a second computation but not a second source;
- a command that does the comparison from files a person downloads in a
  browser:

  ```bash
  uv run phantom-alpha data crosscheck etf10-20261111-a0f9ff85 --csv-dir <folder>
  ```

  It expects one CSV per ticker (`SPY.csv`, or Stooq's own name `spy_us_d.csv`)
  with `Date` and `Close` columns, compares daily returns on the common dates
  and lists every day that differs by more than the tolerance. It is tested on
  hand-made files; it has not been run on real vendor files.

**Decision (Oriol, 2026-11-11): the MVP goes ahead without it**, and this
section stays as a stated limitation. The reason it is acceptable: the
benchmark compares systems with each other on identical data. A wrong price
would move every system's numbers, the baselines' included, and would distort
a difference between systems only if it happened to favour one kind of
strategy. It does limit what can be claimed about absolute performance:
"the prices are correct" rests on Yahoo alone.

## 7. Known limitations

- **Selection of the universe.** The ten funds were chosen in 2026 from funds
  that survived and became large. Choosing one per asset class, instead of by
  performance, reduces this bias but does not remove it. No fund in the
  universe was closed, so there is no delisting to handle; a universe of single
  stocks would not have that luxury.
- **One source, not verified independently** (section 6).
- **Revisions.** Yahoo can correct history. A download is the history as known
  on that day; the hash in section 1 identifies ours. If a later download gives
  a different content hash, Yahoo changed a raw price or a dividend, and
  `phantom-alpha data diff <old> <new>` shows which returns moved. Experiments
  record the dataset version they ran on and keep running on that snapshot.
- **Dividends** are reinvested at the adjustment formula's implied price, with
  no tax and no delay between the ex-dividend date and the payment date. Real
  investors receive the cash days or weeks later.
- **Splits.** Raw prices arrive already adjusted for splits by the vendor. None
  of these funds split in the period, so this path is not exercised by the data.
- **The opening price** is the vendor's daily open. The engine trades at it
  (plus costs). In reality an order at the open gets the opening-auction price
  only for sizes the auction can absorb, which is not modelled.
- **No bid-ask spreads, no intraday data.** Trading costs are a flat number of
  basis points (D-9).
- **Missing data** is never filled in. An asset without a price on a trading
  day stops the snapshot from being written.
- **Risk-free rate** is zero (D-8), so Sharpe ratios are overstated in
  high-rate years, by the same amount for every system and baseline.
- **Calendar.** Dates are New York trading days. All ten funds trade on US
  exchanges, so they share one calendar.

## 8. Synthetic datasets

Both come from one generator, `phantom_alpha.data.synthetic.generate_panel`.
It uses only uniform random numbers and the four arithmetic operations plus
square root, so the same seed gives the same bits on any machine (D-31).

**Demo** (`demo-g1s20261111-8d3a40ef`): 8 assets, 1,500 days, committed inside
the package (`src/phantom_alpha/demo_data/`) and used by the offline demo and
by CI. It has unequal assets, volatility regimes and one weak planted momentum
effect: an asset whose return over the last 126 days is above the average of
the others gets a slightly higher expected return. It exists so that the demo
has something to find. `uv run phantom-alpha data verify demo` checks it.

**No-alpha control** (eight datasets, `control-g1s9101-…` to `control-g1s9108-…`):
10 assets and 5,283 days, with the same split lengths as the real dataset. All
assets have the same expected return (6% a year), volatility (16%) and pairwise
correlation (0.3), and every day is drawn independently of the past. Nothing
based on past prices can beat holding all ten in equal weights, so whatever a
search "finds" there is selection luck by construction (D-18).

```bash
uv run phantom-alpha data make-control
```

regenerates them into `data/snapshots/` and refuses if a generated table does
not have the hash recorded in `configs/control.toml`. Tests check, on long
paths from other seeds, that the control has equal means, volatilities and
correlations, no autocorrelation in returns or in squared returns and no
momentum, and that the demo parameters do have the planted effect.

The eight control datasets are reserved for the final control run and are
protected like real data: nothing may be tuned on them.
