# Phantom Alpha — Plan

Status: **approved by Oriol on 2026-11-11**, with the section 13 defaults
accepted as written and four additions: a session priority and stop points
(section 10), the no-alpha control moved into the MVP (sections 5.7 and 8.6),
and beginner-friendly metrics material (M1). Later the same day Oriol lifted
the rule that reserved the metric bodies for him (D-28); section 6.4 and M1
below are updated to match. What is implemented so far is tracked in
[PROGRESS.md](PROGRESS.md), not here.
Written 2026-11-11. Design decisions referenced as (D-n) are recorded in
[docs/DECISIONS.md](docs/DECISIONS.md).

## 1. Research question

> Given the same search space, the same data, the same costs and the same number
> of attempts, does a local LLM agent find trading strategies that hold up out of
> sample better than random search does? Or does it find phantom alpha: strategies
> that look good on the data it was tuned on and decay afterwards?

The project is the measuring instrument for that question. It is built so that
the answer can be "no". Three properties make the answer credible:

1. **A leakage-free engine.** No feature, signal or decision can depend on the
   future, and tests prove it.
2. **A shared, bounded search space.** Every system (random search, LLM agent)
   proposes strategies in the same JSON language, so no system can win by having
   access to moves the others lack.
3. **A frozen protocol.** Research, freeze, validation, holdout, in that order,
   with the holdout touched once and every touch recorded.

What to expect, stated before any result exists: a 5-year holdout estimates an
annual Sharpe ratio with a standard error of roughly 0.45 to 0.55 (the textbook
approximation √((1 + SR²/2) / years)). Only large differences
between systems will be distinguishable from noise. "No detectable difference"
is the most likely honest outcome, and the report will say so if that is what
the data shows.

## 2. Scope

**MVP (this plan):** data with snapshots and splits; engine with look-ahead
tests; baselines; metrics; DSL with hashing; random search; one local LLM agent
with and without reflection; anonymization; multi-seed runs; frozen protocol;
logging; a synthetic "no alpha exists" control dataset and a control run on it
(D-18); `demo` and `benchmark` commands; HTML report.

**If time runs short:** cut from the end of that list. Layer 1 rigor and the
protocol are never cut. The control has its own cut order, stated in section 8.6.

**Second iteration (not planned in detail here):** agents writing free Python
executed in Docker (no network, unprivileged user, no secrets, restricted
filesystem, CPU/memory/time limits; AST validation only as a quality filter,
never as the security boundary), compared against the DSL track; several models;
Deflated Sharpe Ratio with documented assumptions; Streamlit dashboard; a
risk-free rate series.

**Non-goals:** live trading, intraday data, short selling, leverage, portfolio
optimization, any paid service.

## 3. Architecture

```mermaid
flowchart TB
    subgraph L3["Layer 3: benchmark"]
        PROTO["protocol<br/>research → freeze → validation → holdout"]
        STATS["stats<br/>block bootstrap, seed variability"]
        REPORT["HTML report"]
        LOG[("attempt log<br/>JSONL")]
    end
    subgraph L2["Layer 2: strategy space and agents"]
        LOOP["research loop<br/>(one loop for every system)"]
        RAND["random search proposer"]
        AGENT["LLM proposer<br/>with / without reflection"]
        OLLAMA["Ollama client / mock LLM"]
        DSL["strategy DSL<br/>validate → canonicalize → hash → interpret"]
    end
    subgraph L1["Layer 1: engine (trusted core)"]
        FEAT["point-in-time features"]
        BT["backtester<br/>decide after close t, trade at open t+1"]
        BASE["baselines"]
        MET["metrics"]
    end
    subgraph L0["Data"]
        SNAP[("snapshots<br/>parquet + SHA-256 manifest")]
        SPLIT["splits + truncation"]
        ANON["anonymizer"]
    end

    PROTO --> LOOP
    LOOP --> RAND
    LOOP --> AGENT
    AGENT --> OLLAMA
    RAND --> DSL
    AGENT --> DSL
    DSL --> FEAT
    FEAT --> BT
    BASE --> BT
    BT --> MET
    SNAP --> SPLIT --> FEAT
    ANON --> AGENT
    LOOP --> LOG
    LOG --> STATS --> REPORT
    PROTO --> STATS
```

**Dependency rule.** Imports only point downward: `bench → agents → dsl → engine
→ data`, and `metrics` imports nothing from the project. A test parses the import
statements and fails if a lower layer imports a higher one. The reason: the
engine must be auditable without reading a single line of agent code.

**Three structural guarantees** (each is a design choice, not a convention):

- *The time shift lives in one function.* Strategies and baselines only produce
  a matrix of target weights where row `t` is the decision made after the close
  of day `t`. The backtester alone turns that into trades at the open of `t+1`.
  One place to get it right, one place to test.
- *Research code cannot read later data, because it is never handed it.* The
  research loop receives an evaluator built on a panel truncated at the end of
  the research split. Validation and holdout rows are not in the process.
- *Every system runs through the same loop.* Random search and the LLM agent
  both implement one small interface (`Proposer`). Evaluation, logging,
  duplicate detection and budget accounting are shared code, so they are
  identical by construction.

## 4. Repository layout

```
phantom-alpha/
├── pyproject.toml            # dependencies, tool config, CLI entry point
├── uv.lock                   # exact dependency versions (committed)
├── README.md  PLAN.md  PROGRESS.md  CLAUDE.md
├── configs/
│   ├── universe.toml         # tickers, date range, split boundaries
│   ├── demo.toml             # synthetic data + mock LLM (two parts: market, control)
│   ├── control_demo.toml     # the demo's development control markets
│   ├── benchmark.toml        # model, seeds, trials, costs, selection version; the real
│   │                         #   data and the control data as two parts (D-60). M9.
│   └── control.toml          # the final no-alpha control realisations (seeds, hashes)
├── docs/
│   ├── DECISIONS.md          # why X and not Y
│   ├── DATA.md               # source, fields, known limitations
│   ├── PROTOCOL.md           # the protocol and selection rule as implemented
│   ├── FINDINGS.md           # observations made on the way, kept for the README
│   ├── DSL.md                # grammar reference (generated from code)
│   └── measurements/         # raw latency measurements
├── scripts/measure_llm_latency.py
├── src/phantom_alpha/
│   ├── data/                 # sources, snapshot, splits, synthetic, anonymize
│   ├── engine/               # features, backtest, costs, baselines
│   ├── metrics/              # eight pure functions; contract in conventions.py
│   ├── dsl/                  # spec, validate, canonical, interpret, sample
│   ├── agents/               # llm client, mock, prompts, proposers, loop
│   ├── bench/                # protocol, freeze, selection, ledger, timematch, stats,
│   │                         #   summary, control, analysis, report, archive
│   ├── demo_data/            # small bundled synthetic dataset
│   └── cli.py
├── tests/                    # mirrors src/ one to one
├── data/                     # git-ignored: raw downloads and snapshots
├── runs/                     # git-ignored: every run, exploratory and final
├── results/                  # committed by hand: the ledger, and the archive of the
│                             #   final run (`phantom-alpha archive`, D-83)
└── .github/workflows/ci.yml
```

## 5. Data

### 5.1 Universe (D-6)

Ten liquid US-listed ETFs, one per broad asset class, each the oldest large fund
of its class. Fixed for the whole project.

| Ticker | Asset class | Inception |
|---|---|---|
| SPY | US large-cap equity | 1993 |
| QQQ | US growth / technology equity | 1999 |
| IWM | US small-cap equity | 2000 |
| EFA | Developed markets ex-US equity | 2001 |
| EEM | Emerging markets equity | 2003 |
| TLT | Long-term US Treasuries | 2002 |
| IEF | Intermediate US Treasuries | 2002 |
| LQD | Investment-grade corporate bonds | 2002 |
| GLD | Gold | Nov 2004 |
| VNQ | US real estate (REITs) | Sep 2004 |

All ten exist from 2005-01-03, so the panel is balanced: every asset has a price
on every trading day and no late-inception handling is needed.

### 5.2 Source

- **Primary:** Yahoo Finance daily bars through the free `yfinance` library:
  open, high, low, close (raw), volume, dividends, splits. The adjusted close
  is derived by the project from close and dividends; Yahoo's own is used only
  as a check (D-30, added in M2).
- **Secondary, cross-check only:** Stooq daily CSV. Used to compare daily
  close-to-close returns; mismatches are reported, never auto-corrected.
  *M2 finding:* Stooq and the alternatives tried cannot be downloaded by a
  script any more, so this cross-check works from files downloaded by hand and
  is still to be done (D-29, docs/DATA.md section 6).
- Both are free and need no key. Both are unofficial as an API and can break.
  The first acceptance criterion of milestone M2 is that the download works
  today; if the primary is unusable the roles swap and the swap is recorded in
  DECISIONS.md.
- Market data is not committed to git (it is not ours to redistribute).

### 5.3 Splits (D-7)

Chronological, fixed in `configs/universe.toml` before any experiment:

| Split | Dates | Length | Contains |
|---|---|---|---|
| Research | 2005-01-03 → 2016-12-30 | 12 years | 2008 crisis, 2011, 2015 |
| Validation | 2017-01-03 → 2020-12-31 | 4 years | 2018 Q4, COVID crash |
| Holdout | 2021-01-04 → 2025-12-31 | 5 years | 2022 bond and equity bear market |

The first 273 trading days (252-day longest window + 21-day longest skip) are
feature warm-up and are excluded from scoring for every strategy, so all
strategies are scored on the same days whatever their lookback.

A backtest for a later split runs from the start of the panel and only the
returns inside the split are scored. The strategy therefore enters the split
holding whatever it would really be holding, and its features have real history
behind them.

### 5.4 Snapshots and reproducibility

- A download becomes an immutable **snapshot**:
  `data/snapshots/<dataset_version>/prices.parquet` plus `manifest.json`.
- `dataset_version = <universe id>-<download date>-<first 8 hex of content hash>`,
  for example `etf10-20261115-3fa9c1d2`.
- The manifest stores: source, download parameters, UTC timestamp, library
  versions, tickers, date range, row count, **SHA-256 of the parquet file** and a
  **SHA-256 of the content** (a canonical text rendering of the table, so the
  hash does not depend on the parquet writer's version).
- `write_snapshot` refuses to write into an existing version directory and marks
  the files read-only. New data always means a new version.
- `load_snapshot` recomputes both hashes and refuses to load on mismatch.
- Every experiment records `dataset_version` and both hashes in its metadata, so
  it can be re-run on exactly its data as long as the snapshot file exists
  locally. *M2 finding:* because the adjusted close is derived here (D-30),
  the content hash depends only on raw prices and dividends, and repeated
  downloads give the same hash. Someone cloning the repo can therefore
  download the data and check it against the committed hash
  (`docs/datasets/`), for as long as the vendor does not revise history.

### 5.5 Known limitations (written up in docs/DATA.md in M2)

- **Survivorship / selection.** The universe was chosen in 2026 from funds that
  survived and became large. Choosing by asset class rather than by performance
  reduces this but does not remove it.
- **Adjusted prices.** Back-adjusted price *levels* change every time a dividend
  is paid, so a level observed today was not observable in the past. Price
  *ratios* inside a past window are unaffected. Rule: every feature is a ratio
  (homogeneous of degree zero in price). A test multiplies all prices by a
  constant and requires identical features.
- **Dividends** enter through the adjusted close; total return is assumed
  reinvested at the close of the ex-dividend day with no tax.
- **Splits** are rare for these ETFs; they are handled by the same adjustment
  factor. Raw open is converted with the same day's factor (adjusted close ÷ close).
- **Missing data.** All ten trade on the same exchange calendar, so a missing
  value is a data error. The snapshot builder reports it and stops; nothing is
  forward-filled silently.
- **Revisions.** Yahoo revises history. Each download is a new version; a
  `data diff` command reports how returns changed between two versions.
- **Risk-free rate** is taken as zero in the MVP (D-8). Sharpe ratios are
  therefore overstated in high-rate years, equally for every system and baseline.

### 5.6 Synthetic demo data

A small dataset (8 assets, 1,500 days) generated once by a seeded script
and **committed as a file**, with its hash checked by a test. The file, not the
generator, is the source of truth, because random-number streams can change
between library versions. It contains correlated random-walk returns with
volatility regimes and one weak planted momentum effect, documented in the
generator, so the demo has something to find. The generator uses only
operations that give the same bits on every machine (D-31).

### 5.7 Synthetic no-alpha control (D-18)

A market in which we know there is nothing to find. It answers a question real
data cannot: when a system reports a good strategy, how often is that pure
selection luck?

- **Same generator as the demo data**, called with different parameters. One
  code path, so the control cannot differ from the demo by accident.
- **What "no alpha" has to mean.** Switching off the planted momentum effect is
  not enough. If assets keep different average returns or volatilities, a
  momentum or inverse-volatility rule picks up those persistent differences, and
  that is a real edge. If volatility comes in regimes, stepping out of the
  market in turbulent periods is a real edge too. So in the control:
  1. every asset has the same expected return, the same volatility and the same
     correlation with every other asset (the assets are interchangeable);
  2. each day's returns are drawn independently of all earlier days (no
     momentum, no reversal, no volatility regimes), and the overnight/intraday
     split of each day is drawn the same way.
- **Consequence, which is the point of the design:** no rule based on the past
  can have a higher expected Sharpe ratio than simply holding all assets in
  equal weights. Whatever a system "discovers" beyond that is phantom alpha by
  construction. And because we own the generator, the *true* Sharpe of any
  strategy can be measured to any precision by running it on fresh independent
  paths.
- **Same shape as the real dataset:** 10 assets and the same number of trading
  days in the research, validation and holdout splits, so the protocol runs on
  it unchanged. The day counts are read off the real calendar once in M2 and
  then fixed in `configs/control.toml`.
- **One independent market per seed.** Seed `i` of every system runs on control
  realisation `i`. On real data ten seeds are one market observation; here each
  seed can be given its own market, so the rate is estimated over independent
  worlds, and the systems are still compared on identical data seed by seed.
- **Storage.** Each realisation is written through the normal snapshot store
  (immutable, hashed, git-ignored). The expected content hash of each one is
  committed in `configs/control.toml`; regenerating on another machine must
  reproduce it or the loader refuses. The lockfile pins the numpy version that
  makes this possible.
- **Protected like real data.** The realisations used by the final control run
  fall under the exploratory rule of section 8.3: no validation or holdout
  number from them may be seen during development. Development uses the demo
  dataset and control realisations generated from other seeds.

## 6. Layer 1 — engine

### 6.1 Timeline (the contract everything else relies on)

For day index `t`, with raw open `O`, raw close `C`, adjusted close `A`:

```
adjustment factor   f[t]    = A[t] / C[t]
adjusted open       AO[t]   = O[t] * f[t]
overnight return    r_on[t] = AO[t] / A[t-1] - 1      (close t-1 → open t)
intraday return     r_id[t] = C[t] / O[t] - 1         (open t   → close t)
```

1. Features in row `t` use adjusted closes up to and including day `t`.
2. The decision `w*[t]` (target weights) is made after the close of day `t` from
   feature rows `≤ t`.
3. The trade executes at the open of day `t+1`. Before trading, holdings have
   drifted by `r_on[t+1]`.
4. Cost = `(commission_bps + slippage_bps) / 10,000 × Σ|traded notional|`,
   deducted at the open of `t+1`. Default 5 bps one-way (D-9); the report also
   shows 0 and 10 bps for the already-selected strategies, without re-selecting.
   "Traded notional" is purchases plus sales of assets, as a fraction of the
   portfolio value at that open: 1 for investing all the cash, 2 for replacing
   the whole portfolio. Moving to or from cash is free (D-34, fixed in M3).
5. New holdings earn `r_id[t+1]` to the close. Portfolio return for day `t+1` is
   `V_close[t+1] / V_close[t] - 1`.

Long-only, gross exposure ≤ 1, uninvested capital sits in cash earning zero.
The simulation is pure arithmetic on arrays: same inputs, same outputs, on any
machine.

### 6.2 Interfaces

```python
# data/
@dataclass(frozen=True)          # immutable record, like a Java record
class PricePanel:
    dates: np.ndarray            # shape (T,), datetime64[D]
    assets: tuple[str, ...]      # length N
    open: np.ndarray             # shape (T, N), float64, raw
    close: np.ndarray            # shape (T, N), raw
    adj_close: np.ndarray        # shape (T, N)

def load_snapshot(dataset_version: str, root: Path) -> tuple[PricePanel, DatasetManifest]: ...
def write_snapshot(table: pd.DataFrame, meta: SnapshotMeta, root: Path) -> DatasetManifest: ...
def make_splits(dates: np.ndarray, cfg: SplitConfig) -> Splits: ...     # index ranges [start, end)
def truncate(panel: PricePanel, end: int) -> PricePanel: ...            # rows [0, end) only

# engine/
def compute_returns(panel: PricePanel) -> ReturnParts: ...              # overnight, intraday, close-to-close
def feature_ret(adj: np.ndarray, window: int, skip: int) -> np.ndarray: ...   # (T, N); NaN during warm-up
def feature_vol(r_cc: np.ndarray, window: int) -> np.ndarray: ...
def feature_sma_ratio(adj: np.ndarray, window: int) -> np.ndarray: ...
def feature_drawdown(adj: np.ndarray, window: int) -> np.ndarray: ...

@dataclass(frozen=True)
class CostModel:
    commission_bps: float
    slippage_bps: float

@dataclass(frozen=True)
class BacktestResult:
    returns: np.ndarray          # (T,)   daily portfolio return
    held_weights: np.ndarray     # (T, N) weights at each close
    traded: np.ndarray           # (T,)   notional bought plus sold, per unit of portfolio value
    costs: np.ndarray            # (T,)   cost as a fraction of portfolio value

def run_backtest(panel: PricePanel, target_weights: np.ndarray, costs: CostModel) -> BacktestResult:
    """target_weights[t] is the decision after close t. A row of NaN means "do not trade"."""

def buy_and_hold(panel: PricePanel) -> np.ndarray: ...                  # equal weight at the start, never rebalanced
def xs_momentum(panel: PricePanel, lookback: int = 252, skip: int = 21,
                top_k: int = 3, every: int = 21) -> np.ndarray: ...     # 12-1 momentum, parameters from the literature, not tuned
```

### 6.3 Look-ahead tests (the heart of Layer 1)

Run in M3 on every feature function, on both baselines and on random weight
matrices, and again in M4 on a few hundred randomly sampled DSL strategies:

- **Future perturbation.** Pick a day `t`. Replace every price after `t`
  (including the open of `t+1`) with garbage. Features, signals and decisions in
  rows `≤ t` and portfolio returns up to the close of `t` must be bit-identical.
- **Prefix consistency.** A backtest on the panel truncated at `t` must equal
  the first `t` rows of the backtest on the full panel.
- **Scale invariance.** Multiplying all prices of an asset by a constant changes
  no feature and no decision.
- **Execution lag.** A decision at `t` must change holdings at `t+1`, not at
  `t`. A hand-computed 2-asset, 4-day example fixes every number of the
  accounting, including costs.
- **A deliberately leaky strategy must be caught.** The test suite contains a
  feature that peeks one day ahead and asserts that the perturbation test
  *fails* on it. A leak detector that has never detected a leak proves nothing.

### 6.4 Metrics

The contract came first: signatures, docstrings and tests with small
hand-computed examples, written before any body existed. The original plan
reserved the bodies for Oriol; he lifted that on 2026-11-11 (D-28) and Claude
implemented them against the unchanged tests. What each metric measures and why
it is defined as it is: [docs/METRICS.md](docs/METRICS.md).

```python
def cagr(returns: np.ndarray, periods_per_year: int = 252) -> float: ...
def volatility(returns: np.ndarray, periods_per_year: int = 252) -> float: ...
def sharpe(returns: np.ndarray, risk_free_per_period: float = 0.0, periods_per_year: int = 252) -> float: ...
def sortino(returns: np.ndarray, target_per_period: float = 0.0, periods_per_year: int = 252) -> float: ...
def max_drawdown(returns: np.ndarray) -> float: ...        # positive fraction, 0.25 means -25%
def calmar(returns: np.ndarray, periods_per_year: int = 252) -> float: ...
def turnover(traded: np.ndarray, periods_per_year: int = 252) -> float: ...   # traded notional per year
def exposure(held_weights: np.ndarray) -> float: ...       # mean gross exposure
```

Conventions fixed in the docstrings: simple daily returns; sample standard
deviation (`ddof=1`); annualisation by 252; an undefined value (zero variance,
fewer than two observations, zero drawdown in Calmar) returns `nan`, and the
benchmark treats a strategy with a `nan` metric as ineligible.

## 7. Layer 2 — strategy space and agents

### 7.1 Strategy DSL v1 (frozen in M4 on 2026-11-12; full reference in docs/DSL.md)

A strategy is one JSON object:

```json
{
  "dsl_version": "1",
  "signal": {"op": "cs_rank", "x": {"op": "ret", "window": 252, "skip": 21}},
  "portfolio": {"type": "top_k", "k": 3, "weighting": "equal", "min_score": null},
  "rebalance": {"every": 21}
}
```

| Kind | Operators |
|---|---|
| Leaves | `ret(window, skip)`, `vol(window)`, `sma_ratio(window)`, `drawdown(window)`, `const(value)` |
| Unary | `neg`, `abs`, `sign`, `cs_rank`, `cs_zscore` |
| Binary | `add`, `sub`, `mul`, `div`, `min`, `max`, `gt` |

- `window ∈ {5, 10, 21, 42, 63, 126, 189, 252}`, `skip ∈ {0, 5, 21}`,
  `const ∈ [-2, 2]` in steps of 0.05, `k ∈ 1..5`, `every ∈ {1, 5, 21}`,
  `weighting ∈ {equal, inverse_vol}`.
- Expression depth ≤ 4, total nodes ≤ 12. Unknown keys and operators are errors.
- **The language has no way to name an asset.** The same formula scores every
  asset and the portfolio rule picks by score. A model that remembers "tech did
  well" cannot express "buy asset B". This is the main structural defence
  against memorised market history (D-10).
- **Safe math.** A divisor with magnitude below 1e-12 gives NaN. Infinities
  become NaN. An asset with a NaN score is not eligible that day; if no asset is
  eligible the portfolio holds cash.
- **Ties share slots (changed in M4, D-39).** The provisional plan broke ties
  by asset index. That would let a constant score hold "the first k assets",
  which is naming assets through the back door. Assets with exactly equal
  scores now share the remaining slots equally, so the weights depend on the
  scores only; a test reorders the assets and requires the weights to be
  reordered and otherwise identical to the last bit.
- **Fixed in M4, unspecified before:** `min_score` is null or a value of the
  constant grid; `inverse_vol` uses the volatility of the last 63 days;
  `dsl_version`, `type`, `weighting`, `min_score` and `skip` may be omitted;
  whole numbers written as floats (21.0) are accepted (D-40).
- **Interpreter.** A recursive function over the validated tree with a fixed
  dictionary from operator name to numpy function. No `eval`, no `exec`, no
  imports of `os`, `subprocess`, `socket` or network code in the package (a test
  scans for them).

### 7.2 Canonical form, hashes, duplicates

- **Canonical form:** defaults filled in, keys sorted, numbers normalised, and
  the operands of commutative operators (`add`, `mul`, `min`, `max`) ordered by
  their own canonical text. Then `canonical_hash = SHA-256(compact JSON)`.
- **Behaviour hash:** SHA-256 of the strategy's research-period target weights
  rounded to 1e-9. Two formulas that differ on paper but hold the same positions
  every day (`cs_rank(x)` and `cs_rank(2·x)`) share it.
- An attempt whose canonical or behaviour hash was already seen in the same run
  is logged as a duplicate, consumes one attempt of the budget, and is never
  counted as a separate discovery.

### 7.3 Interfaces

```python
# dsl/
def validate(obj: object) -> list[str]: ...          # [] means valid; never raises on bad input
def canonicalize(strategy: dict) -> dict: ...
def canonical_hash(strategy: dict) -> str: ...
def to_target_weights(strategy: dict, panel: PricePanel) -> np.ndarray: ...   # (T, N)
def behaviour_hash(target_weights: np.ndarray, start: int, end: int) -> str: ...
def sample_strategy(rng: random.Random) -> dict: ... # always valid; versioned sampling distribution
def spec_text() -> str: ...                          # grammar description shown to agents

# agents/
class LLMClient(Protocol):                           # Protocol = structural interface: any class
    def chat(self, messages: list[Message], *,       # with a matching method satisfies it
             seed: int, temperature: float, json_mode: bool) -> LLMResponse: ...

class OllamaClient: ...   # host, model, timeout, retries with backoff, num_ctx, think=False
class MockLLM: ...        # deterministic, seeded; can be scripted to return invalid JSON,
                          # invalid strategies and duplicates so those paths are tested

class Proposer(Protocol):
    def propose(self, history: Sequence[Feedback]) -> Proposal: ...

class RandomProposer: ...                 # ignores history, calls sample_strategy
class LLMProposer: ...                    # reflect: bool

def run_research(proposer: Proposer, evaluator: ResearchEvaluator,
                 log: AttemptLog, clock: Clock) -> None: ...
```

*As built in M5:* the budget is not a parameter. It is a field of the run's
header, written on the first line of the log before the first attempt, so it
cannot be changed once results exist (D-46). The clock is a parameter because
only `cli.py` may read the time. An LLM reply is parsed by the proposer; the
loop receives a `Proposal` that holds either a candidate or the reason there
is none.

*As built in M6:* `LLMClient.chat` also takes `max_tokens`, and a client has
two more methods: `settings()` (model, digest and server version, for the run
header) and `prompt_limit()` (the longest prompt that is sure to fit). A client
fails in one of two ways: `LLMError` consumes the attempt, `LLMUnavailableError`
stops the run (D-51).

`spec_text()` is generated from the same tables the validator reads, so the
grammar shown to the model cannot drift from the grammar that is enforced.
The sampler draws from part of that grammar: a constant only as a second
operand and never alone, where an agent may write one anywhere (D-86). "The
same search space" means the same language and the same validator.

*Prompt version 2 (2026-11-12, D-59):* one revision before the freeze. The
system prompt also lists every allowed value set in a block of its own, an
invalid strategy is answered with the allowed values of the offending fields,
and the reflection request limits the notes to attempts that were evaluated.
Validated with one run on demo data; the invalid rate did not go down (10 of
40 before, 12 of 40 after). Version 2 is the frozen prompt.

### 7.4 The systems being compared

| System | Uses feedback | Model calls per attempt |
|---|---|---|
| Baselines (buy & hold, 12-1 momentum) | no search at all | 0 |
| Random search | no | 0 |
| LLM agent | yes: its own earlier strategies and their research metrics | 1 |
| LLM agent + reflection | yes, plus a written critique carried between rounds | 2 (1 for the first attempt, which has nothing to reflect on: D-55) |

Every searching system gets the same number of attempts per run. An LLM reply
that is not valid JSON or not a valid strategy consumes one attempt, exactly as
it would cost a real researcher time; the error message is fed back in the next
round. Results are reported per attempt and per valid strategy.

Secondary, pre-registered analysis: **time-matched random search**, where random
search gets as many attempts as fit in the LLM agent's median wall-clock time.
It answers "does the LLM beat brute force given the same time?" and is labelled
as secondary everywhere.

*As built in M8 (D-72):* random search makes one long run per seed and part
with the same seed and its own budget. The validation stage cuts it at the
median running time of each LLM system and applies the same selection rule to
the cut; the holdout stage evaluates what was selected. The cut comes from the
frozen logs. Measured speed of random search on a market of the real shape:
40,000 attempts in 822 s, about 17,000 in the 400 s the plain agent takes and
32,000 in the 673 s of the reflecting agent
([docs/measurements/random_search_speed_2026-11-13.json](docs/measurements/random_search_speed_2026-11-13.json)).
The pilot agrees: 8,000 attempts in 191 and 197 s, against 188 s for 7,500 in
that file (later attempts are cheaper, because more are duplicates). What
the comparison does not test: a cut of tens of thousands of candidates still
passes through the shortlist of 5, so it is the same rule on a longer search,
not the best a longer search could do (D-86).

### 7.5 Anonymization (D-10)

The agent sees: a task statement, the DSL specification, "N liquid assets
labelled A, B, C…", "T trading days indexed 0…T-1", the cost and timing rules,
and for each of its earlier attempts the strategy and its research-period
metrics. It never sees tickers, asset classes, calendar dates or prices.

A guard runs on every outgoing prompt and raises if it contains a ticker from
the universe, a four-digit year or a month name. A test runs the full mock demo
through that guard.

*As built in M6 (D-53, D-54):* the assets are not labelled at all, since the
language cannot refer to one; the prompt says "N anonymous liquid assets" and
gives day counts, never indices. The guard also covers the asset names of the
panel in use. Text the model itself wrote is cleaned of the same things before
it is shown to it again, so the guard only ever fires on the project's own
text.

## 8. Layer 3 — benchmark protocol

### 8.1 Stages

1. **Research.** For each system and each seed, one run of `n_attempts`. The
   process holds only research-period data. Attempts are appended to
   `attempts.jsonl` one line at a time and flushed to disk, so a run interrupted
   after two hours resumes where it stopped.
2. **Freeze.** A `freeze_manifest.json` records the SHA-256 of: every candidate
   strategy, the model name and digest, the prompt templates, the benchmark
   config, the dataset version, the selection-rule version and the git commit.
   The manifest's own hash identifies the experiment.
3. **Validation.** The frozen selection rule is applied (below). Output goes to
   files the research loop never reads.
4. **Holdout.** Each selected strategy and each baseline is evaluated once. A
   line is appended to `results/holdout_ledger.jsonl` (committed): timestamp,
   freeze hash, what was evaluated. Re-running with the same freeze hash returns
   the stored result. A different freeze hash is a new experiment and a new
   ledger line, so the number of times the holdout has been looked at is public.

### 8.2 Selection rule v1 (frozen on 2026-11-13, D-69)

- **Eligible** on a period: max drawdown ≤ 40%, annual turnover ≤ 24, mean
  exposure ≥ 20%, all metrics finite. Turnover is in the engine's unit (D-34):
  purchases plus sales per year, as a multiple of the portfolio value. 24 is
  replacing the whole portfolio once a month, which is what the earlier
  wording "one-way turnover ≤ 12" meant.
- **Shortlist** per run: the 5 distinct eligible candidates with the highest
  research Sharpe.
- **Selection** per run: among the shortlist, the candidate with the highest
  validation Sharpe that is also eligible on validation. Ties go to the earlier
  attempt. If none is eligible the run selects nothing, holds cash in the
  holdout, and is reported as such.

Thresholds may be tuned during exploratory work using research-period data only.
Any change bumps the version. After the freeze they do not change.

*After the audit of 2026-11-16 (D-81 to D-86), before the final run:* a final
run needs committed code and one commit for every run of a freeze; the ledger
also records the start of a final run's search on protected data and every
validation, and validation results are used only as recorded; the final run
is archived in `results/`. None of this changes a number or a rule.

*Frozen by Oriol on 2026-11-13 as version 1.* The drawdown limit was 30% until
then and was raised to 40% because buy and hold itself lost 37.1% in the real
research period: a limit the passive baseline fails would select for having
avoided 2008, not for prudence. Nothing else was changed, and no search had
been run on the real data (D-69, D-71).

### 8.3 Exploratory versus final runs

- `runs/exploratory/…`: research stage only on real data. Validation and
  holdout stages run only on synthetic data. The code refuses to evaluate the
  real holdout in an exploratory run.
- `runs/final/…`: the full protocol, once.

The reason for the rule: if the developer looks at validation numbers while
tuning prompts, the developer becomes the leak.

*As built in M7 (D-60 to D-67; the description of what is implemented is
[docs/PROTOCOL.md](docs/PROTOCOL.md)):*

- One configuration lists its data as **parts** (a dataset for every seed, or
  one control market per seed), and one freeze covers all parts. Run
  directories are `runs/<kind>/<name>/<part>/<system>/seed-<seed>/`.
- The order of the stages is enforced by the files on the disk, and each stage
  can be run again without computing anything twice.
- "Protected" data is market data and the final control realisations. An
  exploratory benchmark stops after research on it.
- The validation stage scores every evaluated strategy (for the rank
  correlation of section 8.5) and selects among the shortlist only.
- The holdout stage stores the daily holdout returns and the metrics at the
  other cost levels, so that nothing after it needs a holdout price.
- A final run refuses a provisional selection rule, and writes its ledger line
  before its result file. Exploratory runs keep a ledger of their own.

### 8.4 What is logged for every attempt

Run id and kind; system; seed; attempt number; UTC timestamp; elapsed wall-clock
since the run started; model name and digest; Ollama version; prompt template
version and prompt hash (full prompt text stored once per run); temperature;
LLM seed; number of model calls; prompt and output tokens; LLM latency;
backtest runtime; raw reply; status (`ok`, `invalid_json`, `invalid_strategy`,
`duplicate_canonical`, `duplicate_behaviour`, `eval_error`, `llm_error`); error
messages; strategy as proposed; canonical strategy; canonical hash; behaviour
hash; attempt it duplicates; every research metric; eligibility; selection-rule
version; dataset version and hashes; git commit; config hash.

### 8.5 Statistics

Two kinds of uncertainty, kept apart:

- **Across LLM seeds** (same market history, different runs): for each system,
  the spread of the selected strategy's Sharpe across seeds, shown as median,
  quartiles and range, plus a bootstrap over seeds. This says how repeatable the
  system is. It says nothing about other market periods: ten seeds on the same
  data are one market observation, not ten.
- **Across market periods** (same strategies, different history): a stationary
  block bootstrap of daily returns (mean block length 21 days, sensitivity at 10
  and 42) for the Sharpe of each selected strategy, and a *paired* block
  bootstrap (same resampled days for both sides) for the difference between
  systems.

Reported: effect sizes with both intervals, research → validation → holdout
decay for selected strategies, rank correlation between research and validation
Sharpe across all candidates, best-so-far curves per attempt and per second, and
counts of invalid, failed and duplicate attempts. No claim of superiority unless
the interval for the difference excludes zero, and the report states the number
of comparisons made.

*As built in M8 (D-73, D-76):* 95% percentile intervals from 2,000 resamples
with one fixed seed. A difference needs both of its intervals to exclude zero.
A run that selected nothing counts as a Sharpe ratio of 0. The comparisons are
fixed in the code: 11 per part. The numbers are computed from the stored
results (`bench/analysis.py`); the page is `bench/report.py`.

*Fixed on 2026-11-16, before any result (D-85):* two of the 22 comparisons are
primary, each LLM system against random search with the same budget on the
market part. The others are descriptive (docs/PROTOCOL.md, section 11).

### 8.6 The no-alpha control run (D-18)

The whole protocol is run a second time, unchanged, on the control datasets of
section 5.7: same systems, same model, same prompts, same attempt budget, same
selection rule. One freeze manifest covers the real run and the control run, so
nothing can be adjusted between them whichever runs first.

Reported per system, in its own section of the report:

- **Phantom-alpha rate (research):** the share of seeds in which the selected
  strategy's research Sharpe is above the research Sharpe of the buy-and-hold
  baseline (which starts in equal weights) on the same data. Every such case is a false discovery, because no
  strategy truly beats equal weight in this market. This rate is expected to be
  high for every system; it shows how easily a search manufactures a result.
- **False-pass rate (holdout):** the share of seeds in which the selected
  strategy also beats equal weight on the holdout. This measures what the
  protocol lets through. Luck alone puts it below one half.
- **Sharpe inflation:** the selected strategy's research Sharpe minus its true
  Sharpe, where the true value is its mean Sharpe over 200 fresh independent
  paths from the generator. Median and range across seeds.
- **Reference:** random search repeated on 200 control realisations (no model
  calls, so it costs minutes), to show how much the rates move from one random
  market to another. Labelled as a reference, not part of the paired comparison.

What it cannot show, stated in the report: with 8 seeds a rate is known only to
about ±0.3 (exact binomial interval), so the control can reveal a large
difference in phantom-alpha rate between systems and not a small one. A system
that does well on real data and no worse than random search here has not been
shown to be skilled; it has only not been shown to be fooled more easily.

The definitions above are fixed now. The numbers 200 and 200 were frozen with
the selection rule on 2026-11-13 (D-69).

*As built in M8 (D-74):* the true Sharpe is the mean over the research rows of
the fresh markets; the reference is a benchmark of its own, run through the
same four stages; the seeds of all fresh markets are in the configuration and
so in the freeze. The report also gives the inflation of a strategy's edge
over buy and hold, which leaves out the luck of the one market it was found on.

*Wording, made exact after the audit (D-86):* buy and hold starts in equal
weights and drifts, and a strategy with a constant score is equal weights
itself. Its measured true Sharpe equals buy and hold's to within 0.005, so
"every such case is a false discovery" holds to that precision; the true
Sharpe of every selected strategy is measured in any case.

**If time runs short, in this order:** drop the 200-realisation reference; run
the control with 4 seeds instead of 8; run it for random search only and say
that the LLM systems were not measured. The control datasets themselves and
their tests (M2) are not cut.

## 9. Compute budget

### 9.1 What was measured

Measured on 2026-11-11 on this machine (Apple M2 Pro, 16 GB RAM, macOS 27.0.1,
Ollama 0.40.16) with `scripts/measure_llm_latency.py`. Raw output:
[docs/measurements/llm_latency_2026-11-11.json](docs/measurements/llm_latency_2026-11-11.json).

Conditions: stand-in prompts of about 1,750 tokens (a DSL specification plus ten
earlier attempts), temperature 0.7, context window 8,192 tokens, thinking off
unless stated, 5 timed calls per cell (2 for the thinking rows), other apps open.

| Measurement | `qwen3.5:9b-q4_K_M` | `qwen3.5:4b-q4_K_M` |
|---|---|---|
| Cold load of the weights | 5.9 s | 2.7 s |
| Propose a strategy (JSON mode): median wall time (range) | 12.7 s (12.3–13.4) | 5.8 s (4.9–6.4) |
| Reflect (free text): median wall time (range) | 7.3 s (6.7–8.2) | 6.7 s (5.1–7.3) |
| Output length, propose / reflect (median tokens) | 162 / 120 | 114 / 162 |
| Output speed | 24.9 tokens/s | 41.4 tokens/s |
| Replies that parsed as JSON | 5 of 5 | 5 of 5 |
| Propose with thinking on | 125 s, no answer within 3,000 tokens (2 of 2 calls) | 78 s, no answer within 3,000 tokens (2 of 2 calls) |
| Memory when loaded | 4.9 GB, entirely on the GPU | not measured |

What these numbers do not establish:

- "Parsed as JSON" is not "valid strategy": the validator does not exist yet,
  and five calls cannot estimate a failure rate.
- Prompt-processing time for prompts of the same length varied from 2.2 s to
  6.2 s on the 9B model. The cause was not investigated (Ollama reuses work for
  a repeated prompt prefix, which is the likely explanation). The estimate below
  uses the slow figure.
- The real prompts differ from the stand-ins and grow by one earlier attempt per
  round. Latency is measured again with the real prompts in M6.

**Thinking mode stays off (D-5).** With it on, both models used the whole
3,000-token allowance on reasoning and never produced a strategy.

### 9.1b Re-measured in M6 with the real prompts

Measured on 2026-11-12 on the same machine, from the attempt logs of real runs
of `search llm` on the bundled demo dataset (9B model, prompt version 1,
temperature 0.7, context 8,192 tokens, thinking off, other apps open). Raw
output: [docs/measurements/llm_latency_2026-11-12.json](docs/measurements/llm_latency_2026-11-12.json),
produced by `scripts/llm_latency_from_logs.py`.

| Run (one seed each) | Model calls | Whole run | Per attempt | Propose call, median (range) | Reflect call, median (range) |
|---|---|---|---|---|---|
| Agent, 40 attempts | 40 | 400 s | 10.0 s | 9.4 s (5.7 to 16.7) | |
| Agent with reflection, 40 attempts | 79 | 673 s | 16.8 s | 8.1 s (5.6 to 13.7) | 8.2 s (6.5 to 15.2) |
| Agent, 5 attempts | 5 | 44 s | 8.8 s | 7.1 s (6.6 to 14.2) | |
| Agent with reflection, 5 attempts | 9 | 83 s | 16.6 s | 8.0 s (5.4 to 15.5) | 9.5 s (7.6 to 10.4) |

What the logs show about where the time goes:

- **The prompt grows faster than assumed.** 1,314 tokens at attempt 1 and
  6,104 at attempt 40: about 123 tokens per earlier attempt on a base of
  1,300, against the 110 on 1,050 assumed in section 9.2. At attempt 40 the
  prompt and a 400-token reply use 6,500 of the 8,192 tokens of context.
- **The server reuses most of the prompt.** 81% to 86% of all prompt tokens
  were already in the server's memory from the previous call (the system
  prompt and the older attempts do not change), and the rest cost 4.3 to 4.4
  ms per token. This is why calls are faster than in the first measurement
  although the prompts are longer.
- **Writing the reply is the larger part.** 24 to 25 tokens per second; a
  strategy reply has a median of about 150 tokens, a reflection 138.
- No call was retried and none failed, in 133 calls.

What these numbers do not establish: one seed per variant and run length, on
the demo dataset. Reply lengths differ between seeds, and a slow first call
after loading the model (14 s) is included in the short runs. The rates of
invalid replies seen in these runs (2 of 40 and 10 of 40) are single
observations, reported in PROGRESS.md, and not estimates.

### 9.2 Sizing

Per-call time is modelled as prompt processing plus generation:

```
propose = prompt_tokens × 3.4 ms + 6.5 s        (9B: 6.0 s per 1,750 prompt tokens; 162 tokens at 24.9/s)
reflect = prompt_tokens × 3.4 ms + 5.0 s        (120 tokens at 23.8/s)
prompt_tokens ≈ 1,050 + 110 × (attempts so far)
```

The 110 tokens per earlier attempt is an assumption (the stand-in history used
about 70); the 1,050 is the stand-in system prompt. At attempt 40 the prompt is
about 5,300 tokens, which fits the 8,192-token context with room for the reply.
The client will refuse to send a prompt that does not fit, because Ollama
truncates an over-long prompt without saying so.

LLM time for the two LLM systems together (agent, and agent with reflection):

| Model | Seeds × attempts | Model calls | As measured (prompt fixed at 1,750 tokens) | With prompt growth, no reuse |
|---|---|---|---|---|
| **9B** | **8 × 40** | **960** | **2.9 h** | **4.5 h** |
| 9B | 6 × 40 | 720 | 2.2 h | 3.4 h |
| 9B | 8 × 30 | 720 | 2.2 h | 3.0 h |
| 4B | 8 × 40 | 960 | 1.6 h | 2.0 h |

**Proposed final run: the 9B model, 8 seeds, 40 attempts per run.** Expect 3 to
4.5 hours of LLM time; allow 5.5 hours for one unattended run, which adds 20% for
thermal slowdown and retries. If the M6 re-measurement predicts more than 6
hours, the first knob is seeds (8 → 6), then attempts (40 → 30). The choice is
made before the final run, from latency alone, never from results.

*M6 re-measurement (section 9.1b):* one 40-attempt run took 400 s without
reflection and 673 s with it. Eight seeds of both are 8 × (400 + 673) s =
2.4 hours of LLM time; with the same 20% margin, 2.9 hours for one unattended
run. That is below the 6-hour limit, so **the planned size stands: 8 seeds, 40
attempts**, decided from latency alone. The table above is kept as the
estimate that was made before the measurement.

**The control run (section 8.6) costs the same again**: the same model calls
on the control datasets (952, not 960: the first attempt of a reflecting run
makes one call), so another 3 to 4.5 hours by the first estimate and about
2.4 to 2.9 hours by the M6 measurement, run as a second unattended session.
Total LLM time for the finished benchmark is therefore about 6 to 9 hours by
the first estimate, about 5 to 6 hours by the measurement, over two sessions. The real run and the control run use the
same seeds and attempts; if one is resized, both are.

*The time-matched random search changes this budget (M8, D-72).* By its
definition the long random run takes about as long as the slower agent: 822 s
for 40,000 attempts on a market of the real shape, per seed and part. That is
8 x 822 s = 1.8 hours per part, where the first plan expected the whole
non-LLM part to take minutes. Per part the research stage is therefore about
8 x (400 + 673 + 822) s = 4.2 hours, and about 8.5 hours for both parts; with
the same 20% margin, 10 hours, in two unattended sessions of about 5 hours.
The knob, if that is too much, is the budget of the long run
(`[time_matched] attempts`): a smaller one saves time and makes the report
say, where it ended early, that random search had less time than the agent.

Not measured yet, so stated as expectations rather than facts:

- Random search, backtests, the time-matched random baseline, the bootstrap and
  the report involve no model calls. A backtest is array arithmetic over about
  5,300 days × 10 assets, so the whole non-LLM part is expected to take minutes.
  *Measured in M3 on this machine:* one backtest of the real panel (5,283 days
  × 10 assets) takes 29 ms, the four slowest features together 15 ms, loading
  and verifying the snapshot 0.2 s. A thousand strategy evaluations are
  therefore well under a minute. The bootstrap and the report are measured in
  M8.
  *Measured in M5:* the whole research loop (sampling, validation, both hashes,
  backtest, scoring, one log line pushed to the disk) takes 29 ms per attempt
  on a synthetic panel with the shape of the real research data (3,021 days ×
  10 assets): 500 attempts of random search in 14.6 s.
- Exploratory work (prompt development on research data only) is capped at
  about the cost of one more final run. A pilot of 2 seeds × 20 attempts for
  both variants is about 22 minutes at the measured speed.

### 9.3 The two commands

| Command | Data | LLM | Hardware | Expected runtime |
|---|---|---|---|---|
| `phantom-alpha demo` | bundled synthetic file | mock | any laptop or the CI runner, offline | 30 s, measured on this Mac in M9 |
| `phantom-alpha benchmark --config configs/benchmark.toml --final --stage research --part market` | real snapshot | local Ollama, 9B | this Mac: M2 Pro, 16 GB, plugged in | about 4.2 hours, 5 with margin (LLM runs and the long random run) |
| the same with `--part control` | no-alpha control markets | local Ollama, 9B | same | the same again |
| `phantom-alpha benchmark --config configs/benchmark.toml --final` | both | none | same | minutes: freeze, validation, holdout |
| `phantom-alpha report runs/final/benchmark-v1` | 400 fresh synthetic markets | none | same | about 15 minutes the first time (the control analysis), a few minutes afterwards |

(The second and third row replace the plan's `--config configs/control.toml`:
one configuration, two parts, one freeze. D-60.)

Practical notes for the long run: plug the laptop in; run it under
`caffeinate -i` (a built-in macOS command that stops the machine sleeping while
a command runs); close memory-heavy apps, since free memory was 18% during the
measurement with other apps open; and if it is interrupted, re-running the same
command resumes from the last completed attempt.

## 10. Milestones

Each milestone ends with: tests run and output shown, a commit, a push, and
PROGRESS.md updated, with *implemented / tested / verified* stated separately.

**Priority and hand-over (set by Oriol, 2026-11-11).** M0 to M4 are to be done
and solid by 2026-11-16, in the current sessions. M5 onward may be continued in
later sessions by another model working from PROGRESS.md, which therefore has to
be complete enough to start from cold: state, exact next step, open questions,
known issues.

**Stop points.** Work stops and waits for Oriol's OK after **M3** (engine) and
after **M4** (DSL limits frozen). All other milestones continue into the next
one automatically. (There was a third stop after M1, the metrics hand-off; it
was passed on 2026-11-11.)

### M0 — Scaffold and tooling
`pyproject.toml` (uv, Python 3.12 pinned, `requires-python >= 3.11`), `src/`
layout, ruff, mypy strict, pytest, CLI stub, GitHub Actions workflow.
- **Accept:** `uv sync` builds the environment from the lockfile; lint, types
  and tests pass locally and in CI on a clean checkout.
- **Demo:** `uv run phantom-alpha --version`

### M1 — Metrics
Signatures, docstrings and tests with hand-computed examples for the eight
metrics, written first with every body raising `NotImplementedError`; then the
bodies (D-28).

The material is written for a reader who knows C and Java and has only read
Python:
- each docstring gives the definition in words, the formula, the conventions
  (what is annualised, which standard deviation) and one worked example with
  small numbers; it says what the function may assume about its input;
- each test checks one idea, has a name that says which, and shows the
  arithmetic behind its expected value in a comment, so a failing test says
  what is wrong and not only that something is;
- tests go from the simplest case to the edge cases (empty input, a single
  observation, zero variance, no drawdown);
- `docs/METRICS.md`: what each metric measures and why it is computed that
  way, and the Python and numpy constructs the code uses, each next to its C or
  Java equivalent.

- **Accept, contract:** before any body exists, every test fails only for the
  reason "not implemented"; each expected value in the tests is derived by hand
  in a comment.
- **Accept, bodies:** all metrics tests pass without any test having been
  changed to make them pass; mypy and ruff are clean.
- **Demo:** `uv run pytest tests/metrics -q`

### M2 — Data
Universe config, downloader, snapshot store, splits, the synthetic generator
with its two uses (demo dataset, no-alpha control of section 5.7), cross-check
against the secondary source, `docs/DATA.md`.
- **Accept:** a real snapshot exists locally with a manifest; loading verifies
  both hashes; a second write to the same version is refused (test); a
  tampered file is refused (test); splits are chronological and disjoint
  (test); the cross-check report is produced and its mismatches listed.
- **Accept, control:** the control realisations are generated, snapshotted and
  their content hashes committed in `configs/control.toml`; regenerating gives
  the same hashes (test); the control has the real dataset's asset count and
  split lengths (test); statistical tests on a long generated path find what
  the design promises and nothing else: equal means and volatilities across
  assets, no autocorrelation in returns or in squared returns, and the planted
  momentum effect present in the demo parameters and absent in the control
  parameters. These are tests of the generator; no strategy is run on the
  final control realisations.
- **Demo:** `uv run phantom-alpha data fetch` then
  `uv run phantom-alpha data verify <dataset_version>`, and
  `uv run phantom-alpha data make-control`
- **Outcome (2026-11-11):** done except the independent cross-check, which
  needs files downloaded by hand (D-29). Dataset in use:
  `etf10-20261111-a0f9ff85`.

### M3 — Engine
Return decomposition, features, backtester, cost model, baselines, the five
look-ahead tests of section 6.3.
- **Accept:** all look-ahead tests pass over ≥ 200 random weight matrices and
  both baselines; the leaky test strategy is caught; the hand-computed example
  matches to 1e-12; two runs of the same backtest are bit-identical.
- **Demo:** `uv run phantom-alpha baseline --dataset demo` (prints the metrics
  of both baselines)
- **Outcome (2026-11-11):** done. 121 engine tests; ten bugs planted in the
  engine one at a time were each caught by them (D-36).
- **Stop point:** wait for Oriol's OK.

### M4 — DSL
Spec tables, validator, canonicalizer, hashes, interpreter, sampler,
`docs/DSL.md` generated from code.
- **Accept:** 10,000 sampled strategies all validate and all evaluate without
  exception or non-finite weights; malformed inputs give error lists, never
  exceptions; commutative reorderings share a hash; the DSL momentum strategy
  reproduces the hand-coded baseline's weights exactly; the look-ahead tests of
  M3 pass on DSL strategies; the forbidden-import scan passes.
- **Demo:** `uv run phantom-alpha dsl check examples/momentum.json`
- **Outcome (2026-11-12):** done. 142 DSL tests; twenty bugs planted in the DSL
  and the portfolio rule one at a time, all caught after one test was added
  (D-44). The limits of section 7.1 are frozen as planned, with the changes
  listed there. Sampler version 1 is described in docs/DSL.md (D-41).
- **Stop point:** the DSL limits are frozen here; wait for Oriol's OK. This is
  also the planned hand-over point to later sessions.

### M5 — Search harness and random search
`Proposer` interface, research loop, research evaluator on truncated data,
attempt log, duplicate detection, random search.
- **Accept:** same seed gives a byte-identical attempt log; duplicates are
  flagged by both hashes (test with a planted pair); the evaluator's panel ends
  at the research boundary (test); an interrupted run resumes without repeating
  or skipping an attempt (test).
- **Demo:** `uv run phantom-alpha search random --attempts 50 --seed 0 --dataset demo`
- **Outcome (2026-11-12):** done. 191 tests for the loop, written and committed
  before the bodies; 45 bugs planted one at a time, all caught (D-50). The
  eligibility limits of section 8.2 exist as a rule object from here on, still
  provisional (D-45).

### M6 — LLM agent
Ollama client (config, timeouts, retries), mock LLM, prompts, anonymization
guard, `LLMProposer` with and without reflection.
- **Accept:** the whole loop runs offline with the mock (tests cover invalid
  JSON, invalid strategy, duplicate, timeout, retry); the prompt guard rejects
  planted tickers and dates; the config loader rejects non-loopback hosts and
  cloud models; a real run of 5 attempts per variant on the 9B model completes
  and its log is inspected by hand; real latency is re-measured with the real
  prompts and section 9 updated.
- **Demo:** `uv run phantom-alpha search llm --mock --attempts 20 --dataset demo`
  and `uv run phantom-alpha search llm --attempts 5 --reflect --dataset demo`
- **Outcome (2026-11-12):** done. 237 tests for the LLM agent and 9 for its
  command, the first 233 written and committed before the bodies; one of them
  was wrong and was corrected in its own commit; 56 planted bugs, 54 caught at
  once and 2 after a test was added for each (D-58). Four real runs on the 9B model (5 and 40 attempts, both
  variants) completed without a failed call; their logs were read by hand and
  every prompt was rebuilt from its log. Latency: section 9.1b.
- **Stop point (set by Oriol on 2026-11-12):** show a sample of the real
  attempt log and the re-measured latency.

### M7 — Protocol
Multi-seed orchestration, freeze manifest, selection rule, validation stage,
holdout stage and ledger, exploratory/final separation.
- **Accept:** on synthetic data the four stages run in order and refuse to run
  out of order (test); changing any frozen input changes the freeze hash
  (test); holdout in an exploratory run on real data is refused (test); no
  validation or holdout number appears in any prompt or in any file the
  research loop reads (test over a full mock run); a control configuration
  gives seed `i` of every system control realisation `i` (test), and the final
  control realisations are refused in an exploratory run exactly as real data
  is (test).
- **Demo:** `uv run phantom-alpha benchmark --config configs/demo.toml`
- **Outcome (2026-11-13):** done; the selection rule's limits were frozen by
  Oriol at the stop point he set (D-69). The contract and the
  hand-computed tests of the selection rule and of the period evaluator were
  committed before their bodies. The demo configuration runs the four stages
  on two parts in about twelve seconds. Planted bugs: PROGRESS.md.
- **Stop point (set by Oriol on 2026-11-12):** show the selection-rule
  thresholds before they are frozen.

### M8 — Statistics and report
Block bootstrap, paired bootstrap, seed variability, best-so-far curves,
decay tables, the no-alpha control section (section 8.6), self-contained HTML
report.
- **Accept:** the bootstrap recovers a known Sharpe on simulated returns within
  its stated interval at the nominal rate (coverage test); on i.i.d. data the
  block bootstrap agrees with the plain one; the report builds from a run
  directory with no network access and lists invalid, failed and duplicate
  attempts; given a control run directory, the report shows per system the
  phantom-alpha rate, the false-pass rate and the Sharpe inflation, each with
  its interval and the number of seeds behind it, and the three quantities are
  checked against a small hand-built run in a test.
- **Demo:** `uv run phantom-alpha report runs/exploratory/<run_id>`
- **Outcome (2026-11-15):** done, with the time-matched random search (D-72).
  The statistics, the cut of the long run and the summaries had their contract
  and hand-computed tests committed before their bodies (fe1f0fc, then
  cf8a49f), and none of those tests was changed. The page was looked at in a
  browser, which found three faults that are fixed. No package was installed
  (D-75). Planted bugs: PROGRESS.md.

### M9 — Commands, CI demo, README, the final run
`demo` and `benchmark` polished; CI runs the demo; README with architecture
diagram, results, limitations and related work (including Morgan Stanley's
AlphaLab); exploratory runs on research data; then one final run on real data
and one control run, both under the same freeze.
- **Accept:** `demo` finishes offline in under a minute and produces the same
  numbers twice; CI is green; the final run and the control run complete; their
  results are in the README exactly as produced, favourable or not.
- **Demo:** `uv run phantom-alpha demo`,
  `uv run phantom-alpha benchmark --config configs/benchmark.toml --final` and
  `uv run phantom-alpha benchmark --config configs/control.toml --final`
- **State (2026-11-16):** everything up to the final run is done: the `demo`
  command (30 s, the same files twice, run by CI), the README without results,
  the proposed final configuration with its own tests, and a pilot of the
  whole pipeline with the real model on development markets. **Stop point
  (set by Oriol on 2026-11-13): the final run is not started until he has
  seen the configuration and the freeze checklist** (PROGRESS.md).
- **Done (2026-11-17):** the final run `benchmark-v1` (market and control
  parts under one freeze) completed on Oriol's go; `results/` is committed
  and the README holds its results as produced.

### M10 — Independent review
A fresh read of the whole repository against this plan and CLAUDE.md. Problems
are reported before anything is changed.

## 11. Tooling and quality

| Tool | Role | Why this one |
|---|---|---|
| uv | environment, lockfile, pinned Python | one tool, exact reproducible installs |
| pytest | tests | the standard; plain functions and asserts |
| ruff | lint + format | one fast tool instead of flake8 + isort + black |
| mypy `--strict` | static types | closest thing Python has to a Java compiler's checks |
| GitHub Actions | CI | the Free plan's included allowance (about 2,000 Linux minutes a month) covers a private repo; with no payment method, jobs stop rather than bill |

Runtime dependencies, all free and open source: numpy, pandas, pyarrow,
yfinance, httpx. Each is added, and its exact version pinned
in `uv.lock`, in the milestone that first uses it (D-21). The plan also listed
jinja2 and matplotlib for the report; they were not needed and are not
installed (D-75). The command line uses
the standard library's `argparse` (D-20).

## 12. Risks

| Risk | Consequence | Response |
|---|---|---|
| Free data source breaks or changes | no real data | secondary source; snapshots make existing experiments immune |
| Holdout too short to separate systems | inconclusive result | say so; report effect sizes and intervals, not a winner |
| LLM remembers what worked historically | inflated LLM result | asset-blind DSL, anonymized prompts, documented as a limitation |
| Small model produces mostly invalid JSON | wasted budget | invalid rate is a reported result; JSON mode; error feedback |
| 9B model too slow or memory-tight on 16 GB | benchmark too long | measured now; 4B model is the fallback, decided before the final run |
| LLM runs not exactly repeatable across Ollama versions | weaker reproducibility | log version and digest; treat seeds as samples, not as replays |
| The control generator hides structure nobody intended | the "nothing to find" claim is false | generator tests in M2 check means, volatilities, autocorrelation and the absence of the planted effect |
| Work is handed to another model after M4 | drift from the plan, repeated mistakes | PROGRESS.md kept complete at every milestone; CLAUDE.md rules; stop points before the hand-over |

## 13. Defaults chosen (all eight accepted by Oriol on 2026-11-11)

1. Universe of 10 asset-class ETFs from 2005 rather than a larger set from a later date.
2. Splits 2005–2016 / 2017–2020 / 2021–2025.
3. Long-only, no leverage, cash earns zero, risk-free rate zero.
4. 5 bps one-way total cost.
5. The DSL cannot name an asset.
6. Invalid LLM output consumes an attempt.
7. Exploratory runs never touch real validation or holdout data.
8. Thinking mode off for the LLM (section 9).
