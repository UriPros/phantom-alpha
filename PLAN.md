# Phantom Alpha — Plan

Status: **awaiting approval. Nothing below is implemented yet.**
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
logging; `demo` and `benchmark` commands; HTML report.

**If time runs short:** cut from the end of that list. Layer 1 rigor and the
protocol are never cut.

**Second iteration (not planned in detail here):** agents writing free Python
executed in Docker (no network, unprivileged user, no secrets, restricted
filesystem, CPU/memory/time limits; AST validation only as a quality filter,
never as the security boundary), compared against the DSL track; several models;
Deflated Sharpe Ratio with documented assumptions; Streamlit dashboard; a
risk-free rate series; a synthetic "no alpha exists" control dataset.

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
│   ├── demo.toml             # synthetic data + mock LLM
│   └── benchmark.toml        # model, seeds, trials, costs, selection version
├── docs/
│   ├── DECISIONS.md          # why X and not Y
│   ├── DATA.md               # source, fields, known limitations
│   ├── PROTOCOL.md           # the frozen protocol and selection rule
│   ├── DSL.md                # grammar reference (generated from code)
│   └── measurements/         # raw latency measurements
├── scripts/measure_llm_latency.py
├── src/phantom_alpha/
│   ├── data/                 # sources, snapshot, splits, synthetic, anonymize
│   ├── engine/               # features, backtest, costs, baselines
│   ├── metrics/              # signatures + docstrings by Claude, bodies by Oriol
│   ├── dsl/                  # spec, validate, canonical, interpret, sample
│   ├── agents/               # llm client, mock, prompts, proposers, loop
│   ├── bench/                # protocol, freeze, selection, ledger, stats, report
│   ├── demo_data/            # small bundled synthetic dataset
│   └── cli.py
├── tests/                    # mirrors src/ one to one
├── data/                     # git-ignored: raw downloads and snapshots
├── runs/                     # git-ignored: every run, exploratory and final
├── results/                  # committed by hand: final run summary + ledger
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
  open, high, low, close (raw), adjusted close, volume, dividends, splits.
- **Secondary, cross-check only:** Stooq daily CSV. Used to compare daily
  close-to-close returns; mismatches are reported, never auto-corrected.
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
  locally. Someone cloning the repo re-downloads, gets a new version with a
  different hash, and can compare but not bit-reproduce. That limit is documented.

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

A small dataset (8 assets, about 1,500 days) generated once by a seeded script
and **committed as a file**, with its hash checked by a test. The file, not the
generator, is the source of truth, because random-number streams can change
between library versions. It contains correlated random-walk returns with
volatility regimes and one weak planted momentum effect, documented in the
generator, so the demo has something to find.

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
    traded: np.ndarray           # (T,)   one-way traded fraction of portfolio value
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

### 6.4 Metrics (Oriol implements)

Claude writes the signatures, docstrings and tests with small hand-computed
examples. Oriol writes the bodies. Claude then reviews.

```python
def cagr(returns: np.ndarray, periods_per_year: int = 252) -> float: ...
def volatility(returns: np.ndarray, periods_per_year: int = 252) -> float: ...
def sharpe(returns: np.ndarray, risk_free_per_period: float = 0.0, periods_per_year: int = 252) -> float: ...
def sortino(returns: np.ndarray, target_per_period: float = 0.0, periods_per_year: int = 252) -> float: ...
def max_drawdown(returns: np.ndarray) -> float: ...        # positive fraction, 0.25 means -25%
def calmar(returns: np.ndarray, periods_per_year: int = 252) -> float: ...
def turnover(traded: np.ndarray, periods_per_year: int = 252) -> float: ...   # annualised one-way
def exposure(held_weights: np.ndarray) -> float: ...       # mean gross exposure
```

Conventions fixed in the docstrings: simple daily returns; sample standard
deviation (`ddof=1`); annualisation by 252; an undefined value (zero variance,
fewer than two observations, zero drawdown in Calmar) returns `nan`, and the
benchmark treats a strategy with a `nan` metric as ineligible.

## 7. Layer 2 — strategy space and agents

### 7.1 Strategy DSL v1 (provisional limits; frozen in M4)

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
  eligible the portfolio holds cash. Ties are broken by asset index, so the
  result never depends on sort internals.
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
                 n_attempts: int, log: AttemptLog) -> None: ...
```

`spec_text()` is generated from the same tables the validator reads, so the
grammar shown to the model cannot drift from the grammar that is enforced.

### 7.4 The systems being compared

| System | Uses feedback | Model calls per attempt |
|---|---|---|
| Baselines (buy & hold, 12-1 momentum) | no search at all | 0 |
| Random search | no | 0 |
| LLM agent | yes: its own earlier strategies and their research metrics | 1 |
| LLM agent + reflection | yes, plus a written critique carried between rounds | 2 |

Every searching system gets the same number of attempts per run. An LLM reply
that is not valid JSON or not a valid strategy consumes one attempt, exactly as
it would cost a real researcher time; the error message is fed back in the next
round. Results are reported per attempt and per valid strategy.

Secondary, pre-registered analysis: **time-matched random search**, where random
search gets as many attempts as fit in the LLM agent's median wall-clock time.
It answers "does the LLM beat brute force given the same time?" and is labelled
as secondary everywhere.

### 7.5 Anonymization (D-10)

The agent sees: a task statement, the DSL specification, "N liquid assets
labelled A, B, C…", "T trading days indexed 0…T-1", the cost and timing rules,
and for each of its earlier attempts the strategy and its research-period
metrics. It never sees tickers, asset classes, calendar dates or prices.

A guard runs on every outgoing prompt and raises if it contains a ticker from
the universe, a four-digit year or a month name. A test runs the full mock demo
through that guard.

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

### 8.2 Selection rule v1 (provisional thresholds; frozen in M7)

- **Eligible** on a period: max drawdown ≤ 30%, annual one-way turnover ≤ 12,
  mean exposure ≥ 20%, all metrics finite.
- **Shortlist** per run: the 5 distinct eligible candidates with the highest
  research Sharpe.
- **Selection** per run: among the shortlist, the candidate with the highest
  validation Sharpe that is also eligible on validation. Ties go to the earlier
  attempt. If none is eligible the run selects nothing, holds cash in the
  holdout, and is reported as such.

Thresholds may be tuned during exploratory work using research-period data only.
Any change bumps the version. After the freeze they do not change.

### 8.3 Exploratory versus final runs

- `runs/exploratory/…`: research stage only on real data. Validation and
  holdout stages run only on synthetic data. The code refuses to evaluate the
  real holdout in an exploratory run.
- `runs/final/…`: the full protocol, once.

The reason for the rule: if the developer looks at validation numbers while
tuning prompts, the developer becomes the leak.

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

Not measured yet, so stated as expectations rather than facts:

- Random search, backtests, the time-matched random baseline, the bootstrap and
  the report involve no model calls. A backtest is array arithmetic over about
  5,300 days × 10 assets, so the whole non-LLM part is expected to take minutes.
  Measured in M3, M5 and M8.
- Exploratory work (prompt development on research data only) is capped at
  about the cost of one more final run. A pilot of 2 seeds × 20 attempts for
  both variants is about 22 minutes at the measured speed.

### 9.3 The two commands

| Command | Data | LLM | Hardware | Expected runtime |
|---|---|---|---|---|
| `phantom-alpha demo` | bundled synthetic file | mock | any laptop or the CI runner, offline | target: under 1 minute (to be measured in M9) |
| `phantom-alpha benchmark --final` | real snapshot | local Ollama, 9B | this Mac: M2 Pro, 16 GB, plugged in | 3 to 5.5 hours (estimate above) |

Practical notes for the long run: plug the laptop in; run it under
`caffeinate -i` (a built-in macOS command that stops the machine sleeping while
a command runs); close memory-heavy apps, since free memory was 18% during the
measurement with other apps open; and if it is interrupted, re-running the same
command resumes from the last completed attempt.

## 10. Milestones

Each milestone ends with: tests run and output shown, a commit, a push, and
PROGRESS.md updated, with *implemented / tested / verified* stated separately.

### M0 — Scaffold and tooling
`pyproject.toml` (uv, Python 3.12 pinned, `requires-python >= 3.11`), `src/`
layout, ruff, mypy strict, pytest, CLI stub, GitHub Actions workflow.
- **Accept:** `uv sync` builds the environment from the lockfile; lint, types
  and tests pass locally and in CI on a clean checkout.
- **Demo:** `uv run phantom-alpha --version`

### M1 — Metrics contract (hand-off to Oriol)
Signatures, docstrings and tests with hand-computed examples for the eight
metrics. Bodies raise `NotImplementedError`.
- **Accept:** every test fails only for the reason "not implemented"; each
  expected value in the tests is derived by hand in a comment.
- **Demo:** `uv run pytest tests/metrics -q`
- **Then:** Oriol implements at his pace while M2 to M4 proceed. Claude reviews
  the code when it is ready. CI shows the metrics tests as a separate job that
  stays red until they pass. M5 cannot be verified before that.

### M2 — Data
Universe config, downloader, snapshot store, splits, synthetic demo dataset,
cross-check against the secondary source, `docs/DATA.md`.
- **Accept:** a real snapshot exists locally with a manifest; loading verifies
  both hashes; a second write to the same version is refused (test); a
  tampered file is refused (test); splits are chronological and disjoint
  (test); the cross-check report is produced and its mismatches listed.
- **Demo:** `uv run phantom-alpha data fetch` then
  `uv run phantom-alpha data verify <dataset_version>`

### M3 — Engine
Return decomposition, features, backtester, cost model, baselines, the five
look-ahead tests of section 6.3.
- **Accept:** all look-ahead tests pass over ≥ 200 random weight matrices and
  both baselines; the leaky test strategy is caught; the hand-computed example
  matches to 1e-12; two runs of the same backtest are bit-identical.
- **Demo:** `uv run phantom-alpha baseline --dataset demo` (prints daily-return
  summary; metric columns appear once M1 is implemented)

### M4 — DSL
Spec tables, validator, canonicalizer, hashes, interpreter, sampler,
`docs/DSL.md` generated from code.
- **Accept:** 10,000 sampled strategies all validate and all evaluate without
  exception or non-finite weights; malformed inputs give error lists, never
  exceptions; commutative reorderings share a hash; the DSL momentum strategy
  reproduces the hand-coded baseline's weights exactly; the look-ahead tests of
  M3 pass on DSL strategies; the forbidden-import scan passes.
- **Demo:** `uv run phantom-alpha dsl check examples/momentum.json`

### M5 — Search harness and random search
`Proposer` interface, research loop, research evaluator on truncated data,
attempt log, duplicate detection, random search. Needs the metrics from M1.
- **Accept:** same seed gives a byte-identical attempt log; duplicates are
  flagged by both hashes (test with a planted pair); the evaluator's panel ends
  at the research boundary (test); an interrupted run resumes without repeating
  or skipping an attempt (test).
- **Demo:** `uv run phantom-alpha search random --attempts 50 --seed 0 --dataset demo`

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

### M7 — Protocol
Multi-seed orchestration, freeze manifest, selection rule, validation stage,
holdout stage and ledger, exploratory/final separation.
- **Accept:** on synthetic data the four stages run in order and refuse to run
  out of order (test); changing any frozen input changes the freeze hash
  (test); holdout in an exploratory run on real data is refused (test); no
  validation or holdout number appears in any prompt or in any file the
  research loop reads (test over a full mock run).
- **Demo:** `uv run phantom-alpha benchmark --config configs/demo.toml`

### M8 — Statistics and report
Block bootstrap, paired bootstrap, seed variability, best-so-far curves,
decay tables, self-contained HTML report.
- **Accept:** the bootstrap recovers a known Sharpe on simulated returns within
  its stated interval at the nominal rate (coverage test); on i.i.d. data the
  block bootstrap agrees with the plain one; the report builds from a run
  directory with no network access and lists invalid, failed and duplicate
  attempts.
- **Demo:** `uv run phantom-alpha report runs/exploratory/<run_id>`

### M9 — Commands, CI demo, README, the final run
`demo` and `benchmark` polished; CI runs the demo; README with architecture
diagram, results, limitations and related work (including Morgan Stanley's
AlphaLab); exploratory runs on research data; then one final run.
- **Accept:** `demo` finishes offline in under a minute and produces the same
  numbers twice; CI is green; the final run completes; its results are in the
  README exactly as produced, favourable or not.
- **Demo:** `uv run phantom-alpha demo` and
  `uv run phantom-alpha benchmark --config configs/benchmark.toml --final`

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
yfinance, httpx, jinja2, matplotlib. Exact versions are pinned in `uv.lock` in M0.

## 12. Risks

| Risk | Consequence | Response |
|---|---|---|
| Free data source breaks or changes | no real data | secondary source; snapshots make existing experiments immune |
| Holdout too short to separate systems | inconclusive result | say so; report effect sizes and intervals, not a winner |
| LLM remembers what worked historically | inflated LLM result | asset-blind DSL, anonymized prompts, documented as a limitation |
| Small model produces mostly invalid JSON | wasted budget | invalid rate is a reported result; JSON mode; error feedback |
| 9B model too slow or memory-tight on 16 GB | benchmark too long | measured now; 4B model is the fallback, decided before the final run |
| LLM runs not exactly repeatable across Ollama versions | weaker reproducibility | log version and digest; treat seeds as samples, not as replays |
| Metrics not implemented in time | M5 onward blocked | M1 is handed over first; everything up to M4 is independent of it |

## 13. Defaults chosen that you may want to overrule

1. Universe of 10 asset-class ETFs from 2005 rather than a larger set from a later date.
2. Splits 2005–2016 / 2017–2020 / 2021–2025.
3. Long-only, no leverage, cash earns zero, risk-free rate zero.
4. 5 bps one-way total cost.
5. The DSL cannot name an asset.
6. Invalid LLM output consumes an attempt.
7. Exploratory runs never touch real validation or holdout data.
8. Thinking mode off for the LLM (section 9).
