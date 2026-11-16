# Phantom Alpha

Do local LLM agents doing quantitative research find real alpha, or phantom
alpha: strategies that look good on the data they were tuned on and decay
afterwards?

> Given the same search space, the same data, the same costs and the same
> number of attempts, does a local LLM agent find trading strategies that hold
> up out of sample better than random search does?

Phantom Alpha is the measuring instrument for that question: a leakage-free
daily backtesting engine, a bounded strategy language shared by every system,
and a frozen benchmark protocol. It runs on one laptop, with free data and a
local model, at zero running cost. **It is built to test whether the AI wins,
not to make it win.** "No detectable difference" is a valid result and would
be reported as it is.

## Status

**Built and tested; the final run has not been made. There are no results
yet.** Everything up to the final run exists: engine, strategy language,
random search, the LLM agent with and without reflection, the four-stage
protocol, the statistics and the report. What is implemented, tested and
verified today is in [PROGRESS.md](PROGRESS.md).

## Results

None yet. This section will hold the numbers of the one final run exactly as
they come out, favourable or not, together with the control run.

What exists so far are observations from single exploratory runs on synthetic
data, written down in [docs/FINDINGS.md](docs/FINDINGS.md). They are not
results of the benchmark.

## Why the answer can be trusted, whichever it is

1. **A leakage-free engine.** No feature, signal or decision can depend on the
   future. Strategies only say what they want to hold after the close of day
   *t*; one function turns that into trades at the open of day *t+1*. Tests
   replace every later price with garbage and require every earlier number to
   stay identical to the last bit, and a deliberately leaky strategy must be
   caught by the same test.
2. **One bounded search space.** Random search and the LLM agents propose
   strategies in the same small JSON language ([docs/DSL.md](docs/DSL.md)).
   The language cannot name an asset, so a model that remembers "tech did
   well" has no way to say "buy that one". Prompts carry no ticker, date or
   price.
3. **A frozen protocol.** Research, freeze, validation, holdout, in that
   order, enforced by the files on the disk. The holdout is looked at once.
   A committed ledger gets a line when the final run begins its search, when
   validation numbers are written and when the holdout is evaluated, and the
   freeze holds every run to one commit of the code.
4. **A market where the truth is known.** The whole protocol is run a second
   time on synthetic markets in which nothing can be found. Whatever a system
   "discovers" there is phantom alpha by construction, and how often that
   happens is reported.

## How it works

```mermaid
flowchart TB
    subgraph L3["Layer 3: benchmark"]
        PROTO["protocol<br/>research → freeze → validation → holdout"]
        STATS["statistics<br/>block bootstrap, seeds, control"]
        REPORT["report<br/>one self-contained HTML page"]
        LOG[("attempt logs + holdout ledger")]
    end
    subgraph L2["Layer 2: strategy space and agents"]
        LOOP["research loop<br/>(the same for every system)"]
        RAND["random search"]
        AGENT["LLM agent<br/>with / without reflection"]
        OLLAMA["local Ollama / mock model"]
        DSL["strategy language<br/>validate → canonical form → hash → interpret"]
    end
    subgraph L1["Layer 1: engine"]
        FEAT["point-in-time features"]
        BT["backtester<br/>decide after close t, trade at open t+1"]
        MET["metrics"]
    end
    subgraph L0["Data"]
        SNAP[("snapshots<br/>parquet + SHA-256")]
        SPLIT["research / validation / holdout"]
    end
    PROTO --> LOOP
    LOOP --> RAND --> DSL
    LOOP --> AGENT --> DSL
    AGENT --> OLLAMA
    DSL --> FEAT --> BT --> MET
    SNAP --> SPLIT --> FEAT
    LOOP --> LOG --> STATS --> REPORT
```

Imports only point downward (benchmark → agents → language → engine → data);
a test reads the source and fails otherwise.

| Stage | What it does | What it may see |
|---|---|---|
| research | every system, every seed: one run of the same loop, the same budget | prices up to the end of the research period |
| freeze | records the experiment: logs, candidates, model digest, prompt, rule, code | no prices |
| validation | the frozen rule picks one strategy per run from a shortlist of five | prices up to the end of validation |
| holdout | each selected strategy and each baseline, once | all prices |

| System | Uses feedback | Model calls per attempt |
|---|---|---|
| baselines: buy and hold, 12-1 momentum | no search | 0 |
| random search | no | 0 |
| LLM agent | its own earlier strategies and their research metrics | 1 |
| LLM agent + reflection | the same, plus a written critique carried between rounds | 2 |

Data: ten US-listed ETFs, one per asset class, daily from 2005. Research
2005–2016, validation 2017–2020, holdout 2021–2025. Model:
`qwen3.5:9b-q4_K_M` on a local Ollama server, thinking off.

A secondary analysis, fixed in advance, asks the other fair question: does the
agent beat random search given the same *time*, not the same number of
attempts? ([docs/PROTOCOL.md](docs/PROTOCOL.md), section 8.)

## Try it

Requires [uv](https://docs.astral.sh/uv/). Everything else, including Python
3.12, is installed by uv into the project's own environment. No API keys, no
paid services, no network after the install.

```bash
uv sync
uv run pytest -q
uv run phantom-alpha demo      # the whole protocol on synthetic data with a mock model, then the report
```

The demo runs offline in well under a minute and gives the same numbers every
time. Its "agents" are a mock model that returns draws of the random sampler:
it shows that the pipeline works and says nothing about any language model.
The page it writes is `runs/demo/report.html`.

```bash
uv run phantom-alpha benchmark --config configs/demo.toml   # the four stages only
uv run phantom-alpha report runs/exploratory/demo           # the report of any run
uv run phantom-alpha dsl spec                               # the language as the agents see it
```

Running the real model needs a local [Ollama](https://ollama.com) server with
the pinned model. The configuration loader refuses any host that is not this
machine and any cloud model.

## What this can and cannot show

- **One holdout is short.** Five years estimate a Sharpe ratio with a standard
  error of about 0.5. Only large differences between systems can be told from
  noise; the report gives intervals, not a winner, unless both of its
  intervals exclude zero.
- **Eight seeds are one market observation.** Seeds measure how repeatable a
  system is on this history, not how it would do in another decade.
- **One model, one prompt, one language, one universe.** A different model or
  a richer language could give a different answer. The prompt had exactly one
  revision before it was frozen ([docs/DECISIONS.md](docs/DECISIONS.md), D-59).
- **The holdout lies inside the model's training period.** 2021 to 2025 is
  out of sample for the *search*: no strategy was scored on it before the
  freeze. It is not out of sample for the *model*, which has read about those
  years, while random search has read nothing. So the market part alone
  cannot separate skill from priors: an agent that does better there may be
  searching better or may know what worked. **The control part is the answer
  to this confound**: in markets generated for the purpose there is nothing
  to remember, and the two parts are read together.
- **The language cannot name an asset, but it can describe one.** Prompts are
  anonymised and no formula can say "buy that fund". But with one fund per
  asset class, a feature such as volatility tells the classes apart: "the
  three calmest assets" is nearly always the bond funds. A model that knows
  which kind of asset did well can aim at it through its behaviour.
- **Two comparisons are primary**, fixed before any result: each LLM system
  against random search with the same budget, on the real market. The other
  twenty the report makes (baselines, the two agents against each other, the
  time-matched ones, everything on the control) are descriptive
  ([docs/PROTOCOL.md](docs/PROTOCOL.md), section 11).
- **Random search draws from part of the language.** Both sides write the same
  language and pass the same validator, but the sampler never draws a few
  forms an agent may write (a constant alone, or as a first operand).
- **The universe was chosen in 2026** from funds that survived and grew.
  Choosing by asset class reduces that bias and does not remove it.
- **One free data source, not cross-checked.** Prices come from Yahoo Finance
  and were not compared with an independent source
  ([docs/DATA.md](docs/DATA.md)). Every system sees the same data, so this
  limits statements about absolute performance more than comparisons.
- **The risk-free rate is taken as zero**, costs are a flat 5 basis points,
  and strategies are long-only without leverage.
- **The control can reveal a large difference, not a small one.** With eight
  seeds a rate is known to about ±0.3.
- **"Same time" means this laptop's time**: model calls on its GPU against
  single-threaded Python. And the time-matched comparison keeps the shortlist
  of five, so it tests the same selection rule on a longer random search, not
  the best such a search could do.

## How it was built

The project is AI-assisted and says so: the code was written with Claude Code,
under rules that are in the repository ([CLAUDE.md](CLAUDE.md)). The author
owns the design decisions, each recorded with its reason in
[docs/DECISIONS.md](docs/DECISIONS.md). For anything that produces a reported
number, the definition and hand-computed tests were committed before the code,
and the tests were then themselves tested by planting bugs one at a time.

## Related work

- **AlphaLab** (Hogan et al., Morgan Stanley, [arXiv:2604.08590](https://arxiv.org/abs/2604.08590))
  is an autonomous multi-agent research harness built on frontier hosted
  models; it was evaluated on CUDA kernel optimisation, LLM pretraining and
  traffic forecasting, and stresses that a faulty evaluation undermines a
  whole research campaign. Phantom Alpha is far smaller and asks a narrower
  question: with the evaluation fixed and trusted in advance, does a small
  local model find anything that random search does not?
- **AlphaAgent** ([arXiv:2502.16789](https://arxiv.org/abs/2502.16789))
  mines alpha factors with LLM agents and adds regularisation against alpha
  decay. Phantom Alpha does not try to improve the agent; it measures decay
  against a random-search baseline and a no-alpha control.
- Bailey and López de Prado, *The Deflated Sharpe Ratio* (2014), and Bailey,
  Borwein, López de Prado and Zhu, *The Probability of Backtest Overfitting*
  (2017): why the best of many backtests is biased, which is the reason for
  the frozen protocol here. A deflated Sharpe ratio is planned for a second
  iteration.
- Politis and Romano, *The Stationary Bootstrap* (1994): the block bootstrap
  behind the report's intervals.
- Jegadeesh and Titman, *Returns to Buying Winners and Selling Losers* (1993):
  the momentum effect behind the 12-1 baseline.

## Documents

- [PLAN.md](PLAN.md): design, protocol and milestones
- [PROGRESS.md](PROGRESS.md): what is implemented, tested and verified today
- [docs/DECISIONS.md](docs/DECISIONS.md): why each non-obvious choice was made
- [docs/PROTOCOL.md](docs/PROTOCOL.md): the four stages and what the code refuses
- [docs/DSL.md](docs/DSL.md): the strategy language every system must use
- [docs/DATA.md](docs/DATA.md), [docs/METRICS.md](docs/METRICS.md): the data and the metrics
- [docs/FINDINGS.md](docs/FINDINGS.md): observations made while building it
