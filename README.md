# Phantom Alpha

> **Result of the final run (benchmark-v1, 2026-11-17).** On ten real ETFs,
> scored once on 2021–2025, neither LLM agent could be told apart from random
> search given the same 40 attempts, and no system that searched beat simply
> buying and holding. On synthetic markets where there was nothing to find,
> the agents "found" an edge about as often as random search did.
> [Full report](results/benchmark-v1/report.html) · [numbers below](#results)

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
not to make it win.** "No detectable difference" is a valid result and is
reported as it is.

## Status

**The one final run has been made, and its results are below.** Engine,
strategy language, random search, the LLM agent with and without reflection,
the four-stage protocol, the statistics and the report are built and tested.
What is left is an independent review of the whole repository. What is
implemented, tested and verified is in [PROGRESS.md](PROGRESS.md).

## Results

The final run `benchmark-v1`, exactly as produced, favourable or not. Every
number comes from [`results/benchmark-v1/report.json`](results/benchmark-v1/report.json);
the page with the charts is [`results/benchmark-v1/report.html`](results/benchmark-v1/report.html)
(download it and open it in a browser; it needs no network).

| | |
|---|---|
| Question | Same search space, data, costs and number of attempts: does a local LLM agent find strategies that hold up out of sample better than random search? |
| Systems | random search; LLM agent; LLM agent with reflection; baselines buy and hold and 12-1 momentum |
| Model | `qwen3.5:9b-q4_K_M` (digest `56671c2ab938…`), Ollama 0.40.16, temperature 0.7, thinking off, prompt version 2 |
| Budget | 40 attempts per run, 8 seeds (101–108), 5 bp costs |
| Market part | ten ETFs (`etf10-20261111-a0f9ff85`): research 2005–2016, validation 2017–2020, holdout 2021–2025 |
| Control part | eight synthetic markets in which no strategy truly beats equal weights, one per seed |
| Provenance | code commit `d9c4f4b`, freeze `87a7fdb1…`, report made by the same commit; four lines in [`results/holdout_ledger.jsonl`](results/holdout_ledger.jsonl): research on each part, one validation, one holdout. The attempt logs, with every model answer, are in [`results/benchmark-v1/`](results/benchmark-v1/) |

Sharpe ratios are annualised, on the holdout 2021–2025 at 5 bp, unless a
column says otherwise. A difference is called **distinguishable** only if both
of its intervals exclude zero ([docs/PROTOCOL.md](docs/PROTOCOL.md), section
11): the seeds interval resamples the 8 seeds, the days interval resamples
holdout days in blocks of 21 (95%, 2,000 resamples).

### The two primary comparisons (market part, same budget)

| | Mean difference in holdout Sharpe | Seeds interval | Days interval | Distinguishable |
|---|---|---|---|---|
| LLM agent − random search | **+0.167** | [+0.073, +0.274] | [−0.189, +0.561] | **no** |
| LLM agent with reflection − random search | **+0.032** | [−0.125, +0.218] | [−0.285, +0.383] | **no** |

With blocks of 10 or 42 days the answer is the same. The plain agent was
ahead of random search on all 8 seeds (by +0.02 to +0.41), which is why its
seeds interval excludes zero. But the 8 seeds share one market history: the
seeds interval measures the randomness of the search, the days interval the
noise of the market, and the days interval (0.75 wide) is more than four
times the size of the effect.

### From research to validation to holdout (market part, median over seeds)

| | Research | Validation | Holdout |
|---|---|---|---|
| Random search | 0.83 | 1.27 | 0.39 |
| LLM agent | 0.73 | 1.20 | 0.56 |
| LLM agent with reflection | 0.70 | 0.85 | 0.36 |
| Random search, the agent's time (≈14,000 attempts) | 1.12 | 1.30 | 0.33 |
| Random search, the reflecting agent's time (≈34,500 attempts) | 1.15 | 1.27 | 0.19 |
| Buy and hold | 0.52 | 1.05 | 0.70 |
| Momentum 12-1 | 0.55 | 0.60 | 0.66 |

Validation (2017–2020) was a good period for everything, buy and hold
included; the fall comes in the holdout. Every system that searched ended
below both baselines there, although its strategies had looked better than
both on research. Mean holdout Sharpe over the seeds: random search 0.35, LLM
agent 0.52, with reflection 0.38.

Descriptive comparisons on the market part: random search − buy and hold
−0.35 and agent with reflection − buy and hold −0.32 are distinguishable;
LLM agent − buy and hold −0.19 is not. Agent with reflection − LLM agent is
−0.13, seeds [−0.23, −0.03], days [−0.27, +0.0001]: not distinguishable, by a
hair. The time-matched comparisons, agent − random search with the same time,
are +0.16 and +0.19, neither distinguishable. The rank correlation between
research and validation Sharpe across all candidates of a run (median over
seeds): random search 0.61, LLM agent 0.55, with reflection 0.25.

### The no-alpha control

Eight synthetic markets in which nothing can truly beat buy and hold, so any
apparent edge is phantom alpha by construction. **Phantom alpha:** the selected
strategy beat buy and hold on research. **False pass:** it also beat buy and
hold on the holdout. **Sharpe inflation:** research Sharpe minus the
strategy's true Sharpe, measured on 200 fresh markets. **Edge inflation:**
the same for its edge over buy and hold.

| | Phantom alpha | False pass | Sharpe inflation, median (range) | Edge inflation, median (range) |
|---|---|---|---|---|
| Random search | 3 of 8 (9–76%) | 2 of 8 | 0.09 (−0.16 to 0.25) | 0.10 (−0.06 to 0.30) |
| LLM agent | 5 of 8 (24–91%) | 4 of 8 | 0.25 (−0.17 to 0.39) | 0.19 (0.05 to 0.52) |
| LLM agent with reflection | 6 of 8 (35–97%) | 3 of 8 | 0.24 (−0.05 to 0.48) | 0.23 (0.06 to 0.44) |
| Random search, the agent's time | 8 of 8 | 2 of 8 | 0.52 (0.44 to 0.87) | 0.60 (0.41 to 0.85) |
| Random search, the reflecting agent's time | 8 of 8 | 3 of 8 | 0.63 (0.36 to 0.87) | 0.64 (0.51 to 0.82) |
| Reference: random search on 200 more markets | 142 of 200, 71% (64–77%) | 75 of 200, 38% | | |

In groups of 8 markets the reference's phantom-alpha rate ran from 50% to
88%. The benchmark's own random search, at 3 of 8, is below every one of
those groups: at the reference rate a result this low or lower has a chance
of about 5% (binomial, computed for this README, not in the report). None of the eleven comparisons of holdout Sharpe on the control part is
distinguishable (LLM agent − random search +0.05, with reflection −0.03).

### Invalid and duplicate attempts (of 320 per system and part)

| | Evaluated | Invalid | Duplicate |
|---|---|---|---|
| Market: random search | 317 | 0 | 3 (0.9%) |
| Market: LLM agent | 191 | 23 (7.2%) | 106 (33%) |
| Market: LLM agent with reflection | 152 | 68 (21%) | 100 (31%) |
| Control: random search | 315 | 0 | 5 (1.6%) |
| Control: LLM agent | 190 | 29 (9.1%) | 101 (32%) |
| Control: LLM agent with reflection | 157 | 38 (11.9%) | 125 (39%) |

Duplicates are strategies already tried, either written the same way or
behaving the same on research. No model call failed and no evaluation failed.
Median running time per run: LLM agent 307 s, with reflection 697 s; the long
random run (40,000 attempts) 796 s, so it outlasted both agents.

### What the data supports

- On this market, **neither LLM system can be told apart from random search
  with the same budget.** The plain agent's estimate is in its favour
  (+0.17), but well inside the market's noise.
- **No system that searched beat buy and hold on the holdout**; every
  estimate is negative, two of them distinguishable.
- **The agents produce phantom alpha at about the rate blind search does:** on
  markets with nothing to find, 5 and 6 of 8 of their selections looked
  better than buy and hold on research, against 71% for random search over
  200 markets.
- **More search meant more overfitting.** The longer random searches had the
  highest research Sharpe, the largest inflation and the lowest holdout
  Sharpe.
- **Reflection made the agent's output worse as a search process:** three
  times the invalid strategies of the plain agent on the market (21% against
  7%) and a weaker link between research and validation rankings.

### What the data does not support

- That the LLM agent beats random search, or that it is worse.
- That reflection lowers holdout performance: the difference is borderline and
  descriptive only.
- That the agents overfit more than random search with the same budget: their
  inflation medians are higher, but there is no interval, the ranges overlap,
  and there are 8 seeds.
- Anything about the model's prior knowledge of 2021–2025: there is no win on
  the market part for it to explain, and the control shows no edge either.
- Anything beyond this model, prompt, language and universe (see below).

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
- [docs/FINDINGS.md](docs/FINDINGS.md): observations made while building it,
  on synthetic data; they are not results of the benchmark
- [results/](results/): the holdout ledger and the archive and report of benchmark-v1
