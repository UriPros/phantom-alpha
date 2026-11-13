# Phantom Alpha

Do local LLM agents doing quantitative research find real alpha, or phantom
alpha (strategies that look good on the data they were tuned on and decay
afterwards)?

Phantom Alpha is a local, reproducible platform for answering that: a
leakage-free daily backtesting engine, a bounded strategy language shared by
every system, and a frozen benchmark protocol that compares LLM agents against
random search with the same search space and the same number of attempts. It is
built to test whether the AI wins, not to make it win.

**Status: under construction. There are no results yet.** This file gets the
results, the limitations, the architecture diagram and the related work when
the benchmark has been run (milestone M9).

Known limitation, stated early: the price data comes from one free source
(Yahoo Finance) and has not been checked against an independent one. The
benchmark compares systems with each other on identical data, so this affects
all of them alike; it limits what can be said about absolute performance.
See [docs/DATA.md](docs/DATA.md).

- [PLAN.md](PLAN.md): design, protocol and milestones
- [PROGRESS.md](PROGRESS.md): what is implemented, tested and verified today
- [docs/DECISIONS.md](docs/DECISIONS.md): why each non-obvious choice was made
- [docs/DSL.md](docs/DSL.md): the strategy language every system must use
- [docs/DATA.md](docs/DATA.md), [docs/METRICS.md](docs/METRICS.md): the data and the metrics
- [docs/PROTOCOL.md](docs/PROTOCOL.md): research, freeze, validation, holdout, and what the code refuses
- [docs/FINDINGS.md](docs/FINDINGS.md): observations made while building it (single
  exploratory runs on synthetic data, not results)

## Setup

Requires [uv](https://docs.astral.sh/uv/). Everything else, including Python
3.12, is installed by uv into the project's own environment.

```bash
uv sync
uv run pytest -q
uv run phantom-alpha --version
uv run phantom-alpha benchmark --config configs/demo.toml   # the whole protocol on synthetic data, offline
```

No API keys, no paid services. LLM inference runs only through a local Ollama
server.
