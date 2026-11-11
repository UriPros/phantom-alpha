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

- [PLAN.md](PLAN.md): design, protocol and milestones
- [PROGRESS.md](PROGRESS.md): what is implemented, tested and verified today
- [docs/DECISIONS.md](docs/DECISIONS.md): why each non-obvious choice was made

## Setup

Requires [uv](https://docs.astral.sh/uv/). Everything else, including Python
3.12, is installed by uv into the project's own environment.

```bash
uv sync
uv run pytest -q
uv run phantom-alpha --version
```

No API keys, no paid services. LLM inference runs only through a local Ollama
server.
