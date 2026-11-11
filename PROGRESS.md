# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-11)

**M0 and M1 are done. Work is stopped at the M1 stop point, waiting for Oriol's
OK to start M2 (data).**

- `PLAN.md` was approved by Oriol on 2026-11-11 with all section 13 defaults.
- Target set by Oriol: **M0 to M4 done and solid by 2026-11-16.** M5 onward may
  be continued by another model from this file.
- Stop points: after **M1** (now), after **M3**, after **M4**. Other milestones
  run on into the next.

## Milestones

| Milestone | Implemented | Tested | Verified |
|---|---|---|---|
| Setup: tools, models, latency measurement | yes | no automated test (one-off script) | yes: versions printed, raw latency output committed |
| M0 scaffold and tooling | yes | yes: 44 tests pass locally; ruff, format check and mypy clean | locally yes (`uv run phantom-alpha --version` prints `phantom-alpha 0.1.0`). **CI result not seen**: `gh` is not logged in |
| M1 metrics contract | signatures, docstrings, 126 tests, guide. **Bodies not implemented: they are Oriol's** | the 126 tests fail, all with `NotImplementedError` and nothing else, which is the acceptance criterion | tests validated against a throwaway reference outside the repo: 126 pass; 22 wrong variants each caught (D-26) |
| M2 data | no | | |
| M3 engine | no | | |
| M4 DSL | no | | |
| M5 to M10 | no | | |

## What exists

- `pyproject.toml`, `uv.lock`, `.python-version` (3.12): hatchling build, ruff,
  mypy strict on `src/`, pytest with warnings as errors. Runtime dependency so
  far: numpy 2.5.4. Dev: pytest 9.2.0, ruff 0.17.4, mypy 2.4.1.
- `src/phantom_alpha/cli.py`: argparse CLI with `--version` only. Subcommands
  are added when the code behind them exists.
- `src/phantom_alpha/metrics/`: `conventions.py` (shared rules, `ZERO_TOLERANCE`),
  `performance.py` (cagr, volatility, sharpe, sortino, max_drawdown, calmar),
  `activity.py` (turnover, exposure). Every body is `raise NotImplementedError`.
- `tests/test_cli.py`, `tests/test_architecture.py` (layering, relative imports,
  eval/exec/pickle/dynamic imports, DSL forbidden imports; each checker also run
  on planted violations).
- `tests/metrics/test_1_exposure.py` to `test_9_contract.py`.
- `docs/METRICS_GUIDE.md`: how Oriol works through the metrics.
- `.github/workflows/ci.yml`: job `checks` (everything except `tests/metrics`)
  and job `metrics` (only `tests/metrics`, red until implemented; D-27).
- `README.md`: stub with status and setup; results come in M9.

## Next

1. **Oriol:** give the OK for M2. Separately, at your own pace, implement the
   metrics following `docs/METRICS_GUIDE.md`. M2 to M4 do not need them (D-19);
   M5 does.
2. **Oriol, optional but useful:** `gh auth login --hostname github.com
   --git-protocol https --web`, so CI results can be read from the terminal.
   Until then, look at the Actions tab of the repository: `checks` should be
   green and `metrics` red.
3. **M2 (after the OK), in this order:**
   1. Add pandas, pyarrow and yfinance with `uv add` (approved list, D-21).
   2. First acceptance check: does a Yahoo Finance download of the ten tickers
      work today? If not, swap to Stooq as primary and record it in DECISIONS.
   3. `configs/universe.toml`, snapshot store (`write_snapshot`,
      `load_snapshot`), splits, `truncate`.
   4. Synthetic generator with two parameter sets: demo (planted momentum,
      committed file) and no-alpha control (PLAN 5.7, D-18: identical assets,
      independent days, one realisation per seed, hashes in `configs/control.toml`).
   5. Cross-check against the secondary source, `docs/DATA.md`.
   6. Acceptance criteria and demo commands: PLAN section 10, M2.
4. **When Oriol says the metrics are implemented:** run `uv run pytest
   tests/metrics -q`, `uv run mypy`, `uv run ruff check .`; review the code like
   a senior engineer (contract, numerical behaviour, readability, loop versus
   array operation) and report before changing anything; never rewrite his
   bodies. Then merge the two CI jobs back into one (remove `--ignore` and the
   `metrics` job).

## Open questions for Oriol

- **D-19:** the OK after M1 is read as "hand-off received", not "metrics
  implemented". Correct it if you meant the second.
- **Turnover's unit** is fixed by the backtester in M3: `traded[t]` will be
  defined there (PLAN says one-way fraction of portfolio value). The metric
  itself is only `mean(traded) * periods_per_year`.

## Known issues and things to remember

- **CI has not been observed.** The workflow was pushed with action versions
  looked up on 2026-11-11 (`actions/checkout@v7.0.1`, `astral-sh/setup-uv@v10.3.3`,
  uv 0.13.7). If the first run fails for a reason unrelated to the code, that
  is the first thing to check.
- **`uv run pytest -q` is red by design** until the metrics are implemented.
  Use `uv run pytest -q --ignore=tests/metrics` for everything else.
- **ruff 0.17 formats Python code blocks inside Markdown.** Markdown is
  excluded in `pyproject.toml` because it reflowed the interface sketches in
  `PLAN.md`.
- **From Claude Code, `uv` and git writes must run outside the shell sandbox**
  (uv's cache and `.git` are outside what the sandbox may write).
- **GitHub access:** `git push` over HTTPS works through credentials already in
  the macOS keychain. `gh` is installed but not logged in; Oriol runs the login.
- **The Ollama server is not a background service.** Start it when needed:
  `ollama serve`. The latency numbers were taken with
  `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1`. Not needed before M6.
- **Thinking mode must stay off** (`think: false`); see D-5.
- **Data sources are not yet tested.** First check of M2.
- **The control run doubles the LLM time** of the finished benchmark (about 6 to
  9 hours over two sessions; PLAN 9.2). Its cut order is in PLAN 8.6.
- **Homebrew side effects of the setup:** installing Ollama pulled in
  `python@3.15` and re-pointed `/opt/homebrew/bin/python3` to it (`python3.14`
  is still installed; the shell default is still the system 3.9.6; the project
  uses uv's 3.12). `uv` is installed twice (`~/.local/bin` and Homebrew);
  `brew uninstall uv` removes the duplicate if wanted. The two models take
  9.9 GB in `~/.ollama`.
- **CI on a private repo uses GitHub's included Actions allowance** (about
  2,000 Linux minutes a month on the Free plan; with no payment method, jobs are
  blocked when it runs out, never billed). Two short jobs per push.
