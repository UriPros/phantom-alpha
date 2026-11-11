# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-11)

**M0, M1, M2 and M3 are done. Work is stopped at the M3 stop point, waiting for
Oriol's OK to start M4 (DSL).**

- `PLAN.md` was approved by Oriol on 2026-11-11 with all section 13 defaults.
- Later the same day Oriol lifted the rule that reserved the metric bodies for
  him (D-28): the project is AI-assisted, he owns the design decisions.
- Target set by Oriol: **M0 to M4 done and solid by 2026-11-16.** M5 onward may
  be continued by another model from this file.
- Stop points: after **M3** (now) and after **M4**. Other milestones run on
  into the next.

## Milestones

| Milestone | Implemented | Tested | Verified |
|---|---|---|---|
| Setup: tools, models, latency measurement | yes | no automated test (one-off script) | yes: versions printed, raw latency output committed |
| M0 scaffold and tooling | yes | yes | locally yes. **CI result not seen** (see known issues) |
| M1 metrics | yes: contract, 127 tests, eight bodies, `docs/METRICS.md` | yes | tests checked against 22 deliberately wrong variants, each caught (D-26) |
| M2 data | yes | yes: 155 tests | `data fetch / verify / list / make-control / diff` run and inspected. **Not done: the independent cross-check** (D-29) |
| M3 engine | yes: returns, four features, backtester, costs, two baselines, scoring, `baseline` command | yes: 121 engine tests (451 in total), including the five look-ahead tests of PLAN 6.3 and the hand-computed example to 1e-12 | `baseline` run on the demo and on the real data's research period; ten bugs planted in the engine one at a time, all caught (D-36); timings measured (PLAN 9.2) |
| M4 DSL | no | | |
| M5 to M10 | no | | |

Numbers produced so far (5 bp costs), for orientation only:

| Dataset, period | Baseline | Sharpe | CAGR | Max drawdown |
|---|---|---|---|---|
| Real, research 2006-02-02 to 2016-12-30 | buy and hold | 0.52 | 6.1% | 37.1% |
| Real, research | momentum 12-1, top 3 | 0.55 | 7.6% | 22.7% |
| Demo, research | buy and hold | 0.29 | 2.9% | 18.2% |
| Demo, research | momentum 12-1, top 3 | 0.74 | 10.9% | 22.3% |

No validation or holdout number of the real dataset or of the control datasets
has been computed or seen by anyone.

## What exists

- Tooling: `pyproject.toml`, `uv.lock`, `.python-version` (3.12); ruff, mypy
  strict on `src/`, pytest with warnings as errors; one CI job.
  Runtime dependencies: numpy, pandas, pyarrow, yfinance. Dev: pytest, ruff,
  mypy, pandas-stubs.
- `src/phantom_alpha/metrics/`: eight metrics and their contract.
- `src/phantom_alpha/data/`: `panel.py` (`PricePanel`, `truncate`),
  `splits.py`, `snapshot.py`, `sources.py`, `adjust.py`, `quality.py`,
  `crosscheck.py`, `synthetic.py`, `demo.py`, `control.py`, `config.py`.
- `src/phantom_alpha/engine/`:
  - `returns.py`: overnight, intraday, close-to-close returns.
  - `features.py`: `feature_ret`, `feature_vol`, `feature_sma_ratio`,
    `feature_drawdown`; ratios of prices only; NaN during warm-up.
  - `backtest.py`: `run_backtest(panel, target_weights, costs)`; the only place
    where "decided after close t" becomes "traded at open t+1".
  - `costs.py`: `CostModel`, `DEFAULT_COSTS` (5 bp), `NO_COSTS`.
  - `baselines.py`: `buy_and_hold`, `xs_momentum`, `top_k_equal_weights`.
  - `scoring.py`: `score(result, rows)` gives the eight metrics of a period.
- `src/phantom_alpha/demo_data/`: the committed demo snapshot
  `demo-g1s20261111-8d3a40ef` (8 assets, 1,500 days).
- `configs/universe.toml`, `configs/control.toml` (8 seeds with their hashes).
- `docs/`: `DECISIONS.md` (D-1 to D-38), `DATA.md`, `METRICS.md`,
  `datasets/etf10-20261111-a0f9ff85/` (manifest and report of the real dataset).
- `src/phantom_alpha/cli.py`: `--version`, the `data` commands, `baseline`.
- Tests: `tests/test_cli.py`, `tests/test_architecture.py`, `tests/metrics/`,
  `tests/data/`, `tests/engine/` (`helpers.py` holds the look-ahead detector
  `rows_that_change`, to be reused on DSL strategies in M4).
- Local only (git-ignored `data/`): the real snapshot and the eight control
  snapshots. Rebuild with `data fetch` and `data make-control`.

## Next

1. **Oriol:** give the OK for M4, or ask for changes to the engine. Things worth
   looking at before saying yes: the engine's rules at the top of
   `src/phantom_alpha/engine/backtest.py`, the hand-computed example in
   `tests/engine/test_backtest.py`, and decisions D-29 to D-38.
2. **M4 (DSL), PLAN section 7 and milestone M4**, after the OK:
   1. `dsl/spec.py`: the operator tables, parameter sets and limits of PLAN 7.1,
      as data that both the validator and `spec_text()` read.
   2. `dsl/validate.py`: `validate(obj) -> list[str]`, never raising on bad input.
   3. `dsl/canonical.py`: `canonicalize`, `canonical_hash`.
   4. `dsl/interpret.py`: `to_target_weights(strategy, panel)`, built on the
      engine's features and on `top_k_equal_weights`; safe math; rebalancing on
      day indices divisible by `every` (D-37); `behaviour_hash`.
   5. `dsl/sample.py`: `sample_strategy(rng)`, always valid.
   6. Tests: 10,000 sampled strategies validate and evaluate; malformed inputs;
      commutative reorderings share a hash; the DSL momentum strategy reproduces
      `xs_momentum` exactly; the look-ahead detector passes on a few hundred
      sampled strategies; the forbidden-import scan (already in
      `tests/test_architecture.py`) covers the new package.
   7. `docs/DSL.md` generated from the spec; CLI `dsl check <file>`.
   Then **stop for Oriol's OK** (DSL limits frozen; planned hand-over point).

## Open questions for Oriol

- **Independent cross-check of the prices** (D-29): will you download the ten
  CSV files from Stooq in your browser so the comparison can be run, or is the
  internal check against Yahoo's own adjusted close enough for the MVP?
- **`gh` login:** see known issues.

## Known issues and things to remember

- **CI has not been observed.** The workflow was pushed with action versions
  looked up on 2026-11-11 (`actions/checkout@v7.0.1`, `astral-sh/setup-uv@v10.3.3`,
  uv 0.13.7). If the first run fails for a reason unrelated to the code, that
  is the first thing to check.
- **ruff 0.17 formats Python code blocks inside Markdown.** Markdown is
  excluded in `pyproject.toml` because it reflowed the interface sketches in
  `PLAN.md`.
- **From Claude Code, `uv` and git writes must run outside the shell sandbox**
  (uv's cache and `.git` are outside what the sandbox may write).
- **GitHub access:** `git push` over HTTPS works through credentials already in
  the macOS keychain. `gh auth status` still reported "not logged in" from
  Claude Code's shell on 2026-11-11 after Oriol said he had logged in
  (`~/.config/gh` did not exist); to be re-checked with him.
- **The Ollama server is not a background service.** Start it when needed:
  `ollama serve`. The latency numbers were taken with
  `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1`. Not needed before M6.
- **Thinking mode must stay off** (`think: false`); see D-5.
- **The independent cross-check of the real data is not done** (D-29,
  docs/DATA.md section 6). It needs ten CSV files downloaded by hand from
  Stooq (or any other vendor) in a browser, then
  `uv run phantom-alpha data crosscheck etf10-20261111-a0f9ff85 --csv-dir <folder>`.
  The command is tested on hand-made files only.
- **CI and the generator's hashes.** The demo and control hashes were computed
  on this Mac (arm64). The generator was written to give identical bits on any
  machine (D-31), but that has not been observed on the Linux CI runner yet,
  because CI results cannot be read (next item). If
  `test_demo_file_is_what_the_generator_produces_today` or
  `test_control_realisations_reproduce_their_recorded_hashes` fails in CI and
  passes locally, that assumption is wrong and needs looking at first.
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
  blocked when it runs out, never billed). One short job per push.
