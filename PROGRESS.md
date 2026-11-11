# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-11)

**M0, M1 and M2 are done. M3 (engine) is next; after M3 work stops for Oriol's OK.**

- `PLAN.md` was approved by Oriol on 2026-11-11 with all section 13 defaults.
- Later the same day Oriol lifted the rule that reserved the metric bodies for
  him (D-28): the project is AI-assisted, he owns the design decisions.
- Target set by Oriol: **M0 to M4 done and solid by 2026-11-16.** M5 onward may
  be continued by another model from this file.
- Stop points: after **M3** and after **M4**. Other milestones run on into the
  next.

## Milestones

| Milestone | Implemented | Tested | Verified |
|---|---|---|---|
| Setup: tools, models, latency measurement | yes | no automated test (one-off script) | yes: versions printed, raw latency output committed |
| M0 scaffold and tooling | yes | yes | locally yes. **CI result not seen** (see known issues) |
| M1 metrics | yes: contract, 127 tests, eight bodies, `docs/METRICS.md` | yes: 127 pass | the tests were checked against 22 deliberately wrong variants, each caught (D-26) |
| M2 data | yes: panel, snapshots, splits, Yahoo source, derived adjusted close, quality checks, cross-check, synthetic generator, demo dataset, control datasets, `data` commands, `docs/DATA.md` | yes: 155 data tests pass (326 in total) | `data fetch`, `data verify`, `data list`, `data make-control`, `data diff` run on the real machine and their output inspected. **Not done: the independent cross-check** (D-29) |
| M3 engine | no | | |
| M4 DSL | no | | |
| M5 to M10 | no | | |

## What exists

- Tooling: `pyproject.toml`, `uv.lock`, `.python-version` (3.12); ruff, mypy
  strict on `src/`, pytest with warnings as errors; one CI job.
  Runtime dependencies: numpy, pandas, pyarrow, yfinance. Dev: pytest, ruff,
  mypy, pandas-stubs.
- `src/phantom_alpha/metrics/`: eight metrics and their contract.
- `src/phantom_alpha/data/`:
  - `panel.py`: `PricePanel` (read-only `(T, N)` arrays), `truncate`.
  - `splits.py`: `Splits`, `make_splits` (by end dates), `make_splits_from_lengths`.
  - `snapshot.py`: `write_snapshot` (never overwrites), `load_snapshot`
    (re-checks file hash, content hash and version name), canonical table.
  - `sources.py`: Yahoo download, reshaped to one row per (date, asset).
  - `adjust.py`: adjusted close derived from close and dividends (D-30).
  - `quality.py`, `crosscheck.py`: internal checks; return comparison against
    CSV files or another snapshot.
  - `synthetic.py`: one generator, exact arithmetic only (D-31);
    `no_alpha_params` for the control.
  - `demo.py`, `control.py`, `config.py`: the bundled demo dataset, the control
    builder, the TOML loaders.
- `src/phantom_alpha/demo_data/`: the committed demo snapshot
  `demo-g1s20261111-8d3a40ef` (8 assets, 1,500 days).
- `configs/universe.toml`, `configs/control.toml` (8 seeds with their hashes).
- `docs/datasets/etf10-20261111-a0f9ff85/`: manifest and quality report of the
  real dataset in use (prices are not in git).
- `src/phantom_alpha/cli.py`: `--version` and the `data` commands.
- Tests: `tests/test_cli.py`, `tests/test_architecture.py`, `tests/metrics/`,
  `tests/data/`.
- Local only (git-ignored `data/`): the real snapshot and the eight control
  snapshots. Rebuild with `data fetch` and `data make-control`.

## Next

**M3 (engine), PLAN sections 6.1 to 6.3 and milestone M3:**
1. `engine/returns.py`: overnight, intraday and close-to-close returns from a
   `PricePanel` (formulas in PLAN 6.1).
2. `engine/features.py`: `ret`, `vol`, `sma_ratio`, `drawdown`; every feature a
   ratio of prices; NaN during warm-up.
3. `engine/backtest.py` and `engine/costs.py`: `run_backtest(panel,
   target_weights, costs)`; decision after close t, trade at open t+1, costs on
   traded notional; define `traded[t]` precisely there (the turnover metric's
   unit depends on it).
4. `engine/baselines.py`: buy and hold, 12-1 cross-sectional momentum.
5. The five look-ahead tests of PLAN 6.3, including the deliberately leaky
   feature that must be caught, and the hand-computed 2-asset, 4-day example.
6. CLI: `baseline --dataset demo`.

Then **stop for Oriol's OK**.

## Open questions for Oriol

- **Turnover's unit** is fixed by the backtester in M3: `traded[t]` will be
  defined there (PLAN says one-way fraction of portfolio value). The metric
  itself is only `mean(traded) * periods_per_year`.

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
