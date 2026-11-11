# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-12)

**M0 to M4 are done. Work is stopped at the M4 stop point, waiting for Oriol's
OK. The strategy language and the sampler are frozen at version 1. This is the
planned hand-over point: M5 onward can be continued from this file.**

- `PLAN.md` was approved by Oriol on 2026-11-11 with all section 13 defaults.
- The project is AI-assisted and says so; Oriol owns the design decisions (D-28).
- Oriol's target, M0 to M4 done and solid by 2026-11-16, is met.
- Remaining stop points: none planned after M4. Milestones M5 to M10 run on
  into the next unless Oriol says otherwise. M10 (the independent review)
  reports problems before changing anything.

## Milestones

| Milestone | Implemented | Tested | Verified |
|---|---|---|---|
| Setup: tools, models, latency measurement | yes | no automated test (one-off script) | versions printed, raw latency output committed |
| M0 scaffold and tooling | yes | yes | locally and in CI (Linux x86-64) |
| M1 metrics | yes: eight metrics, `docs/METRICS.md` | 127 tests | tests checked against 22 wrong variants (D-26) |
| M2 data | yes | 149 tests | `data` commands run on the real machine and inspected. No independent cross-check, by decision (D-29) |
| M3 engine | yes | 130 tests, incl. the five look-ahead tests and the hand-computed example to 1e-12 | `baseline` run on demo and on real research data; ten planted bugs all caught (D-36) |
| M4 DSL | yes: spec tables, validator, canonical form and hash, interpreter, behaviour hash, sampler, generated reference, `dsl` commands | 143 DSL tests (610 in total: 127 metrics, 149 data, 130 engine, 143 DSL, 40 architecture, 21 command line), incl. 10,000 sampled strategies, look-ahead, asset reordering | `dsl check` run on the three example files; twenty planted bugs all caught after one test was added (D-44) |
| M5 to M10 | no | | |

Numbers produced so far (5 bp costs), for orientation only:

| Dataset, period | Strategy | Sharpe | CAGR | Max drawdown |
|---|---|---|---|---|
| Real, research 2006-02-02 to 2016-12-30 | buy and hold | 0.52 | 6.1% | 37.1% |
| Real, research | momentum 12-1, top 3 | 0.55 | 7.6% | 22.7% |
| Demo, research | buy and hold | 0.29 | 2.9% | 18.2% |
| Demo, research | momentum 12-1, top 3 | 0.74 | 10.9% | 22.3% |

No validation or holdout number of the real dataset or of the control datasets
has been computed or seen by anyone. No search of any kind has been run on the
real dataset: the sampler was shaped on the synthetic demo data only (D-41).

## What exists

- Tooling: `pyproject.toml`, `uv.lock`, `.python-version` (3.12); ruff, mypy
  strict on `src/`, pytest with warnings as errors; one CI job.
  Runtime dependencies: numpy, pandas, pyarrow, yfinance. Dev: pytest, ruff,
  mypy, pandas-stubs. Still to add when first used (approved list): httpx (M6),
  jinja2 and matplotlib (M8).
- `src/phantom_alpha/metrics/`: eight metrics and their contract.
- `src/phantom_alpha/data/`: `panel.py` (`PricePanel`, `truncate`), `splits.py`,
  `snapshot.py`, `sources.py`, `adjust.py`, `quality.py`, `crosscheck.py`,
  `synthetic.py`, `demo.py`, `control.py`, `config.py`.
- `src/phantom_alpha/engine/`: `returns.py`, `features.py`, `backtest.py`
  (`run_backtest`), `costs.py` (`DEFAULT_COSTS` = 5 bp), `portfolio.py` (the
  one top-k rule, D-39), `baselines.py`, `scoring.py` (`score(result, rows)`).
- `src/phantom_alpha/dsl/`:
  - `spec.py`: the language as tables; `spec_text()` is what agents will be shown.
  - `validate.py`: `validate(obj) -> list[str]`, never raises.
  - `canonical.py`: `canonicalize`, `canonical_hash`, `InvalidStrategyError`.
  - `interpret.py`: `Interpreter(panel)` with `.scores()` and
    `.target_weights()` (keeps a feature cache: create one per panel),
    `to_target_weights`, `behaviour_hash(target_weights, start, end)`.
  - `sample.py`: `sample_strategy(rng: random.Random)`, `SAMPLER_VERSION = 1`.
  - `reference.py`: generates `docs/DSL.md`.
- `src/phantom_alpha/demo_data/`: the committed demo snapshot
  `demo-g1s20261111-8d3a40ef` (8 assets, 1,500 days).
- `configs/universe.toml`, `configs/control.toml` (8 seeds with their hashes).
- `examples/`: `momentum.json`, `risk_adjusted_trend.json`, `invalid.json`.
- `docs/`: `DECISIONS.md` (D-1 to D-44), `DATA.md`, `METRICS.md`, `DSL.md`
  (generated), `datasets/etf10-20261111-a0f9ff85/` (manifest and report).
- `src/phantom_alpha/cli.py`: `--version`, `data ...`, `baseline`, `dsl ...`.
- Tests: `tests/test_cli.py`, `tests/test_architecture.py`, `tests/metrics/`,
  `tests/data/`, `tests/engine/`, `tests/dsl/`. Reusable test tools:
  `tests/engine/helpers.py` (`rows_that_change`, the look-ahead detector;
  `garbage_after`; `random_targets`) and `tests/dsl/helpers.py`
  (`sampled_strategies`, `dsl_panel`, `reordered`).
- Local only (git-ignored `data/`): the real snapshot and the eight control
  snapshots. Rebuild with `data fetch` and `data make-control`.

## Next

1. **Oriol:** review the frozen language (docs/DSL.md, D-39 to D-44) and give the
   OK, or ask for changes now: after M5 starts producing results, a change to
   the language or the sampler means a new version and re-running everything.
2. **M5, search harness and random search** (PLAN sections 7.3, 7.4, 8.4 and
   milestone M5). Suggested order:
   1. `agents/types.py`: `Proposal` (strategy or raw text, model-call
      accounting), `Feedback` (what a proposer sees of an earlier attempt:
      strategy, status, error messages, research metrics), and the
      `Proposer` Protocol with `propose(history) -> Proposal`.
   2. `agents/evaluator.py`: `ResearchEvaluator`, built from a panel ALREADY
      truncated at `splits.research.end` (use `data.panel.truncate`). It
      validates, computes `canonical_hash`, evaluates with one shared
      `Interpreter`, computes `behaviour_hash(weights, 0, research.end)`,
      backtests with `DEFAULT_COSTS` and scores `splits.research`. A test must
      check that its panel ends at the research boundary.
   3. `agents/log.py`: `AttemptLog`, an append-only JSONL file, flushed after
      every line; fields in PLAN 8.4; statuses `ok`, `invalid_json`,
      `invalid_strategy`, `duplicate_canonical`, `duplicate_behaviour`,
      `eval_error`, `llm_error`. Must be able to resume a run from the file.
   4. `agents/loop.py`: `run_research(proposer, evaluator, n_attempts, log)`:
      the one loop every system goes through. Duplicates are detected by both
      hashes within a run, consume an attempt and are logged with the attempt
      they duplicate.
   5. `agents/random_search.py`: `RandomProposer`, which ignores history and
      calls `sample_strategy(random.Random(seed))`.
   6. CLI: `search random --attempts 50 --seed 0 --dataset demo`.
   7. Tests (PLAN M5 acceptance): same seed gives a byte-identical log;
      duplicates flagged by both hashes with a planted pair; evaluator's panel
      ends at the research boundary; an interrupted run resumes without
      repeating or skipping an attempt.
   Things to respect: wall-clock time goes into the log but must not affect
   anything else (pass a clock in, so tests can fix it); the log of a run on a
   non-demo dataset may contain research metrics only; `agents` may import
   `dsl`, `engine`, `data`, `metrics` and nothing above
   (`tests/test_architecture.py` enforces it).
3. Then M6 (LLM agent, needs `ollama serve`), M7 (protocol), M8 (statistics and
   report), M9 (commands, README, final runs), M10 (review): PLAN section 10.

## Open questions for Oriol

None at the moment.

## Known issues and things to remember

- **CI is green** (read with `gh run list` on 2026-11-11, after Oriol logged
  `gh` in): every push since M0 passed, except the M1 push, where the separate
  `metrics` job was red on purpose (D-27) and the `checks` job passed.
- **ruff 0.17 formats Python code blocks inside Markdown.** Markdown is
  excluded in `pyproject.toml` because it reflowed the interface sketches in
  `PLAN.md`.
- **From Claude Code, `uv` and git writes must run outside the shell sandbox**
  (uv's cache and `.git` are outside what the sandbox may write).
- **GitHub access:** `git push` over HTTPS works through the macOS keychain, and
  `gh` is logged in (account UriPros). Both need to run outside Claude Code's
  shell sandbox.
- **The Ollama server is not a background service.** Start it when needed:
  `ollama serve`. The latency numbers were taken with
  `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1`. Not needed before M6.
- **Thinking mode must stay off** (`think: false`); see D-5.
- **No independent cross-check of the real data, by decision** (Oriol,
  2026-11-11; D-29). It is a documented limitation (docs/DATA.md section 6,
  README). The `data crosscheck` command exists for whoever wants to run it
  from hand-downloaded CSV files; it is tested on hand-made files only.
- **The generator's hashes hold on two platforms.** The demo and control hashes
  were computed on this Mac (arm64) and are regenerated and checked by the
  tests in CI on Linux x86-64, where they pass. This is what D-31 was for.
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
