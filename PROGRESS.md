# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-12)

**M0 to M5 are done. M6 (the LLM agent) is next. The strategy language and the
sampler are frozen at version 1.**

- `PLAN.md` was approved by Oriol on 2026-11-11 with all section 13 defaults.
- The project is AI-assisted and says so; Oriol owns the design decisions (D-28).
- Oriol approved M0 to M4 on 2026-11-12 and asked for M5, M6 and M7, with two
  stop points: **after M6** (show a sample of the real 9B attempt log and the
  re-measured latency) and **after M7** (show the selection-rule thresholds
  before they are frozen). M10 (the independent review) reports problems
  before changing anything.

## Milestones

| Milestone | Implemented | Tested | Verified |
|---|---|---|---|
| Setup: tools, models, latency measurement | yes | no automated test (one-off script) | versions printed, raw latency output committed |
| M0 scaffold and tooling | yes | yes | locally and in CI (Linux x86-64) |
| M1 metrics | yes: eight metrics, `docs/METRICS.md` | 127 tests | tests checked against 22 wrong variants (D-26) |
| M2 data | yes | 149 tests | `data` commands run on the real machine and inspected. No independent cross-check, by decision (D-29) |
| M3 engine | yes | 130 tests, incl. the five look-ahead tests and the hand-computed example to 1e-12 | `baseline` run on demo and on real research data; ten planted bugs all caught (D-36) |
| M4 DSL | yes: spec tables, validator, canonical form and hash, interpreter, behaviour hash, sampler, generated reference, `dsl` commands | 143 DSL tests (610 in total: 127 metrics, 149 data, 130 engine, 143 DSL, 40 architecture, 21 command line), incl. 10,000 sampled strategies, look-ahead, asset reordering | `dsl check` run on the three example files; twenty planted bugs all caught after one test was added (D-44) |
| M5 search harness | yes: types, eligibility rule, research evaluator, attempt log, loop, random search, `search random` | 191 loop tests + 11 command-line tests (830 in total: 127 metrics, 149 data, 130 engine, 143 DSL, 191 agents, 58 architecture, 32 command line). Tests were committed before the bodies (5770fec, then d5ddac4) and none was changed | `search random` run on the demo dataset, log inspected; killed and resumed; 45 planted bugs all caught (D-50) |
| M6 to M10 | no | | |

Numbers produced so far (5 bp costs), for orientation only:

| Dataset, period | Strategy | Sharpe | CAGR | Max drawdown |
|---|---|---|---|---|
| Real, research 2006-02-02 to 2016-12-30 | buy and hold | 0.52 | 6.1% | 37.1% |
| Real, research | momentum 12-1, top 3 | 0.55 | 7.6% | 22.7% |
| Demo, research | buy and hold | 0.29 | 2.9% | 18.2% |
| Demo, research | momentum 12-1, top 3 | 0.74 | 10.9% | 22.3% |

Random search on the demo dataset, 50 attempts, seed 0 (research period only;
the best of 50 tries, so biased upwards by construction): 49 evaluated, 1
behaviour duplicate, 26 of the 49 eligible; highest eligible research Sharpe
1.15, against 0.74 for the momentum baseline. On a no-alpha market of the
real research shape (development seed 4242, not a final control realisation)
500 attempts gave 439 evaluated, 61 duplicates and only 99 eligible: the
provisional limits remove most random strategies there. That number is input
for the threshold discussion at the M7 stop, not a result.

No validation or holdout number of the real dataset or of the control datasets
has been computed or seen by anyone. No search of any kind has been run on the
real dataset or on the eight final control realisations: the sampler was
shaped on the synthetic demo data only (D-41), and M5 was developed on the demo
data and on synthetic markets with other seeds.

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
- `src/phantom_alpha/agents/` (M5):
  - `types.py`: the seven statuses; `Proposal` (a candidate, or `failure` =
    `invalid_json` / `llm_error` with messages; `notes`; `calls`), `ModelCall`,
    `Feedback` (what a proposer is told: research numbers only), the
    `Proposer` and `Clock` protocols.
  - `eligibility.py`: `EligibilityRule`, `PROVISIONAL_RULE` (30% drawdown,
    turnover 24, exposure 20%), `ineligible_reasons(score, rule)`.
  - `evaluator.py`: `ResearchEvaluator(panel, research, costs, rule)`, which
    refuses a panel that does not end at `research.end`;
    `.evaluate(candidate, seen) -> Evaluation`; `SeenStrategies`.
  - `log.py`: `RunHeader`, `AttemptRecord`, `Timing`, `open_log(path, header,
    clock)`, `read_log(path)`, `without_timing`, `LogMismatchError`,
    `LogCorruptError`. Format: docstring of the module and D-46, D-47, D-50.
  - `loop.py`: `run_research(proposer, evaluator, log, clock)`, `feedback_from`.
  - `random_search.py`: `RandomProposer(seed)`, `random_settings()`.
- `src/phantom_alpha/demo_data/`: the committed demo snapshot
  `demo-g1s20261111-8d3a40ef` (8 assets, 1,500 days).
- `configs/universe.toml`, `configs/control.toml` (8 seeds with their hashes).
- `examples/`: `momentum.json`, `risk_adjusted_trend.json`, `invalid.json`.
- `docs/`: `DECISIONS.md` (D-1 to D-50), `DATA.md`, `METRICS.md`, `DSL.md`
  (generated), `datasets/etf10-20261111-a0f9ff85/` (manifest and report).
- `src/phantom_alpha/cli.py`: `--version`, `data ...`, `baseline`, `dsl ...`,
  `search random`. It holds the real clock (`SystemClock`) and reads the git
  commit; both are passed down.
- Tests: `tests/test_cli.py`, `tests/test_architecture.py`, `tests/metrics/`,
  `tests/data/`, `tests/engine/`, `tests/dsl/`, `tests/agents/`. Reusable test
  tools: `tests/engine/helpers.py` (`rows_that_change`, the look-ahead
  detector; `garbage_after`; `random_targets`), `tests/dsl/helpers.py`
  (`sampled_strategies`, `dsl_panel`, `reordered`) and `tests/agents/helpers.py`
  (`FakeClock`, `ScriptedProposer`, `InterruptingProposer`, `make_header`,
  `small_evaluator`, planted duplicate pairs).
- Local only (git-ignored `data/`): the real snapshot and the eight control
  snapshots. Rebuild with `data fetch` and `data make-control`.

## Next

1. **M6, the LLM agent** (PLAN sections 7.3 to 7.5, 9 and milestone M6). It
   plugs into what M5 built: an `LLMProposer` is one more `Proposer`; the loop,
   the evaluator and the log do not change. Planned pieces, all in
   `src/phantom_alpha/agents/`:
   1. `llm.py`: `Message`, `LLMResponse`, the `LLMClient` protocol, and two
      kinds of failure. `LLMError`: this call gave nothing usable after its
      retries (timeout, cut-off or empty reply); the proposer turns it into
      `Proposal(failure=LLM_ERROR)` and the attempt is consumed (D-14).
      `LLMUnavailableError`: the server cannot be reached or the model is not
      installed; it is not caught, so the run stops instead of burning its
      budget, and resumes later.
   2. `llm_config.py`: loader for `configs/llm.toml`. Must reject any host
      that is not a loopback address and any `cloud` model or unpinned tag
      (CLAUDE.md rule 1; tests with planted hosts and model names).
   3. `ollama.py`: `OllamaClient` over httpx (to be added to the dependencies;
      it is on the approved list): `think: false`, `num_ctx`, timeout, retries
      with backoff (the sleep function is passed in from `cli.py`), no proxy
      from the environment, refuses a prompt that would not fit the context.
      Records model digest and Ollama version for the run header.
   4. `mock_llm.py`: `MockLLM`, deterministic, a pure function of the prompt
      and the seed, able to produce invalid JSON, invalid strategies,
      duplicates and failures, for the tests and for the offline demo.
   5. `guard.py`: raises if an outgoing prompt holds a ticker of the universe,
      an asset name of the panel, a four-digit year or a month name. Text
      written by the model (its notes, its invalid replies) is cleaned of
      those before it is fed back, so the guard only ever fires on our own
      text.
   6. `prompts.py` (a `PROMPT_VERSION`): the system prompt (task, timing and
      cost rules, eligibility limits from the rule object, `spec_text()`, the
      reply format) and the per-attempt message built from `Feedback` objects
      only. The system prompt text is stored once, in the run header.
   7. `llm_proposer.py`: `LLMProposer(client, ..., reflect: bool)`. No memory
      of its own (D-48): the reflection of attempt k travels as
      `Proposal.notes` through the log. One call per attempt without
      reflection; with it, a reflect call then a propose call from attempt 2.
      The model's seed for each call is derived from the run seed, the attempt
      number and the call index.
   8. Command line: `search llm --attempts N --seed S --dataset D [--reflect]
      [--mock]`.
   9. Acceptance (PLAN M6): the loop runs offline with the mock (invalid JSON,
      invalid strategy, duplicate, timeout, retry); the guard rejects planted
      tickers and dates; the config loader rejects non-loopback hosts and cloud
      models; 5 real attempts per variant on the 9B model, log read by hand;
      latency re-measured with the real prompts and PLAN section 9 updated.
   Same method as M5: contract and tests committed before the bodies.
   The real model runs use the demo dataset. **Stop after M6** and show Oriol a
   sample of the real attempt log and the re-measured latency.
2. **M7, the protocol** (PLAN section 8 and milestone M7), then **stop** and
   show Oriol the selection-rule thresholds before they are frozen. Input
   already available for that discussion: on a no-alpha market of the real
   research shape, 99 of 439 random strategies were eligible under the
   provisional limits (see the numbers above).
3. Then M8 (statistics and report), M9 (commands, README, final runs), M10
   (review): PLAN section 10.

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
