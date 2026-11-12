# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-12)

**M0 to M6 are done. Work is stopped at the M6 stop point, waiting for Oriol:
he reviews a sample of the real attempt log and the re-measured latency
(below, "For Oriol at the M6 stop"). M7 (the protocol) is next. The strategy
language and the sampler are frozen at version 1; the prompt text is version 1
and is frozen with the benchmark in M7.**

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
| M5 search harness | yes: types, eligibility rule, research evaluator, attempt log, loop, random search, `search random` | 191 loop tests + 11 command-line tests. Tests were committed before the bodies (5770fec, then d5ddac4) and none was changed | `search random` run on the demo dataset, log inspected; killed and resumed; 45 planted bugs all caught (D-50) |
| M6 LLM agent | yes: model client interface, config loader, Ollama client, mock model, guard, prompts v1, `LLMProposer` with and without reflection, `search llm` | 237 agent tests + 9 command-line tests (1,076 in total: 127 metrics, 149 data, 130 engine, 143 DSL, 428 agents, 58 architecture, 41 command line). 233 were committed before the bodies (b14a829, then 837bbac); one was wrong and was corrected in its own commit (D-58) | 5 real attempts per variant on the 9B model, both logs read by hand; one 40-attempt run per variant for latency; every real prompt rebuilt from its log with a matching hash; 56 planted bugs: 54 caught, 2 after a test was added for each (D-58) |
| M7 to M10 | no | | |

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

The real model, on the demo dataset only (research period; single runs, not
estimates of anything):

| Run | Attempts | ok | Invalid strategy | Duplicates | Eligible | Best eligible research Sharpe | Time |
|---|---|---|---|---|---|---|---|
| Agent, seed 0 | 5 | 4 | 0 | 1 | 3 | 0.42 | 44 s |
| Agent + reflection, seed 0 | 5 | 3 | 1 | 1 | 2 | 0.55 | 83 s |
| Agent, seed 1 | 40 | 31 | 2 | 7 | 30 | 1.04 | 400 s |
| Agent + reflection, seed 1 | 40 | 26 | 10 | 4 | 24 | 0.75 | 673 s |

For scale: random search with 50 attempts reached 1.15 on the same data and
the momentum baseline has 0.74. None of this is a comparison: one seed each,
different budgets, and the demo market has a planted momentum effect.

No validation or holdout number of the real dataset or of the control datasets
has been computed or seen by anyone. No search of any kind has been run on the
real dataset or on the eight final control realisations: the sampler was
shaped on the synthetic demo data only (D-41), and M5 and M6 were developed on
the demo data and on synthetic markets with other seeds. The real model has
only ever been run on the demo dataset.

## What exists

- Tooling: `pyproject.toml`, `uv.lock`, `.python-version` (3.12); ruff, mypy
  strict on `src/`, pytest with warnings as errors; one CI job.
  Runtime dependencies: numpy, pandas, pyarrow, yfinance, httpx (added in M6).
  Dev: pytest, ruff, mypy, pandas-stubs. Still to add when first used
  (approved list): jinja2 and matplotlib (M8).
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
  - `llm.py` (M6): `Message`, `LLMResponse`, the `LLMClient` protocol
    (`chat`, `settings`, `prompt_limit`), `LLMError` (consumes the attempt),
    `LLMUnavailableError` (stops the run), `prompt_sha256`.
  - `llm_config.py`: `LLMConfig`, `load_llm_config`; refuses any host but the
    loopback address in numbers and any cloud, untagged or `latest` model.
  - `ollama.py`: `OllamaClient(config, clock, sleep, transport=None)`.
  - `mock_llm.py`: `MockLLM(faults)`, `MockFaults`, `DEMO_FAULTS`.
  - `guard.py`: `check_prompt`, `find_leaks`, `redact`.
  - `prompts.py`: `PROMPT_VERSION = 1`, `TaskFacts`, `system_prompt`,
    `propose_messages`, `reflect_messages`, `history_entries`,
    `compact_strategy`, `clean_model_text`, `parse_reply`.
  - `llm_proposer.py`: `LLMProposer(client, task, seed, reflect, ...)`,
    `call_seed`, system names `llm` and `llm_reflect`.
- `src/phantom_alpha/demo_data/`: the committed demo snapshot
  `demo-g1s20261111-8d3a40ef` (8 assets, 1,500 days).
- `configs/universe.toml`, `configs/control.toml` (8 seeds with their hashes),
  `configs/llm.toml` (the pinned local model and its request settings).
- `examples/`: `momentum.json`, `risk_adjusted_trend.json`, `invalid.json`.
- `docs/`: `DECISIONS.md` (D-1 to D-58), `DATA.md`, `METRICS.md`, `DSL.md`
  (generated), `datasets/etf10-20261111-a0f9ff85/` (manifest and report).
- `src/phantom_alpha/cli.py`: `--version`, `data ...`, `baseline`, `dsl ...`,
  `search random`, `search llm [--reflect] [--mock]`. It holds the real clock
  (`SystemClock`), `time.sleep` and the git commit; all are passed down.
- `scripts/llm_latency_from_logs.py`: latency of real runs, read from their logs.
- Tests: `tests/test_cli.py`, `tests/test_architecture.py`, `tests/metrics/`,
  `tests/data/`, `tests/engine/`, `tests/dsl/`, `tests/agents/`. Reusable test
  tools: `tests/engine/helpers.py` (`rows_that_change`, the look-ahead
  detector; `garbage_after`; `random_targets`), `tests/dsl/helpers.py`
  (`sampled_strategies`, `dsl_panel`, `reordered`) and `tests/agents/helpers.py`
  (`FakeClock`, `ScriptedProposer`, `InterruptingProposer`, `make_header`,
  `small_evaluator`, planted duplicate pairs; for the LLM agent `ScriptedLLM`,
  `RecordingLLM`, `TASK`, `TICKERS`, `reply_with`). `tests/agents/test_ollama.py`
  shows how the real client is tested without a server (httpx `MockTransport`).
- Local only (git-ignored `data/`): the real snapshot and the eight control
  snapshots. Rebuild with `data fetch` and `data make-control`.

## For Oriol at the M6 stop

What you asked to see. The files are local (`runs/` is git-ignored):
`runs/exploratory/llm-demo-s0-n5/`, `llm_reflect-demo-s0-n5/`,
`llm-demo-s1-n40/`, `llm_reflect-demo-s1-n40/`, each with one `attempts.jsonl`.

**1. Latency, re-measured with the real prompts** (PLAN section 9.1b; raw data
in `docs/measurements/llm_latency_2026-11-12.json`): 10.0 s per attempt
without reflection, 16.8 s with it, over 40 attempts. Eight seeds of both are
2.4 hours of model time per dataset (2.9 with the 20% margin), so the planned
8 seeds x 40 attempts stands, and the real run plus the control run are about
5 to 6 hours in two sessions.

**2. What the real model did, read by hand in the logs.** Reported as seen; the
prompt was not changed in response to any of it.

- *It writes valid strategies without an example.* 64 of 90 attempts were new
  valid strategies, none was invalid JSON, no call failed or was retried.
- *It repeats itself.* In both 5-attempt runs, attempt 3 was the strategy of
  attempt 1 again, although attempt 1 was in the prompt with its result. In
  the 40-attempt runs 7 and 4 attempts were duplicates.
- *The reflecting agent locked onto a constant outside the language.* From
  attempt 29 it proposed constants of 2.5, 2.8 and 3.0 (the language allows
  -2 to 2) in 10 of the last 12 attempts, each time being told
  "must be a number from -2 to 2 in steps of 0.05". Its notes say "increasing
  the return coefficient to ~2.8 boosts Sharpe", which no result supports:
  those attempts were never evaluated. The reflection kept the wrong plan
  alive across rounds. This is the kind of behaviour the benchmark exists to
  measure; D-14 makes it cost the agent its attempts.
- *It copied its own notes once* (5-attempt run, attempt 5): the reflection
  repeated the previous notes and then the instruction it had been given. In
  the 40-attempt run no reflection did that.
- *One reply had a misplaced brace*, which put `portfolio` and `rebalance`
  outside `strategy`; it was logged as an invalid strategy, not repaired.
- *The guard had nothing to remove*: the model wrote no ticker, year or month
  in 43 reflections.

**3. Decisions that are yours.** Each has a default that is in the code now.

- *The prompt (version 1).* It is in `agents/prompts.py` and, in full, in the
  header line of every LLM log. Default: keep it. A change before the freeze
  in M7 is a new `PROMPT_VERSION`; after the freeze it is a new experiment.
  The obvious candidate, given the constants above 2, would be to state the
  constant range more prominently. I have not done it: tuning the prompt
  until the agent stops making a mistake is a choice about what the benchmark
  measures, not a bug fix.
- *The context window.* At attempt 40 the prompt was 6,104 tokens of 8,192,
  and 16,924 characters against a limit of 19,320 (the limit assumes 2.5
  characters per token; the lowest measured was 2.75). A run with longer
  strategies could reach the limit; the oldest attempts are then left out of
  the prompt and the prompt says so (D-56). Default: keep 8,192 and the 2.5.
  Raising the context costs memory and speed that have not been measured.
- *Metrics shown to the agent.* Six of the eight (not Sortino and Calmar), to
  keep the history short. Default: keep.

## Next

1. **Oriol:** look at the M6 material above and say whether the prompt stays
   at version 1.
2. **M7, the protocol** (PLAN section 8 and milestone M7): multi-seed
   orchestration, freeze manifest, selection rule, validation stage, holdout
   stage and ledger, exploratory/final separation, `benchmark --config
   configs/demo.toml`. Pieces that exist and are meant to be used:
   - `run_research` and the per-run log are the research stage; M7 runs them
     for every (system, seed) into `runs/<kind>/<run_id>/<system>/seed-<i>/`.
     The log header already has `kind` ("exploratory" or "final").
   - `EligibilityRule` (agents/eligibility.py) is the eligibility half of the
     selection rule; the benchmark layer adds the shortlist of 5 by research
     Sharpe and the choice by validation Sharpe (PLAN 8.2), and applies the
     same rule object to the validation period.
   - Validation and holdout need a panel that goes beyond research. Build a
     separate evaluator for those stages in `bench/`; never widen
     `ResearchEvaluator`, which refuses such a panel by design.
   - The time-matched random search (PLAN 7.4) can be a cut of a longer
     random-search log at the LLM runs' median `elapsed_s`.
   - Acceptance tests are listed in PLAN M7. The one that needs care: "no
     validation or holdout number appears in any prompt or in any file the
     research loop reads". Prompts are built from `Feedback` only (a test pins
     its fields), and `tests/agents/helpers.RecordingLLM` records every prompt
     of a run.
   **Stop after M7** and show Oriol the selection-rule thresholds before they
   are frozen. Input already available: on a no-alpha market of the real
   research shape, 99 of 439 random strategies were eligible under the
   provisional limits; on the demo data 26 of 49.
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
  `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 ollama serve` (all latency
  numbers were taken that way). Without it `search llm` stops with one line.
  Tests never need it: the client is tested against a fake transport.
- **Whether old attempts were left out of a prompt is not written in the log.**
  It can be worked out (the prompt is rebuilt from the log and its hash
  compared), but there is no field saying "attempts 1 to j were not shown".
  It did not happen in any run so far. Worth a field before the final runs if
  the context limit is kept as it is.
- **Reading the M6 logs:** `python3 -m json.tool` on one line, or the
  `search llm` command again on a complete run, which prints its summary
  without running anything.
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
