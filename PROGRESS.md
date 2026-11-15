# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## State when the session of 2026-11-15 was cut off (read this first)

The session ran out of usage in the middle of closing M8. Everything below
this section is the state of 2026-11-13 and is stale where the two disagree.

**Done and committed (1,433 tests pass at 3f269b5; ruff and mypy clean):**

- 7e5e1a6: Oriol's decisions at the M7 stop. Selection rule frozen as
  version 1 (drawdown 40%, turnover 24, exposure 20%, shortlist 5); prompt
  version 2 stays; no random search on real data (D-69 to D-71). The rule
  objects are `ELIGIBILITY_V1` and `SELECTION_V1`.
- fe1f0fc, then cf8a49f: `bench/stats.py`, `timematch.py`, `summary.py`.
  Contract and 84 hand-computed tests first, bodies after; no test changed.
- 51ca431: the time-matched random search through the four stages
  (`[time_matched]`, system `random_long`), and `[control_analysis]`.
- 1f02bc7: `bench/control.py` (true Sharpe, reference) and
  `bench/analysis.py` (every number of the report).
- 3f269b5: `bench/report.py` and `phantom-alpha report <run>`. No package was
  installed: no jinja2, no matplotlib (D-75).

*Verified:* the demo benchmark and its report were run end to end and the
page was looked at in a browser (three faults found and fixed, each with a
test). *Decisions:* D-72 to D-76 in docs/DECISIONS.md.

**Not finished: the planted-bug check of M8.** A script was planting 71 bugs
one at a time when the session ended (`runs/_handover/plant.py`; partial
results beside it). Of the first 47, 44 were caught and 3 were not:

1. the zero tolerance dropped in `stats.sharpe_rows`;
2. the long run cut at the slowest LLM run instead of the median;
3. a cut's selection evaluated from the short random run.

The three missing tests are written and NOT applied:
`runs/_handover/apply_tests.py` (run from the repository root, then run the
tests). Bugs 48 to 71 (analysis, control, report, command) have no recorded
result: run the script again. Then write D-77.

**Warning.** The script changes one file under `src/phantom_alpha/` at a time
and restores it. If `git status` shows a modified file under `src/`, it was
killed mid-way: `git checkout -- src/` is safe, no source change is
uncommitted.

**In the working tree, deliberately not committed:**

- `README.md` (rewritten for M9) and `CLAUDE.md` (command list): both mention
  `phantom-alpha demo`, which does not exist yet.
- `configs/benchmark.toml`: the PROPOSED final configuration, not approved.
- `configs/pilot.toml`, `configs/control_pilot.toml`: a dress rehearsal with
  the real model on development markets. Never run.

**Next, in order:**

1. Finish the planted-bug check as above.
2. The `demo` command: `runs/_handover/apply_demo.py` holds the change
   (simulated clock, so the demo gives the same files twice). It was never
   applied or tested. Add tests and a CI step, then commit README and CLAUDE.md.
3. The pilot: start `ollama serve` (it is not running), then
   `benchmark --config configs/pilot.toml` and `report`. Measure times.
4. Update PLAN 9.2 and 9.3 (the long random run adds hours; see below).
5. **Stop before the final run** and show Oriol the configuration and the
   freeze checklist. He asked for exactly that.

**The proposed final configuration** (`configs/benchmark.toml`): model
`qwen3.5:9b-q4_K_M`, prompt 2, rule 1; systems random, llm, llm_reflect;
seeds 101 to 108; 40 attempts; costs 5 bp (also 0 and 10); parts: the real
dataset `etf10-20261111-a0f9ff85` and the eight control markets; long random
run of 40,000 attempts; control analysis 200 + 200 fresh markets. Expected
research time per seed and part: about 400 s + 673 s + 822 s, so about 4.2
hours per part and 8.5 to 10 hours in all, in two sessions; everything after
the freeze takes minutes. Measured: 40,000 attempts of random search in 822 s
(docs/measurements/random_search_speed_2026-11-13.json, taken while tests
were running, so on the slow side).

**Open questions for Oriol:**

1. The time-matched search uses the same shortlist of 5 (D-72). Agreed?
2. The long run's budget, 40,000, adds about 3.7 hours. Keep it, or smaller?
3. Seeds 101 to 108, never used in development, instead of 0 to 7?
4. The report without jinja2 and matplotlib (D-75)?
5. With a long run the freeze manifest lists 640,000 candidate hashes (about
   43 MB). Accept, or store one hash per long run? It must be decided before
   the final freeze.

## Current state (2026-11-13)

**M0 to M7 are done, except one step of M7 that is Oriol's: freezing the
limits of the selection rule. Work is stopped at the M7 stop point, waiting
for him (below, "For Oriol at the M7 stop"). M8 (statistics and report) is
next. The strategy language and the sampler are frozen at version 1. The
prompt had its one revision and is frozen at version 2 (D-59).**

- `PLAN.md` was approved by Oriol on 2026-11-11 with all section 13 defaults.
- The project is AI-assisted and says so; Oriol owns the design decisions (D-28).
- Oriol approved M0 to M6 and, on 2026-11-12, decided: exactly one revision of
  the prompt (version 2: allowed values stated, restated after an invalid
  attempt, notes limited to evaluated attempts), validated with one
  40-attempt reflecting run on demo data; then M7, **stopping before the
  selection-rule thresholds are frozen**. M10 (the independent review) reports
  problems before changing anything.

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
| Prompt version 2 (D-59) | yes: `allowed_values`, `allowed_values_block`, the restated values in the history, the sentence in the reflection request | 14 more prompt tests, committed before the text (4b278c5, then 40904ff); removing the new block gives back the text with the hash pinned for version 1 | one 40-attempt reflecting run on the 9B model, demo data; log read. The invalid rate did not go down (10 of 40 before, 12 of 40 after) |
| M7 protocol | yes: `bench/` (selection, evaluate, config, datasets, systems, freeze, ledger, protocol), `benchmark` command, `configs/demo.toml`. **Not done: the limits are still provisional** | 135 tests in `tests/bench` and 8 for the command (1,233 in total: 127 metrics, 149 data, 130 engine, 143 DSL, 442 agents, 135 bench, 58 architecture, 49 command line). The selection rule and the period evaluator had contract and hand-computed tests committed before their bodies (5708b93, then ec328c1), no test changed; the rest was written together with its tests | `benchmark --config configs/demo.toml` run end to end (2 parts, 18 runs, 12 s), files read; run again: nothing recomputed. 57 planted bugs: 54 caught, 3 after a test was added for each; two more tests were added before planting (D-68) |
| M8 to M10 | no | | |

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

| **Prompt version 2:** agent + reflection, seed 1 | 40 | 10 | 12 | 18 | 9 | 0.61 | 669 s |

The first four rows are prompt version 1. For scale: random search with 50
attempts reached 1.15 on the same data and the momentum baseline has 0.74.
None of this is a comparison: one seed each, different budgets, and the demo
market has a planted momentum effect. What the model did in these runs is
written up in `docs/FINDINGS.md`.

The demo benchmark (`configs/demo.toml`: mock model, 3 seeds, 20 attempts, the
demo market and three development control markets) runs all four stages and
prints a table of Sharpe ratios by period. Its numbers are plumbing: the mock
model's strategies are draws of the sampler.

No validation or holdout number of the real dataset or of the control datasets
has been computed or seen by anyone. No search of any kind has been run on the
real dataset or on the eight final control realisations: the sampler was
shaped on the synthetic demo data only (D-41), and M5, M6 and M7 were
developed on the demo data and on synthetic markets with other seeds
(development control seeds so far: 4242 to 4245, 7101 to 7103, and the seeds
in the tests). The real model has only ever been run on the demo dataset. The
validation and holdout stages have only ever been run on synthetic data that
is not protected; `results/holdout_ledger.jsonl` does not exist yet.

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
  - `prompts.py`: `PROMPT_VERSION = 2`, `TaskFacts`, `system_prompt`,
    `allowed_values`, `allowed_values_block`, `propose_messages`,
    `reflect_messages`, `history_entries`, `compact_strategy`,
    `clean_model_text`, `parse_reply`.
  - `llm_proposer.py`: `LLMProposer(client, task, seed, reflect, ...)`,
    `call_seed`, system names `llm` and `llm_reflect`.
- `src/phantom_alpha/bench/` (M7; what it does is described in
  `docs/PROTOCOL.md`):
  - `selection.py`: `SelectionRule`, `PROVISIONAL_SELECTION`, `PeriodScore`,
    `shortlist(records, size)`, `select(shortlisted, validation)`.
  - `evaluate.py`: `PeriodEvaluator(panel, rows, costs, rule)` with
    `.strategy(canonical)`, `.baseline(name)`, `.cash()`; refuses a panel that
    does not end with its period. `BASELINES`.
  - `config.py`: `BenchmarkConfig`, `PartConfig`, `load_benchmark_config`.
  - `datasets.py`: `Dataset`, the `Datasets` protocol, `DataSource(root,
    universe, protected_hashes)`: `.load(part, seed_index, upto)` returns the
    data cut at the end of `upto` and says whether it is protected.
  - `systems.py`: `LLMSettings`, `build_proposer`.
  - `freeze.py`: `FrozenRun`, `build_manifest`, `manifest_hash`,
    `write_manifest`, `read_manifest`, `write_atomically`.
  - `ledger.py`: `read_ledger`, `find_entry`, `append_entry`.
  - `protocol.py`: `Benchmark`, `research_stage`, `freeze_stage`,
    `validation_stage`, `holdout_stage`, `protected_datasets`, and the errors
    `StageOrderError`, `ProtectedDataError`, `FreezeMismatchError`.
- `src/phantom_alpha/demo_data/`: the committed demo snapshot
  `demo-g1s20261111-8d3a40ef` (8 assets, 1,500 days).
- `configs/universe.toml`, `configs/control.toml` (8 seeds with their hashes),
  `configs/llm.toml` (the pinned local model and its request settings),
  `configs/demo.toml` (the offline demo benchmark) and
  `configs/control_demo.toml` (its three development control markets).
  `configs/benchmark.toml`, the real benchmark, is M9.
- `examples/`: `momentum.json`, `risk_adjusted_trend.json`, `invalid.json`.
- `docs/`: `DECISIONS.md` (D-1 to D-68), `DATA.md`, `METRICS.md`, `DSL.md`
  (generated), `PROTOCOL.md`, `FINDINGS.md`,
  `datasets/etf10-20261111-a0f9ff85/` (manifest and report).
- `src/phantom_alpha/cli.py`: `--version`, `data ...`, `baseline`, `dsl ...`,
  `search random`, `search llm [--reflect] [--mock]`, `benchmark --config
  <file> [--final] [--stage ...] [--part ...]`. It holds the real clock
  (`SystemClock`), `time.sleep` and the git commit; all are passed down.
- `scripts/llm_latency_from_logs.py`: latency of real runs, read from their logs.
- Tests: `tests/test_cli.py`, `tests/test_architecture.py`, `tests/metrics/`,
  `tests/data/`, `tests/engine/`, `tests/dsl/`, `tests/agents/`, `tests/bench/`,
  `tests/test_cli_benchmark.py`. For the protocol: `tests/bench/helpers.py`
  (`FakeSource`: datasets made by the test, with a list of what each stage
  loaded; `make_bench`, `make_config`, `mock_llm`, `dev_control`,
  `control_toml`, `TEST_RULE`: a rule that is not provisional). Reusable test
  tools: `tests/engine/helpers.py` (`rows_that_change`, the look-ahead
  detector; `garbage_after`; `random_targets`), `tests/dsl/helpers.py`
  (`sampled_strategies`, `dsl_panel`, `reordered`) and `tests/agents/helpers.py`
  (`FakeClock`, `ScriptedProposer`, `InterruptingProposer`, `make_header`,
  `small_evaluator`, planted duplicate pairs; for the LLM agent `ScriptedLLM`,
  `RecordingLLM`, `TASK`, `TICKERS`, `reply_with`). `tests/agents/test_ollama.py`
  shows how the real client is tested without a server (httpx `MockTransport`).
- Local only (git-ignored `data/`): the real snapshot and the eight control
  snapshots. Rebuild with `data fetch` and `data make-control`.

## For Oriol at the M7 stop

Three things need you. Each has a default that is in the code now. Nothing is
frozen until you say so: `benchmark --final` refuses to start (D-67).

### 1. The limits of the selection rule (the reason for this stop)

The rule as it stands, version `1-provisional` (PLAN 8.2, docs/PROTOCOL.md
section 3): eligible = maximum drawdown at most **30%**, turnover at most
**24** a year, exposure at least **20%**, all metrics defined; shortlist = the
**5** eligible strategies with the highest research Sharpe; selected = the
best validation Sharpe among them that is eligible on validation.

*What the limits do,* measured with random search (sampler version 1, 500
attempts, research period only) on the demo market and on four no-alpha
markets with the shape of the real research data (development seeds, not the
final control realisations). Script: `scripts/eligibility_limits.py`; raw
output: `docs/measurements/eligibility_limits_2026-11-13.json`.

| Market | Evaluated | Eligible | Break the drawdown limit | Break the turnover limit | Break the exposure limit | Buy and hold: max drawdown |
|---|---|---|---|---|---|---|
| demo | 440 | 233 | 58 | 181 | 5 | 18.2% |
| no-alpha, seed 4242 | 439 | 99 | 300 | 223 | 5 | 28.1% |
| no-alpha, seed 4243 | 440 | 173 | 150 | 224 | 6 | 12.9% |
| no-alpha, seed 4244 | 440 | 169 | 157 | 225 | 6 | 18.5% |
| no-alpha, seed 4245 | 440 | 160 | 175 | 220 | 6 | 25.7% |

(A strategy can break more than one limit.) How many would be eligible if one
limit were different and the other two stayed:

| Drawdown limit | 20% | 25% | **30%** | 35% | 40% | 50% | none |
|---|---|---|---|---|---|---|---|
| demo | 140 | 193 | 233 | 235 | 248 | 253 | 254 |
| seed 4242 | 5 | 35 | 99 | 139 | 168 | 200 | 211 |
| seed 4243 | 73 | 134 | 173 | 194 | 204 | 210 | 210 |
| seed 4244 | 60 | 123 | 169 | 190 | 204 | 207 | 209 |
| seed 4245 | 18 | 111 | 160 | 189 | 204 | 212 | 214 |

| Turnover limit | 6 | 12 | **24** | 48 | none |
|---|---|---|---|---|---|
| demo | 89 | 153 | 233 | 302 | 377 |
| seed 4242 | 32 | 59 | 99 | 125 | 134 |
| seed 4243 | 36 | 94 | 173 | 238 | 284 |
| seed 4244 | 36 | 96 | 169 | 238 | 277 |
| seed 4245 | 42 | 91 | 160 | 219 | 259 |

The exposure minimum hardly matters: between 0% and 50% it changes the count
by at most 6 on any of the five markets.

*What this says.*

- **Exposure, 20%:** only removes strategies that are almost never invested.
  Nothing argues for another number.
- **Turnover, 24:** removes about half of what random search draws, because
  two thirds of sampled strategies rebalance daily or weekly. It is the same
  on every market, so it is a property of the strategies, not of luck.
- **Drawdown, 30%:** this is the limit that depends on the market. On the
  four no-alpha markets, which differ only by chance, it removes between 150
  and 300 of 440. And one fact about the real research period is already
  known from the `baseline` command (M3; no search involved): **buy and hold
  had a maximum drawdown of 37.1% there**, the 2008 crisis, so under a 30%
  limit the passive portfolio itself is not eligible on real research data.
  The 12-1 momentum baseline had 22.7% and is.

*The choice, as I see it.*

- **(a) Keep 30 / 24 / 20 / 5.** The numbers were written down before any
  data existed and were never adjusted: the simplest story to defend. The
  cost: on the real data "eligible" then means "got through 2008 with less
  than 30% lost", which a long-only strategy can only do by having been out
  of equities at that time. Fewer strategies are eligible, more runs may
  select nothing, and part of what is compared becomes whether a system
  satisfies a tight constraint.
- **(b) Raise the drawdown limit to 40%, keep the rest.** Reason that uses
  research-period information only (PLAN 8.2 allows exactly that): a limit
  the passive baseline fails does not separate reckless strategies from
  acceptable ones. 40% is the next round number above 37.1%.
- Not offered: a limit defined relative to buy and hold. That would be a
  change of the rule's definition, not of a number.

**My recommendation: (b), held loosely.** Either is defensible if the reason
is written down, and it goes into the decision entry of the freeze either
way. What I would not do is decide it from more searching on real data. If you want
evidence from the real research period before deciding (how many of 500
random strategies are eligible at 30% and at 40%), that is allowed by PLAN
8.2 and takes 15 seconds, but it would be the first search ever run on the
real dataset, so it is your call and I have not done it.

*Also frozen with the rule (PLAN 8.6):* 200 control realisations for the
random-search reference and 200 fresh paths for a strategy's true Sharpe.
Generating one market of the real shape takes 0.08 s, so both cost minutes.
Default: keep 200 and 200.

*What "freezing" will be, once you decide* (one commit): the rule's version
becomes `1` in `agents/eligibility.py` and `bench/selection.py` with the
numbers you choose; `configs/demo.toml` and the tests name the new version;
PLAN 8.2 and docs/PROTOCOL.md lose the word provisional; a decision entry.

### 2. Prompt version 2 did not lower the invalid rate

You asked for one revision and one validation run, with the invalid rate
before and after. It is in `docs/FINDINGS.md` section 2 and D-59:

| Reflecting agent, 40 attempts, seed 1, demo data | version 1 | version 2 |
|---|---|---|
| invalid strategy | 10 (25%) | 12 (30%) |
| of which a constant above 2 | 10 | 0 |
| of which only a `signal`, no `portfolio` or `rebalance` | 0 | 7 |
| of which a constant between two steps of the grid | 0 | 5 |
| duplicates | 4 | 18 |
| evaluated / eligible | 26 / 24 | 10 / 9 |
| best eligible research Sharpe | 0.75 | 0.61 |

The mistake the revision aimed at did not occur again; two others appeared
and the agent repeated itself much more. One seed per version cannot tell the
prompt's effect from chance. **Default, in the code: version 2 stays and is
frozen**, because the rule was "one revision, then freeze" and its reason was
fairness of the specification, not a number. I did not tune further. If you
would rather freeze version 1, say so: it is one constant and three hashes.

### 3. Smaller decisions made on the way (defaults in the code, D-60 to D-66)

- *One configuration, parts, one freeze.* The real run and the control run
  are two parts of `configs/benchmark.toml` (M9), run with `--part`, frozen
  together. PLAN's second file `configs/control.toml` for the control *run*
  does not exist; that name is still the list of final control realisations.
- *The ledger.* A final run writes to `results/holdout_ledger.jsonl`
  (committed). Exploratory runs on synthetic data keep a ledger in their own
  directory, so the demo and CI do not fill the committed one.
- *Control markets are generated and hash-checked when needed,* not read from
  `data/snapshots/`. The final control run therefore needs no
  `data make-control` first.
- *The time-matched random search (PLAN 7.4) is not built.* It needs a longer
  random-search run that is part of the freeze. See "Next".

## Next

1. **Oriol:** decide the limits (section 1 above) and confirm or overrule
   prompt version 2 (section 2).
2. **Freeze the selection rule** as described at the end of section 1. Then
   `benchmark --final` is possible, and must not be used before M9.
3. **M8, statistics and report** (PLAN section 8.5, 8.6 and milestone M8).
   What M7 leaves for it:
   - `validation.json`: per part, seed and system the shortlist, the selected
     attempt, and for every evaluated strategy its research and validation
     metrics (the rank correlation of 8.5 is computed from these).
   - `holdout.json`: per part, seed, baseline and system the metrics on all
     three periods at each cost level, and `holdout_returns`, the daily
     holdout returns at the benchmark's cost. The block bootstrap and the
     paired bootstrap work on those lists; nothing in M8 should load a panel
     of protected data. A run that selected nothing has returns of zero and
     `selected: null`.
   - Best-so-far curves per attempt and per second come from the attempt logs
     (`metrics`, `eligible`, `timing.elapsed_s`).
   - The control section needs things M7 does not produce: a strategy's true
     Sharpe over 200 fresh paths (`generate_panel(no_alpha_params(...), seed)`
     with seeds that are neither final nor development ones) and the
     200-realisation random-search reference. Both hold only synthetic data
     made for the purpose; decide where their seeds are written down so that
     they are part of the freeze.
   - **The time-matched random search** (PLAN 7.4, secondary analysis): add a
     system with its own, larger budget to the configuration (so that its log
     is frozen with the rest) and cut it at the LLM runs' median `elapsed_s`
     in the analysis. Decide with Oriol whether its selection uses the same
     shortlist rule. It must exist before the final freeze, because nothing
     can be added afterwards.
   - New dependencies, on the approved list: jinja2 and matplotlib. Ask before
     installing (CLAUDE.md).
4. Then M9 (commands, README, final runs), M10 (review): PLAN section 10.

## Open questions for Oriol

1. The limits of the selection rule: keep 30 / 24 / 20 / 5, or raise the
   drawdown limit to 40%? (Section 1 above.)
2. Prompt version 2 stays frozen although its validation run was no better?
   (Section 2 above.)
3. Do you want the random-search evidence on the real research period before
   deciding question 1? It would be the first search run on real data.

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
- **In the demo, the two LLM systems select the same strategies.** With the
  mock model `llm` and `llm_reflect` get identical strategy replies, because
  the mock's reply depends on the call's seed and the seed of the proposing
  call is the same in both variants (D-57). It is a property of the mock, not
  of the protocol (the logs differ: the reflecting runs have twice the calls).
  For the M9 demo and its report it would read better if the mock's reply also
  depended on the prompt; that is a change of `mock_llm.py` (new
  `MOCK_VERSION`) and has not been made.
- **Prompt version 2 is about 820 characters longer per call, plus about 140
  per invalid attempt in the history.** In the validation run the largest
  prompt was 5,638 tokens of 8,192, below version 1's 6,069, because fewer
  strategies were evaluated. A run with many evaluated strategies and many
  invalid ones gets closer to the limit than before; the oldest attempts are
  then left out and the prompt says so (D-56). Latency was unchanged (669 s
  against 673 s for 40 reflecting attempts), so the budget of PLAN 9.2 stands.
- **A crash between the ledger line and `holdout.json`** leaves a freeze with
  a line and no result. The holdout is then refused, by design (D-63). The way
  out is a decision by a person, recorded; the code offers none.
- **`results/` does not exist yet.** The first final run creates
  `results/holdout_ledger.jsonl`; it is to be committed by hand with the final
  results (PLAN section 4).
- **The local runs of the two prompt versions** are
  `runs/exploratory/llm_reflect-demo-s1-n40/` (version 1) and
  `llm_reflect-demo-s1-n40-p2/` (version 2). They are not in git; what they
  showed is in `docs/FINDINGS.md`.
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
