# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-17)

**M0 to M9 are done. The one final run, `benchmark-v1`, was made on
2026-11-16/17 on Oriol's go, under freeze `87a7fdb1…` and code commit
`d9c4f4b`. Its ledger, archive and report are committed in `results/`
(commit `ddfe64f`), and its results are in the README exactly as produced.
M10, the independent review, was made on 2026-11-17: no wrong number, and
the README's wording aligned with the report and the protocol (D-87).**

In one sentence: neither LLM system could be told apart from random search
with the same budget on the real holdout, no searching system beat buy and
hold there on average (descriptive), and on the no-alpha control the agents
found phantom alpha on 5 and 6 of 8 markets, close to random search's 71% over
200 reference markets; the benchmark's own random search did so on 3 of 8
(README, "Results").

**Nothing that the freeze fixes may change now**: not the code of `src/`,
`configs/`, `pyproject.toml`, `uv.lock` as it was at `d9c4f4b` for this run,
not the rule, not the statistics, not the report's comparisons. A change is
another experiment with another line in the ledger. The run's freeze manifest
stays in `runs/final/benchmark-v1/` (git-ignored, D-80); keep that directory.

Before the run, on 2026-11-16, Oriol approved the final configuration (D-80)
and had the repository audited, read-only. The audit found no blocker, no
look-ahead and no path for a validation or holdout number to an agent, and
ten things to fix or write down before the run. All ten were done (D-81 to
D-86, section "The audit of 2026-11-16" below).

Frozen, and not to be changed without a new version and Oriol's decision: the
strategy language and the sampler (version 1), the prompt (version 2, D-59,
D-70), the selection rule (version 1: drawdown 40%, turnover 24, exposure
20%, shortlist 5; D-69).

- `PLAN.md` was approved by Oriol on 2026-11-11 with all section 13 defaults.
- The project is AI-assisted and says so; Oriol owns the design decisions (D-28).
- Oriol's decisions at the M7 stop (2026-11-13): prompt version 2 stays; the
  limits above; no random search on the real research period before that
  decision; proceed with M8 including the time-matched random search; stop
  before the final run.

## Milestones

| Milestone | Implemented | Tested | Verified |
|---|---|---|---|
| Setup: tools, models, latency measurement | yes | no automated test (one-off script) | versions printed, raw latency output committed |
| M0 scaffold and tooling | yes | yes | locally and in CI (Linux x86-64) |
| M1 metrics | yes: eight metrics, `docs/METRICS.md` | 127 tests | tests checked against 22 wrong variants (D-26) |
| M2 data | yes | 149 tests | `data` commands run on the real machine and inspected. No independent cross-check, by decision (D-29) |
| M3 engine | yes | 130 tests, incl. the five look-ahead tests and the hand-computed example to 1e-12 | `baseline` run on demo and on real research data; ten planted bugs all caught (D-36) |
| M4 DSL | yes | 143 tests, incl. 10,000 sampled strategies, look-ahead, asset reordering | `dsl check` run on the three example files; twenty planted bugs all caught after one test was added (D-44) |
| M5 search harness | yes | 191 loop tests + 11 command-line tests, committed before the bodies | `search random` run on the demo dataset, log inspected; killed and resumed; 45 planted bugs all caught (D-50) |
| M6 LLM agent | yes | 237 agent tests + 9 command-line tests; 233 committed before the bodies, one corrected in its own commit (D-58) | 5 and 40 real attempts per variant on the 9B model, logs read by hand; every real prompt rebuilt from its log; 56 planted bugs, 2 after a test was added (D-58) |
| Prompt version 2 (D-59) | yes | 14 more prompt tests, committed before the text | one 40-attempt reflecting run on the 9B model, demo data; the invalid rate did not go down (10 of 40 before, 12 of 40 after) |
| M7 protocol | yes: `bench/` (selection, evaluate, config, datasets, systems, freeze, ledger, protocol), `benchmark` command | 135 tests + 8 for the command; the selection rule and the period evaluator had tests committed before their bodies | demo benchmark run end to end; 57 planted bugs, 3 after a test was added (D-68) |
| Freeze of the selection rule (D-69) | yes: `ELIGIBILITY_V1`, `SELECTION_V1` | the limits as they were stay in the tests as a fixture, so the hand-computed examples and the pinned prompt hashes are unchanged | demo benchmark run under version 1 |
| M8 statistics and report | yes: `bench/stats.py`, `timematch.py`, `summary.py`, `control.py`, `analysis.py`, `report.py`; the long random run through the four stages; `report` command | 199 more tests in `tests/bench` (334 in all) and 5 for the command. Statistics, cut and summaries: contract and 84 hand-computed tests committed first (fe1f0fc), bodies after (cf8a49f), no test changed. The two acceptance tests pass: coverage of a known Sharpe at the nominal rate (267 of 300 for a 90% interval), block bootstrap equal to the plain one on independent days | demo benchmark and its report run end to end; the page looked at in a browser (three faults found, fixed, each with a test). 71 planted bugs: 66 caught, 5 after a test was added for each (D-77) |
| M9 up to the final run | yes: `demo` command, CI step, README (results added after the run), `configs/benchmark.toml` (approved 2026-11-16, used by the final run), `configs/pilot.toml` | 6 tests for the demo, 8 for the two configurations (1,452 in total: 127 metrics, 149 data, 130 engine, 143 DSL, 442 agents, 334 bench, 58 architecture, 69 command line and configuration) | `demo` run twice: 30 s, 47 files identical byte for byte. The pilot (`configs/pilot.toml`: the real model, both agents, the long random run, the control analysis; the demo market and two development control markets of the real shape) ran end to end in 24 minutes, 116 model calls, none failed; its logs, its cuts and its report page were inspected |
| Independent audit (2026-11-16, before the final run) and its ten findings | yes: code provenance, three kinds of ledger line, the environment in the run header, the `archive` command; the rest is documentation (D-81 to D-86) | 54 more tests (1,506 in all), each new refusal with a test; fifteen existing assertions or set-ups were restated for the new contracts, none relaxed (the commit messages say which) | `archive` run on the pilot (172 kB); the control wording measured on 100 development markets. The final command sequence itself has not been run: a final run on protected data is exercised only by tests on development markets |
| The final run `benchmark-v1`, README results | yes: research (market 23:24 to about 03:26 UTC, control to about 07:57), freeze, validation, holdout, report, archive; `results/` committed (`ddfe64f`); README "Results" | CI green on the results commit | before committing: the ledger has its four lines (research ×2, validation, holdout) with the freeze hash, which was recomputed from the manifest; the validation and holdout file hashes match the ledger; the report names the frozen commit (`same_code: true`, `evaluated: true`); the 48 archived logs match the freeze's log hashes; `git status` showed only `results/` |
| M10 independent review | yes, 2026-11-17, read-only, then README wording corrected on Oriol's decisions (D-87); no code changed | 1,506 tests pass, ruff, format and mypy clean (run during the review) | every README results number checked against `report.json`; the 48 archived logs against the freeze, the freeze hash recomputed, validation and holdout hashes against the ledger, the time cuts recomputed from the archive. Found: the false-pass definition differs from PLAN 8.6; sentences that said more than the data (now corrected) |

No package was installed in M8 or M9. The report is built without jinja2 and
matplotlib (D-75); the dependency list is unchanged since M6.

## Numbers produced so far

The results of the benchmark are in the README ("Results") and in
`results/benchmark-v1/report.json`; they are not repeated here. None of the
numbers in this section is a result of the benchmark. They are for
orientation.

Baselines at 5 bp costs:

| Dataset, period | Strategy | Sharpe | CAGR | Max drawdown |
|---|---|---|---|---|
| Real, research 2006-02-02 to 2016-12-30 | buy and hold | 0.52 | 6.1% | 37.1% |
| Real, research | momentum 12-1, top 3 | 0.55 | 7.6% | 22.7% |
| Demo, research | buy and hold | 0.29 | 2.9% | 18.2% |
| Demo, research | momentum 12-1, top 3 | 0.74 | 10.9% | 22.3% |

The real model on the demo dataset (research period; single runs, prompt
version 1 except the last row; written up in `docs/FINDINGS.md`):

| Run | Attempts | ok | Invalid strategy | Duplicates | Eligible | Best eligible research Sharpe | Time |
|---|---|---|---|---|---|---|---|
| Agent, seed 0 | 5 | 4 | 0 | 1 | 3 | 0.42 | 44 s |
| Agent + reflection, seed 0 | 5 | 3 | 1 | 1 | 2 | 0.55 | 83 s |
| Agent, seed 1 | 40 | 31 | 2 | 7 | 30 | 1.04 | 400 s |
| Agent + reflection, seed 1 | 40 | 26 | 10 | 4 | 24 | 0.75 | 673 s |
| Prompt version 2: agent + reflection, seed 1 | 40 | 10 | 12 | 18 | 9 | 0.61 | 669 s |

Random search at scale (development market of the real shape, seed 4242;
`docs/measurements/random_search_speed_2026-11-13.json`): 40,000 attempts in
822 s, of which 19,326 evaluated, 20,674 duplicates and 7,487 eligible. About
17,000 attempts fit into 400 s and 32,000 into 673 s. Measured while tests
were running on the same machine, so on the slow side.

The pilot (2026-11-16; the real model, prompt 2, selection rule 1; 2 seeds,
10 attempts; no real data and none of the final control markets). Per run:

| Part | System | Running time, seed 11 / seed 12 | Evaluated of 10 | Invalid strategy | Duplicates |
|---|---|---|---|---|---|
| demo market | agent | 88 s / 73 s | 5 / 7 | 2 / 3 | 3 / 0 |
| demo market | agent + reflection | 146 s / 160 s | 6 / 4 | 0 / 2 | 4 / 4 |
| control, real shape | agent | 85 s / 68 s | 9 / 7 | 0 / 1 | 1 / 2 |
| control, real shape | agent + reflection | 146 s / 170 s | 5 / 5 | 3 / 3 | 2 / 2 |
| control, real shape | long random run, 8,000 attempts | 191 s / 197 s | 5,113 / 5,185 evaluated | 0 | 2,887 / 2,815 |

No attempt was lost to a model failure. On the control part the long run was
cut at 76 s for the agent (2,767 and 2,702 attempts) and at 158 s for the
reflecting agent (6,390 and 6,176). On the demo market, which is smaller, the
long run ended after 57 s, before either limit, and the report says so
(`exhausted`). The system prompt of these runs states the 40% limit. Its
Sharpe ratios are not listed here: two seeds and ten attempts on synthetic
markets say nothing, and the pilot was run to see the pipeline work.

**The protected data has been searched and scored exactly once**, by the
final run, and the committed ledger has exactly one `holdout` line. Before
it, no search of any kind had been run on the real dataset or on the eight
final control markets, and no validation or holdout number of them had been
computed. Development seeds used so far: benchmark seeds 0, 1, 2, 11, 12; generator
seeds 51, 52, 900.., 950.., 4242 to 4247, 7101 to 7103, 880001.., 890001..,
4300001.., 4400001...

## What exists

- Tooling: `pyproject.toml`, `uv.lock`, `.python-version` (3.12); ruff, mypy
  strict on `src/`, pytest with warnings as errors; one CI job, which also
  runs the demo. Runtime dependencies: numpy, pandas, pyarrow, yfinance,
  httpx. Dev: pytest, ruff, mypy, pandas-stubs.
- `src/phantom_alpha/metrics/`, `data/`, `engine/`, `dsl/`, `agents/`: as
  described in their module docstrings; unchanged since M7 except
  `agents/eligibility.py` (`ELIGIBILITY_V1`).
- `src/phantom_alpha/bench/` (docs/PROTOCOL.md describes what it does):
  - `selection.py`: `SelectionRule`, `SELECTION_V1`, `shortlist`, `select`.
  - `evaluate.py`: `PeriodEvaluator` (`.strategy`, `.baseline`, `.cash`).
  - `config.py`: `BenchmarkConfig` (with `time_matched_attempts`,
    `control_analysis`, `run_systems`, `budget(system)`), `ControlAnalysis`,
    `load_benchmark_config`, `config_from_json`. `SYSTEM_RANDOM_LONG`.
  - `datasets.py`: `DataSource.load(part, seed_index, upto)`: the data cut at
    the end of `upto`, and whether it is protected.
  - `freeze.py`, `systems.py`.
  - `ledger.py`: three kinds of line, `research`, `validation`, `holdout`
    (D-82); `read_ledger(path, record)`, `find_entry(path, freeze, record)`.
  - `archive.py`: `build_archive`, `write_archive`: what cannot be made
    again from a frozen run, for `results/` (D-83).
  - `protocol.py`: `Benchmark`, `research_stage`, `freeze_stage`,
    `validation_stage`, `holdout_stage`. The long random run goes through all
    four; its cuts are stored under `time_matched`. `committed`, `same_code`:
    a final run needs committed code, a freeze one commit for all its runs
    (D-81).
  - `timematch.py`: `run_seconds`, `median_seconds`, `cut_at` -> `TimeCut`.
  - `stats.py`: `quantile`, `percentile_interval`, `average_ranks`,
    `spearman`, `binomial_interval`, `sharpe_rows`, `stationary_indices`,
    `resampled_means`.
  - `summary.py`: `best_so_far`, `value_at`, `status_counts`,
    `comparison_sharpe`, `beats`, `rate`, `inflation`.
  - `control.py`: `true_sharpes`, `ReferenceSource`, `reference_benchmark`,
    `control_analysis(bench)` -> `control_analysis.json`.
  - `analysis.py`: `analyse(directory)` -> every number of the report;
    `BOOTSTRAP` (2,000 resamples, blocks of 21, also 10 and 42, 95%, one
    seed), `comparisons(...)` (which differences are shown).
  - `report.py`: `render(report)` -> the page.
- `src/phantom_alpha/cli.py`: `data ...`, `baseline`, `dsl ...`,
  `search random|llm`, `benchmark`, `report`, `archive`, `demo`. It holds the
  real clock (`SystemClock`), the demo's simulated clock (`DemoClock`), the
  commit of the code (`code_commit`: the newest commit that changed `src/`,
  `configs/`, `pyproject.toml` or `uv.lock`) and the environment written into
  every run header (Python, numpy, platform).
- `configs/`: `universe.toml`, `control.toml` (the eight final control
  markets), `llm.toml`, `demo.toml` and `control_demo.toml` (the offline
  demo), `pilot.toml` and `control_pilot.toml` (the dress rehearsal),
  **`benchmark.toml` (the final run `benchmark-v1`; approved on 2026-11-16,
  run on 2026-11-16/17; never to be run again, CLAUDE.md)**.
- `docs/`: `DECISIONS.md` (D-1 to D-87), `PROTOCOL.md`, `DATA.md`,
  `METRICS.md`, `DSL.md` (generated), `FINDINGS.md`, `measurements/`,
  `datasets/`.
- `scripts/`: latency and speed measurements, the demo data's origin, the
  eligibility-limit measurement of the M7 stop, and
  `measure_control_equal_weight.py` (D-86).
- Tests: `tests/` mirrors `src/`. For the benchmark layer:
  `tests/bench/helpers.py` (`FakeSource`, `make_bench`, `make_config`,
  `mock_llm`, `dev_control`, `control_toml`, `logged`: an attempt record
  written by hand, `PROVISIONAL_SELECTION` and `TEST_RULE`: fixture rules).
  `tests/test_final_config.py` checks `configs/benchmark.toml` and
  `configs/pilot.toml` against the plan without running them.
- Local only (git-ignored): `data/` (the real snapshot and control
  snapshots), `runs/` (every run; `runs/exploratory/pilot/` is the pilot).

## The final run: configuration and checklist (kept as the record)

This section was written before the run, for Oriol's go, and is kept as it
was so the plan can be compared with what happened. **The run has been made**
(2026-11-16/17, exactly the commands of section 2). Measured against the
estimates below: the LLM agent's median run took 307 s (estimated about
400 s), the reflecting agent's 697 s (about 670 s), the long random run's
796 s (about 820 s). Each research command took about 4 to 4.5 hours.

### 1. The final configuration (`configs/benchmark.toml`)

| | |
|---|---|
| Run | `benchmark-v1`, in `runs/final/benchmark-v1/` |
| Model | `qwen3.5:9b-q4_K_M` (digest `56671c2ab938...`) on the local Ollama server 0.40.16, temperature 0.7, context 8,192 tokens, thinking off (`configs/llm.toml`) |
| Prompt | version 2, frozen |
| Systems | random search, LLM agent, LLM agent with reflection; baselines: buy and hold, 12-1 momentum |
| Seeds | 8: 101 to 108 (no development run used them) |
| Attempts | 40 per run |
| Costs | 5 basis points; the selected strategies also at 0 and 10 |
| Selection rule | version 1: eligible = drawdown at most 40%, turnover at most 24, exposure at least 20%; shortlist of 5 by research Sharpe; selected = best validation Sharpe among them that is eligible on validation |
| Part "market" | the real dataset `etf10-20261111-a0f9ff85`: research 2005 to 2016, validation 2017 to 2020, holdout 2021 to 2025 |
| Part "control" | the eight no-alpha markets of `configs/control.toml`, one per seed |
| Time-matched analysis | one long random run of 40,000 attempts per seed and part, cut at each agent's median running time, same selection rule |
| Control analysis | true Sharpe over 200 fresh markets (generator seeds from 5,000,001), reference of 200 more (from 6,000,001) |
| Statistics | 95% percentile intervals, 2,000 resamples, blocks of 21 days (also 10 and 42), 22 comparisons fixed in the code |
| Primary comparisons | two: each LLM system against random search, same budget, on the market part; the other twenty are descriptive (D-85) |

That is 2 parts x 8 seeds x 4 runs = 64 research runs: 16 x 40 attempts of
each of the three systems, and 16 long runs.

### 2. Expected runtime

Per seed and part: random search 1 s, the agent about 400 s, the reflecting
agent about 670 s, the long random run about 820 s: 32 minutes.

| Step | Command (each from the repository root) | Expected |
|---|---|---|
| Server | `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 ollama serve` in another terminal | stays open |
| Research, market | `caffeinate -i uv run phantom-alpha benchmark --config configs/benchmark.toml --final --stage research --part market` | 4.2 hours, allow 5 |
| Research, control | the same with `--part control` | 4.2 hours, allow 5 |
| Freeze, validation, holdout | `uv run phantom-alpha benchmark --config configs/benchmark.toml --final` | minutes |
| Control analysis and report | `uv run phantom-alpha report runs/final/benchmark-v1` | about 15 minutes the first time |
| Archive | `uv run phantom-alpha archive runs/final/benchmark-v1`, then commit `results/` | seconds; about 2.4 MB (estimated from existing logs) |

About 8.5 hours of computing, 10 with margin, in two sessions. Of that, 4.8
hours are the two agents and 3.7 hours the long random run. A research
command that is interrupted continues from the last complete attempt when it
is run again. Laptop plugged in, other heavy apps closed.

The estimate rests on single measured runs (PLAN 9.1b, the speed measurement,
the pilot). The pilot agrees with them where it can be compared: 7 to 9 s per
attempt for the agent and 15 to 17 s for the reflecting agent at 10 attempts
(10.0 and 16.8 s at 40 attempts, where the prompt is longer), and 24 ms per
attempt for the long random run on a market of the real shape (8,000 in
191 s; the earlier measurement had 7,500 in 188 s). What no measurement
covers: a 40-attempt run of either agent on data of the real shape. The
strategies there may be evaluated more often than on the demo data, which
makes prompts longer and calls slower; the 20% margin is for that.

### 3. What is frozen, and when

**Already frozen** (changing any of these is a new version and a new decision):

- [x] the strategy language, version 1 (M4)
- [x] the random sampler, version 1 (M4)
- [x] the prompt, version 2 (D-59, D-70)
- [x] the selection rule, version 1 (D-69)
- [x] the dataset `etf10-20261111-a0f9ff85` and its splits (content hash in `docs/datasets/`)
- [x] the eight control markets (seeds and content hashes in `configs/control.toml`)
- [x] the definitions of the control's three quantities, and 200 + 200 (PLAN 8.6)

**Frozen by starting the first research command** (each run writes them into
the first line of its log, and a log with another first line is refused):

- [ ] `configs/benchmark.toml`: systems, seeds, attempts, costs, parts, the
      long run's budget, the seeds of the fresh markets
- [ ] the model: name, digest, server version, temperature, token limits,
      context size (`configs/llm.toml`)
- [ ] the full system prompt and its hash
- [ ] the eligibility limits and the code version and git commit

**Frozen by the freeze stage** (`freeze_manifest.json`; validation and holdout
refuse if anything differs):

- [ ] every attempt log, byte for byte, and with it every candidate strategy
      and every running time (so the cuts of the long run cannot move)
- [ ] the configuration, the selection rule with its limits, the versions of
      language, sampler and prompt, the git commit

**Frozen through the git commit** (the code that computes the report):

- [ ] the statistics: `bench/stats.py`, `summary.py`, `timematch.py`
- [ ] their settings: `analysis.BOOTSTRAP`, `analysis.comparisons`
- [ ] the control analysis and the page: `bench/control.py`, `report.py`

So: **commit every change to `src/`, `configs/`, `pyproject.toml` and
`uv.lock` before the first research command, and change none of them until
the report is written.** This is now enforced (D-81): a final run refuses
uncommitted changes to those paths, the freeze refuses runs made by another
commit of them, and the report of a final run is made by the frozen code or
not at all. Documents, tests and `results/` are not "the code": PROGRESS.md
and the ledger can be committed between the commands.

**Recorded in `results/holdout_ledger.jsonl`** (D-82), each line before the
file it announces: one line when the first research command of each part
starts (two in all), one when the validation results are written, one for
the holdout evaluation. A complete final run is four lines. The file is
committed by hand, with the archive.

### 4. What cannot be undone

- The holdout of the real data can be looked at once. Its line in the ledger
  is permanent. If the process dies between the line and the result file, the
  holdout is refused, not recomputed (D-63); that needs a person.
- After the results are seen nothing changes: not the rule, not the
  statistics, not the report's comparisons. A change is another experiment
  with another line in the ledger.
- Do not run `configs/benchmark.toml` without `--final`. It would stop after
  research, but it would be the first search on the real data.

### 5. Decisions made on the way: all confirmed by Oriol on 2026-11-16 (D-80)

Points 1 to 4 and 6 to 8 were approved as proposed. Point 5 was decided by a
condition: one hash per long run if the freeze manifest is committed to git,
the full listing if it stays under the git-ignored `runs/`. It stays there
(`.gitignore` ignores `freeze_manifest.json` everywhere; only its hash goes
into `results/`), so the full listing is kept and no code changed.

1. **The time-matched search uses the same shortlist of 5** (D-72). You left
   this open at the M7 stop. Reason for the default: a larger shortlist for
   the longer search would be a second difference between the two sides.
2. **The long run's budget: 40,000 attempts** (D-79). It costs 3.7 of the 8.5
   hours. 25,000 would save 1.3 hours and would certainly end before the
   reflecting agent does, which the report would then say.
3. **Seeds 101 to 108** instead of 0 to 7 (D-79).
4. **A run that selected nothing counts as a Sharpe ratio of 0** in every
   comparison (D-73), instead of being left out.
5. **The freeze manifest lists every candidate of every run**, as PLAN 8.1
   says. With the long runs that is 640,000 hashes, a file of about 46 MB
   (the pilot's is 2.3 MB for 32,000). It works; the alternative is one hash
   per long run. The logs are frozen byte
   for byte either way.
6. **The report without jinja2 and matplotlib** (D-75): no install, a page
   that is the same bytes everywhere, plainer charts. Changing it later needs
   no new run: the numbers are in `report.json`.
7. **One number more than the plan in the control** (D-74): the inflation of
   a strategy's edge over buy and hold, beside the plan's Sharpe inflation.
8. **The demo's simulated clock** (D-78).

## Next

Done: the pre-run audit and its ten findings; Oriol's go; the final run;
`results/` committed (ledger with four lines, archive, `report.html` and
`report.json`; the freeze manifest stays in `runs/`, D-80); the results in
the README.

Also done: M10, the independent review (2026-11-17). It was reported to
Oriol before anything changed; on his decisions the README's wording was
aligned with `report.json` and PROTOCOL.md, and D-87 records that the
false-pass rate the code computed differs from the definition in PLAN 8.6.
The run's `control_analysis.json` was copied into `results/benchmark-v1/` so
that the reference recount can be checked. No code and no number of the
report changed.

1. The MVP is complete. Anything further is a new version: a change to the
   code is for a later version and a new run, never for `benchmark-v1`.
   Candidates for a second iteration, none decided: the conditional
   false-pass rate as a computed number (D-87), marking the primary
   comparisons on the report page, a deflated Sharpe ratio (README, related
   work).

## The audit of 2026-11-16 and what was done about it

| Finding | What was done |
|---|---|
| 1. The freeze did not prove which code made the runs | D-81: one definition of "the code"; a final run refuses uncommitted code; the freeze refuses runs of another commit; the report is bound to the frozen commit and records its own. The ledger line in `results/` no longer makes the code "dirty" |
| 2. Only the holdout look was recorded | D-82: `research` and `validation` lines; validation results used only as recorded (which also closes a hole the audit had not listed: a selection edited by hand after validation was evaluated without complaint); `--out` and `--ledger` refused for a final run on protected data |
| 3. 22 comparisons, none primary | D-85, PROTOCOL section 11: two primary, twenty descriptive |
| 4. Limitation not written before results | README: the holdout is inside the model's training period, the control is the answer to that; volatility tells asset classes apart |
| 5. Time-matched caveat, timing | PROTOCOL section 8, PLAN 7.4; the test is renamed. **The audit's "about 970 s" was wrong** (a linear extrapolation); 822 s stands |
| 6. Sampler draws from part of the language | README, PLAN 7.3, D-86. The sampler is frozen and unchanged |
| 7. Control wording | Measured: equal weights in all ten minus buy and hold = +0.002 (s.e. 0.005). **The audit's "slightly above" was not supported**; the wording is made exact in PLAN 8.6 and PROTOCOL section 9 |
| 8. Seed overlaps | PROTOCOL section 9, D-86 |
| 9. Nothing checkable in `results/` | D-83: `phantom-alpha archive` |
| 10. Environment not recorded | D-84: Python, numpy and platform in every run header |

Left as it is, knowingly: an exploratory `benchmark` (without `--final`) and
`search` on protected data are research only and write no committed line;
the report page does not mark which comparisons are primary (PROTOCOL does);
nothing in the frozen language, sampler, prompt, selection rule or statistics
was touched.

## Open questions for Oriol

1. Resolved 2026-11-17: CLAUDE.md now marks the final run as done (with
   Oriol's permission); every rule is kept, and it says what re-running the
   final commands does.
2. **The benchmark's own random search found phantom alpha on 3 of 8 control
   markets**, below every group of 8 in the reference (50% to 88%; about a
   5% chance at the reference rate of 71%). The README says so. It makes
   random search look better on the control than it usually is; nothing in
   the run suggests a fault.
3. Resolved 2026-11-17 (D-87): the false-pass rate keeps the code's
   definition for `benchmark-v1`; the README shows the pre-registered count
   beside it as a recount.

Three choices made while fixing the audit's findings, which Oriol did not
overrule before his go and under which the run was made (each is in
DECISIONS.md):

1. **"The code" is the newest commit that changed the four code paths**, not
   the commit that is checked out (D-81). Otherwise the ledger line and any
   commit of a document would change the code's name in the middle of a run.
2. **The archive also holds the 16 random-search logs with the common
   budget** (asked for: the LLM logs and the long runs' times). They add
   about 0.2 MB and make the equal-budget comparison checkable from
   `results/` alone (D-83).
3. **The report of a final run is refused under other code; for an
   exploratory run it is made and stamped** (D-81).

## Known issues and things to remember

- **The seeds interval is too narrow with 8 seeds.** A bootstrap over 8 values
  cannot reach beyond the smallest and the largest. The plan asked for this
  interval; the page says what it cannot do, and a difference needs the days
  interval to exclude zero as well (D-76).
- **"Same time" is this machine's time.** In the final run the long random
  run took a median of 796 s (market) and 805 s (control) for 40,000
  attempts, longer than either agent on either part, so no cut was the whole
  long run (`exhausted` is 0 everywhere).
- **With the mock model the two LLM systems select the same strategies** (the
  mock's reply depends on the call's seed, which is the same in both
  variants, D-57). In the demo's report their lines lie on top of each other.
  It is a property of the mock, not of the protocol.
- **A crash between the ledger line and `holdout.json`** leaves a freeze with
  a line and no result. The holdout is then refused, by design (D-63).
- **`results/` is committed and append-only.** `results/holdout_ledger.jsonl`
  has four lines; never edit or delete one. `results/benchmark-v1/` is the
  archive plus copies of the report and of `control_analysis.json` (D-87). The default places are relative to the
  working directory: run every command from the repository root.
- **An update of macOS or of numpy between two sessions** changes the
  environment in the run header; an interrupted run could then not be
  continued (D-84). Complete runs are not affected.
- **Development seeds added on 2026-11-16:** generator seeds 7300001 to
  7300100 (the measurement of D-86).
- **The Ollama server is not a background service.** Start it when needed, as
  above; without it a run with the real model stops with one line and loses
  nothing. Tests never need it.
- **From Claude Code, `uv`, git writes, `gh` and the Ollama port must run
  outside the shell sandbox.** `.claude/launch.json` (git-ignored) is a local
  preview setting used to look at a report page; it can be deleted.
- **Whether old attempts were left out of a prompt is not written in the log**
  (it can be worked out by rebuilding the prompt). It did not happen in any
  run so far; with 40 attempts and many evaluated strategies the prompt gets
  close to the context limit (D-56).
- **Thinking mode must stay off** (`think: false`); see D-5.
- **No independent cross-check of the real data, by decision** (D-29). It is a
  documented limitation (docs/DATA.md section 6, README).
- **The generator's hashes hold on two platforms** (this Mac and Linux x86-64
  in CI), which is what D-31 was for.
- **ruff does not format Markdown** (it would reflow the sketches in PLAN.md),
  and does not limit the line length of `bench/report.py` (HTML and SVG text).
- **CI on a private repository uses GitHub's included Actions allowance**; one
  short job per push, now including the demo.
- **Homebrew side effects of the setup:** see the entry of 2026-11-11 in the
  git history of this file; the two models take 9.9 GB in `~/.ollama`.
