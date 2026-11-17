# CLAUDE.md — working rules for Phantom Alpha

Read this first, then `PROGRESS.md` (current state), then `PLAN.md` (the design
and milestones). `docs/DECISIONS.md` records why each non-obvious choice was made.

## What this project is

A local, reproducible platform where LLM agents do quantitative research against a
leakage-free backtesting engine, plus a benchmark that measures whether they find
real alpha or phantom alpha (overfitting). **It is built to test whether the AI
wins, not to make it win.** A negative result is a valid result and is reported
as it is.

## The owner

Oriol is a 3rd-year AI & Data Science student, strong in C and Java, who reads
Python but has not written it from scratch. This is a portfolio project and he
must be able to defend every design decision in an interview.

The project is AI-assisted and says so. Oriol owns the design decisions, not
every line: Claude may write any code in the repository, and every decision
goes through him or is recorded in `docs/DECISIONS.md` for him to overrule.

- Explain each non-obvious design choice and each Python idiom the first time it
  appears (in a short code comment or in the milestone summary). Relate idioms
  to C/Java where that helps (`Protocol` is a structural interface, a
  `dataclass(frozen=True)` is an immutable record, and so on).
- Prefer plain, explicit code over clever code. No metaclasses, no decorators
  that hide control flow, no deep inheritance.

## Non-negotiable rules

1. **Zero running cost.** No paid APIs, no Anthropic/OpenAI API, no API keys, no
   billed cloud. Free data only. LLM inference only through local Ollama on
   `127.0.0.1`. Ollama `cloud` models are forbidden; the config loader must
   reject them.
2. **Never fake, cherry-pick or hide results.** Report negative results as they are.
3. **Never claim something works without running it.** In every milestone summary
   keep three words apart: *implemented* (code exists), *tested* (automated tests
   pass, output shown), *verified* (run end to end and the result inspected).
4. **Never weaken a test to make it pass.** If a test is wrong, say why and fix
   the test in its own commit.
5. **No mock implementations of critical functionality.** A mock LLM for tests
   and for the offline demo is fine.
6. **Tests and contract before bodies, for anything that produces a reported
   number.** (This rule used to reserve the bodies in `metrics/` for Oriol; he
   lifted that on 2026-11-11, D-28.) What remains of it: the definition and the
   hand-computed tests are written and committed first, the body afterwards,
   and the tests are not edited to fit the body.
7. **The protocol order is fixed:** research, freeze, validation, holdout. No
   validation or holdout number may ever reach an agent prompt. Nothing changes
   after holdout results are seen. Every holdout evaluation is appended to the
   holdout ledger.
8. **Never silently overwrite a dataset snapshot.** A snapshot that an experiment
   has used is immutable; new data means a new dataset version.
9. **Layer 1 rigor and the protocol are never traded for scope.** If time runs
   short, cut from the end of the MVP.
10. **Secrets, data caches, model files and large artifacts never enter git.**
    Check `git status` before every commit.

## Working method

- One milestone at a time, in the order given in `PLAN.md`: implement, run the
  tests, show the output, commit, push, update `PROGRESS.md` (done / next /
  known issues) so a later session with another model can continue.
- **Stop and wait for Oriol's OK after M3 and after M4.** Every other milestone
  continues into the next one without asking. (The stop after M1 was passed on
  2026-11-11.)
- **PROGRESS.md must be good enough to start from cold.** M5 onward may be done
  by another model in a later session. After every milestone it states: what is
  implemented / tested / verified, the exact next step, open questions for
  Oriol, known issues.
- One meaningful commit per logical step, clear message, push after each
  milestone commit. Remote: `https://github.com/UriPros/phantom-alpha` (private).
- When something is ambiguous, choose a sensible default, record it in
  `docs/DECISIONS.md` (why X and not Y, 2-3 lines) and continue.
- Ask before installing anything. Anything that needs a password, a login or a
  GUI installer is done by Oriol.
- At the end of the MVP: an independent review of the whole repository, with
  problems reported before anything is changed.

## Environment

- MacBook Pro, Apple M2 Pro (6 performance + 4 efficiency cores), 16 GB RAM, macOS 27.
- Tools: `uv` (environment and lockfile), `git`, `gh`, `ollama` (Homebrew
  formula; start the server with `ollama serve`).
- Python: the project pins 3.12 through uv. Do not use the system Python
  (3.9.6) or Homebrew's `python3` (3.15) for project code.
- Ollama models, pinned by exact tag: `qwen3.5:9b-q4_K_M` and
  `qwen3.5:4b-q4_K_M`. Their roles and the measured latency are in `PLAN.md`
  section 9. Record the model digest in every experiment's metadata.
- Claude Code's shell sandbox blocks `sysctl`, writes to `.git`, Homebrew and
  the Ollama port. Those commands need to run outside the sandbox.

## Commands

Keep this list in step with what actually works. Working since M0:

```bash
uv sync                      # create .venv from uv.lock
uv run pytest -q             # tests
uv run ruff check .          # lint
uv run ruff format --check . # formatting (`uv run ruff format .` to apply)
uv run mypy                  # static types
uv run phantom-alpha --version
uv run phantom-alpha data fetch                 # download the universe into data/snapshots/
uv run phantom-alpha data verify <version|demo> # re-check a snapshot's hashes
uv run phantom-alpha data list
uv run phantom-alpha data make-control          # regenerate the no-alpha control datasets
uv run phantom-alpha data crosscheck <version> --csv-dir <dir>   # against hand-downloaded CSVs
uv run phantom-alpha data diff <version> <version>
uv run python scripts/make_demo_data.py         # how the bundled demo file was made
uv run phantom-alpha baseline --dataset demo    # both baselines, all three periods
uv run phantom-alpha baseline --dataset <version>   # research period only (D-38)
uv run phantom-alpha dsl check examples/momentum.json            # validate, canonical form, hash
uv run phantom-alpha dsl check <file> --dataset demo             # also backtest it
uv run phantom-alpha dsl spec                   # the language as the agents will see it
uv run phantom-alpha dsl reference > docs/DSL.md                 # regenerate the reference
uv run phantom-alpha search random --attempts 50 --seed 0 --dataset demo   # random search, research only
uv run phantom-alpha search llm --mock --attempts 20 --dataset demo        # LLM agent on the mock model, offline
uv run phantom-alpha search llm --attempts 5 --dataset demo [--reflect]    # the real model; needs `ollama serve`
uv run python scripts/llm_latency_from_logs.py runs/exploratory/<run>/attempts.jsonl   # latency of real runs
uv run phantom-alpha benchmark --config configs/demo.toml        # the four stages, offline
uv run phantom-alpha benchmark --config <file> --stage research --part <name>   # one stage, one part
uv run phantom-alpha report runs/exploratory/<name>              # control analysis, report.json, report.html
uv run phantom-alpha archive runs/exploratory/<name> --out <dir> # what cannot be made again: logs and long-run times
uv run python scripts/measure_control_equal_weight.py            # equal weights against buy and hold in the control
uv run phantom-alpha demo                                        # all of it, offline, the same numbers every time
uv run phantom-alpha benchmark --config configs/pilot.toml       # dress rehearsal with the real model; needs `ollama serve`
uv run python scripts/measure_random_search.py --attempts 40000 --out <dir>   # speed of random search
```

The real model is configured in `configs/llm.toml`. The loader refuses any host
that is not `http://127.0.0.1` or `http://[::1]` and any `cloud`, untagged or
`latest` model (rule 1). Start the server with
`OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 ollama serve`; without it
`search llm` stops with one line and creates nothing.

`search` writes `runs/exploratory/<run>/attempts.jsonl` (git-ignored). Running
the same command again continues an interrupted run and does nothing to a
complete one; a directory that holds another run is refused (D-46). Tests pass
`--out` so that nothing is written into the repository.

`benchmark` writes `runs/<kind>/<name>/`: one attempt log per part, system and
seed, then `freeze_manifest.json`, `validation.json`, `holdout.json`
(docs/PROTOCOL.md). The same command again continues or shows what is stored.
Without `--final` a benchmark stops after research on protected data (real
data, the control markets of `configs/control.toml`). The selection rule is
frozen as version 1 since 2026-11-13 (D-69: drawdown 40%, turnover 24,
exposure 20%, shortlist 5), so `--final` is no longer refused by the code:
**a final run is started by Oriol's explicit OK and by nothing else** (the
one final run so far, `benchmark-v1`, is done; see below). A
final run appends to `results/holdout_ledger.jsonl`, which is committed; never
edit or delete a line of it. The ledger has three kinds of line (D-82): a
final run's first research command on protected data, every validation,
every holdout. A final run on protected data refuses `--out` and `--ledger`;
tests that make a final run on other data pass `--ledger`, or change the
working directory to a temporary one.

**Which commit is "the code" (D-81):** the newest commit that changed `src/`,
`configs/`, `pyproject.toml` or `uv.lock` (`cli.code_commit`). A final run
refuses it when it is unknown or has uncommitted changes there; the freeze
refuses runs made by another one; the report of a final run is made by it or
not at all. Commits of documents, tests and `results/` do not change it, so
PROGRESS.md and the ledger can be committed between the commands of a
benchmark. Do not commit a change to those four paths between the first
research command and the report: the freeze would refuse.

`report` reads the files of a run and loads no price. It writes
`control_analysis.json` once (fresh synthetic markets from the seeds frozen in
the configuration, the reference in `control_reference/`), then `report.json`
and `report.html`. The page is built without a template engine or a plotting
library (D-75); do not add one without asking. The statistics of the report
(`bench/stats.py`, `summary.py`, `timematch.py`) and their settings
(`analysis.BOOTSTRAP`, `analysis.comparisons`) are part of what the final
freeze fixes through the git commit: after the final run starts they do not
change.

`demo` uses a simulated clock (`cli.DemoClock`) so that its files are the same
on every run; its times are counts of clock readings, not seconds.

`docs/DSL.md` is generated; a test fails if it is edited by hand. The language
(`src/phantom_alpha/dsl/spec.py`) and the sampler (`sample.py`) are frozen at
version 1: changing a table or a probability needs a new version number and
Oriol's decision.

The real dataset in use is `etf10-20261111-a0f9ff85` (docs/DATA.md). `data/` is
git-ignored; `data fetch` and `data make-control` rebuild it and check hashes.

`uv` writes to its cache in the home directory, so from Claude Code every `uv`
command has to run outside the shell sandbox.

pytest treats every warning as an error (D-25). Silence a third-party warning
with a specific `filterwarnings` line in `pyproject.toml`, never a blanket one.

ruff is configured not to format Markdown (it would reflow the hand-aligned
code sketches in `PLAN.md`).

**The final run `benchmark-v1` has been made (2026-11-16/17), on Oriol's
explicit go.** Freeze `87a7fdb1…`, code commit `d9c4f4b`; its ledger lines,
archive and report are committed in `results/`, and its results are in the
README as produced. It is never made again: a new search on the protected
data is a new experiment (new run name, new configuration, Oriol's go, new
ledger lines), never a repair of this one. Keep `runs/final/benchmark-v1/`:
its freeze manifest exists only there (D-80).

Re-running the commands below computes no new search, validation or holdout
result and appends no ledger line: the two research commands are refused
(the run is frozen); the full `--final` command checks the stored files
against the freeze and the ledger and shows them; `report` writes
`report.json` and `report.html` again from the stored files, and only while
the code is still the frozen commit; `archive` finds the archive and writes
nothing. The commands as they were run:

```bash
uv run phantom-alpha benchmark --config configs/benchmark.toml --final --stage research --part market
uv run phantom-alpha benchmark --config configs/benchmark.toml --final --stage research --part control
uv run phantom-alpha benchmark --config configs/benchmark.toml --final   # freeze, validation, holdout
uv run phantom-alpha report runs/final/benchmark-v1
uv run phantom-alpha archive runs/final/benchmark-v1                     # into results/benchmark-v1/, then commit results/
```

For any future final run, the same holds as it did for this one: before the
first command `git status` shows nothing under `src/`, `configs/`,
`pyproject.toml`, `uv.lock`. Every run header records Python, numpy and the
platform (D-84), so do not let macOS update itself between the first research
command and the freeze: an interrupted run could not be continued. A commit
that changes those four paths after `d9c4f4b` is allowed (it is a new version
of the code), but from then on `report runs/final/benchmark-v1` is refused
unless `d9c4f4b` is checked out.

Do not run `configs/benchmark.toml` without `--final` either: an exploratory
run would still be a search on the real dataset, and none has ever been made.
The freeze manifest of a run is never committed (`.gitignore`); its hash is
what goes into `results/` (D-80).

The stand-alone latency script of the setup phase (stand-in prompts, system Python):

```bash
python3 scripts/measure_llm_latency.py --models qwen3.5:9b-q4_K_M --calls 5
```

## Code conventions

- `src/` layout, package `phantom_alpha`, Python 3.11+ syntax, full type hints,
  `mypy --strict` on `src/`.
- pandas only at the edges (I/O, calendar alignment); numpy arrays of shape
  `(days, assets)` inside the engine. Row `t` holds only information available
  at the close of day `t`.
- No `eval`, `exec`, `pickle` of untrusted data, or dynamic imports anywhere.
  The DSL package must not import `os`, `subprocess`, `socket` or any network
  library; a test enforces this.
- All randomness comes from an explicit seed passed in as a parameter. No
  global random state, no wall-clock time inside anything that must be
  deterministic. Only `cli.py` reads the clock; everything below is handed a
  `Clock`. `tests/test_architecture.py` enforces both.
- Only `cli.py` asks git for the commit and reads the versions of the
  environment; everything below is handed them.
- In an attempt log every clock reading sits under a key named `timing`;
  everything else must be identical for two runs with the same settings (D-47).
- A prompt is built only from the run's settings and from `Feedback` objects,
  and every finished prompt passes `agents/guard.py`. Text the model wrote is
  cleaned with `guard.redact` before it is shown again. The prompt text is
  versioned (`PROMPT_VERSION`) and tests pin its hashes. **The prompt is frozen
  at version 2 (D-59):** it had its one revision; any further change of a
  sentence is a new experiment and needs Oriol's decision.
- Only `bench/` may hold a price from after the research period, and only its
  validation and holdout stages compute a number from one. The control
  analysis keeps to this: the true Sharpe uses research rows only, and the
  reference is run through the stages themselves (`bench/control.py`). Every stage gets
  its data from `bench/datasets.py`, already cut. Never widen
  `ResearchEvaluator` or `PeriodEvaluator` to accept a longer panel.
- `agents/llm.py` has two failures: `LLMError` consumes the attempt,
  `LLMUnavailableError` stops the run. Never turn the second into the first.
- Anything whose output is hashed and must reproduce on another machine uses
  only +, −, ×, ÷ and square root on floats (D-31): no `exp`, `log` or library
  samplers of non-uniform distributions.
- Test directories are packages (`__init__.py`); shared test helpers are
  imported as `tests.<dir>.helpers`.
- Docstrings say what a function assumes about time (what it may look at).
