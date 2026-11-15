# The protocol

How a benchmark is run, in the order it is run, and what the code refuses.
The design and its reasons are in [PLAN.md](../PLAN.md) section 8; this file
describes what is implemented (`src/phantom_alpha/bench/`).

**Status: the selection rule is frozen as version 1** (Oriol, 2026-11-13,
D-69). A rule that calls itself provisional is still refused by a final run.

## 1. The four stages

    uv run phantom-alpha benchmark --config <configuration> [--final]

| Stage | What it does | What it may hold | What it writes |
|---|---|---|---|
| research | every system, every seed: one run of the research loop | prices up to the end of the research period | `<part>/<system>/seed-<seed>/attempts.jsonl` |
| freeze | records what the experiment is | no prices | `freeze_manifest.json` |
| validation | applies the selection rule to every run | prices up to the end of validation | `validation.json` |
| holdout | scores each selected strategy and each baseline, once | all prices | one line in the ledger, then `holdout.json` |

A stage is handed its data already cut at the end of the period it may see
(`bench/datasets.py`). The research evaluator and the period evaluator both
refuse a panel that is longer than their period.

The order is enforced by what is on the disk:

- research refuses to run or to continue once the freeze exists;
- the freeze refuses while any run has not used its whole budget;
- validation and holdout rebuild the manifest from the files, the
  configuration and the code, and refuse if its hash is not the stored one;
- holdout refuses without the validation results of the same freeze.

Every stage can be run again. It finds its own output and returns it without
computing anything, so the same command continues after an interruption.

## 2. What is frozen

`freeze_manifest.json` holds, and its SHA-256 (the freeze hash) covers:

- the benchmark configuration: systems, seeds, budget, costs, the other cost
  levels, the model configuration, the data parts;
- the selection rule: version, size of the shortlist, the three limits;
- the versions of the language, the sampler and the prompts;
- the code version and the git commit;
- for every run: its dataset version and content hash, the hash of its header
  (which contains the model, its digest, the full system prompt and the
  request settings), the SHA-256 of its attempt log, and the canonical hash of
  every candidate strategy.

The time of the freeze is stored and is not part of the hash. Changing any of
the above gives another hash: another experiment, and another line in the
holdout ledger.

## 3. The selection rule (version 1)

Applied to each run separately, identically for every system.

1. **Eligible** on a period: maximum drawdown at most **40%**, turnover at
   most **24** per year (purchases plus sales as a multiple of the portfolio
   value: replacing the whole portfolio once a month), mean exposure at least
   **20%**, and all eight metrics defined.
2. **Shortlist:** the **5** strategies with the highest research Sharpe among
   those eligible on research. Equal values go to the earlier attempt.
3. **Selection:** among the shortlist, the strategy with the highest
   validation Sharpe that is also eligible on validation. Equal values go to
   the earlier attempt. If none is eligible on validation the run selects
   nothing and holds cash in the holdout.

The numbers in bold were frozen on 2026-11-13. The drawdown limit was 30%
while the rule was provisional; it is 40% because the passive baseline itself
lost 37.1% in the research period of the real data. The agents
are told the three limits in their prompt; they are never told a validation
or holdout number, and the shortlist is built from research numbers only.

Every evaluated strategy of a run is scored on validation, for the report's
comparison of research and validation results across all candidates. Only the
shortlisted ones can be selected.

## 4. Exploratory and final runs

| | exploratory (default) | final (`--final`) |
|---|---|---|
| directory | `runs/exploratory/<name>/` | `runs/final/<name>/` |
| research on protected data | yes | yes |
| validation and holdout on protected data | **refused** | yes |
| validation and holdout on other synthetic data | yes | yes |
| selection rule | any | must not be provisional |
| holdout ledger | a file in the run's directory | `results/holdout_ledger.jsonl`, committed |

**Protected data** is real market data and the control realisations listed in
`configs/control.toml`. An exploratory benchmark that contains protected data
stops after research. The reason: if the developer sees validation numbers
while changing prompts or limits, the developer is the leak.

## 5. The holdout ledger

One line per holdout evaluation: the freeze hash, the run, what was evaluated
(each baseline and each system's selected strategy, per part and seed), the
SHA-256 of `holdout.json`, and the time. The line is appended before the
result file is written.

Evaluating the holdout of a freeze that already has a line computes nothing:
the stored `holdout.json` is returned after its hash is checked against the
ledger. If the file is missing or differs, the holdout is refused, not
evaluated again. The ledger does not make a second look impossible; it makes
every look public.

## 6. Parts and the control run

A configuration lists its data in parts. A part is one dataset shared by all
seeds, or a set of control markets: the seed at position i of `seeds` runs,
for every system, on realisation i. All parts are frozen together, so the
real run and the no-alpha control run cannot be adjusted against each other.
The research stage can be run one part at a time with `--part`.

## 7. What `holdout.json` contains

Per part and seed, for each baseline and each system's selected strategy: the
eight metrics on research, validation and holdout at the benchmark's cost and
at each other cost level (no re-selection), and the daily holdout returns at
the benchmark's cost. The statistics and the report are computed from this
file and from `validation.json`; no later code loads holdout prices.

## 8. The time-matched random search (secondary analysis)

The main comparison gives every system the same number of attempts. An attempt
costs an LLM agent seconds and random search milliseconds, so a second
question was fixed in advance: does the agent beat random search given the
same *time*? (PLAN.md section 7.4, decision D-72.)

    [time_matched]
    attempts = <budget of the long run>

With this table in the configuration, random search makes one more run per
seed and part, `random_long`, with the same seed and the larger budget. Its
first attempts are therefore the attempts of the run with the common budget.
It goes through the same stages:

| Stage | What happens to the long run |
|---|---|
| research | it is run like any other run; nothing is stopped by a clock |
| freeze | its log and its candidates are frozen with the others |
| validation | it is cut, once per LLM system, at the median running time of that system's runs on the same part; the selection rule is applied to the attempts finished by then; only the shortlisted strategies are scored |
| holdout | what each cut selected is evaluated like any selection, and named in the ledger with `matched_to` |

The results are stored apart from the systems, under `time_matched`, in
`validation.json` and `holdout.json`. If the long run ended before the limit,
random search had less time than the agent: the cut is the whole run and is
flagged `exhausted`. The running times come from the frozen attempt logs, so
the cut cannot move after the freeze.

## 9. The analysis of the no-alpha control

    [control_analysis]
    part = "<the control part>"
    true_sharpe_paths = 200
    true_sharpe_first_seed = <seed>
    reference_realisations = 200
    reference_first_seed = <seed>

Computed after the holdout, once, into `control_analysis.json` (decision D-74):

- **True Sharpe.** Every strategy the control part selected is scored on the
  research rows of `true_sharpe_paths` fresh markets from the same generator;
  the mean is its true Sharpe. Buy and hold is measured the same way.
- **Reference.** Random search, with the benchmark's budget and selection
  rule, on `reference_realisations` further markets. It is a benchmark of its
  own in `control_reference/`, run through the same four stages, with its own
  freeze and its own ledger.

The seeds are part of the configuration and therefore of the freeze. A seed
that is one of the control part's own realisations is refused. Everything
here is synthetic data made for the purpose; none of it is protected.

## 10. The report

    uv run phantom-alpha report <run directory>

writes `report.json` (every number) and `report.html` (one self-contained
page: no script, no network, the charts inside the file). It reads the files
of the run and nothing else; no price is loaded. The log hashes are checked
against the freeze, and results of another freeze are refused. If the
configuration asks for the control analysis and the holdout has been
evaluated, that analysis is computed first.

What the page shows, per part: how the attempts ended (invalid, duplicate,
failed); the best eligible research Sharpe by attempt and by running time;
what each run selected and its Sharpe ratio on research, validation and
holdout; the spread across seeds; the differences between systems, each with
an interval from resampling seeds and one from resampling days; the rank
correlation of research and validation results; other cost levels; the
time-matched cuts. For the control part: the phantom-alpha rate, the
false-pass rate and the Sharpe inflation, each with the number of seeds
behind it, and the reference.

A run that stopped after research (an exploratory run on protected data) gets
the research part only. A run that selected nothing counts as a Sharpe ratio
of 0 in every comparison (D-73). How the intervals are computed: D-76.
