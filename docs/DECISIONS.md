# Decisions

Why X and not Y, two or three lines each. Newest at the bottom. A decision that
is later reversed is not deleted: it gets a dated note and a pointer to the entry
that replaces it.

Status of D-6 to D-16: **approved by Oriol on 2026-11-11** together with PLAN.md.

---

**D-1 — uv for the environment, not pip + venv, Poetry or conda.**
uv creates the virtual environment, pins the Python version and writes a lockfile
with exact versions and hashes, in one tool. Reproducibility is a requirement of
the project, and a lockfile is the cheapest way to get it. pip alone has no
lockfile; conda is heavier and slower than this project needs.

**D-2 — Python 3.12, pinned through uv; `requires-python >= 3.11`.**
The system Python is 3.9.6 (too old for the required 3.11+ syntax). Homebrew's
`python3` is 3.15, which changes whenever Homebrew upgrades it. A uv-managed 3.12
is isolated from both and is old enough that every scientific library ships
wheels for it.

**D-3 — Ollama as the Homebrew formula, not the desktop app.**
The formula is a headless server and CLI with no GUI installer and no login
item. The server is started explicitly with `ollama serve` when an experiment
needs it, so nothing runs in the background by default.

**D-4 — Models: `qwen3.5:9b-q4_K_M` as the benchmark model, `qwen3.5:4b-q4_K_M`
as the small/fallback model. Not `gemma4:12b`, not MLX or 8-bit builds, not any
`cloud` tag.**
With 16 GB of RAM the weights must leave room for macOS and the context cache.
The 9B model at 4-bit uses 4.9 GB when loaded and runs fully on the GPU;
`gemma4:12b` is 8 GB on disk and the MLX/8-bit builds of the 9B model are 9 to
11 GB, which would push the machine into swap. Two sizes of one family give a
clean size comparison later. Exact tags are pinned (never `latest`) and the
digest is logged, because a tag can be re-pointed. `cloud` tags run on Ollama's
servers and would break the local-only, zero-cost rule.

**D-5 — Thinking mode off.**
Measured on this machine: with thinking on, both models spent the entire
3,000-token allowance thinking and returned no strategy at all (125 s per call
on the 9B model, against 12.7 s with thinking off; PLAN.md section 9). The
benchmark would take roughly ten times longer at the very least, and the
measurement showed no benefit. The reflection variant gives the agent an
explicit, logged reasoning step instead. Thinking as its own experimental
variant can be revisited in the second iteration.

**D-6 — Universe: ten asset-class ETFs from 2005, not a larger universe from a
later date and not individual stocks.**
Ten funds that all existed in January 2005 give a balanced panel (no
missing-history handling) and 21 years of data including 2008. More funds would
force a later start and a shorter research period. Individual stocks would bring
delistings, which free data does not cover, and with them real survivorship bias.

**D-7 — Splits 2005–2016 / 2017–2020 / 2021–2025, fixed before any experiment.**
Research gets the longest span because that is where the search happens.
Validation and holdout each contain at least one crisis, so a strategy cannot
pass by surviving only calm markets. The end date is the last complete calendar
year so the dataset does not change while the project is being built.

**D-8 — Risk-free rate zero and cash earning zero in the MVP.**
Using a real T-bill series needs a second data source and its own snapshot. The
simplification overstates Sharpe ratios in high-rate years, identically for
every system and baseline, so comparisons between systems are affected far less
than absolute levels. Metric functions take the risk-free rate as a parameter so
a real series can be added later without changing them.

**D-9 — Costs: 5 basis points one-way on traded notional, not zero and not a
per-asset spread model.**
Zero cost rewards high turnover, which is the most common way a backtest fools
its author. A per-asset, time-varying spread model needs quote data that is not
free. 5 bps is deliberately conservative for these ETFs; the report shows 0 and
10 bps as a sensitivity check on already-selected strategies.

**D-10 — The DSL cannot name an asset, and prompts are anonymized.**
An LLM may have memorised which markets did well in which years. If the language
allowed "buy asset B", that memory could be turned into returns. With one formula
applied to every asset and selection by score, it cannot. Anonymized labels and
relative day indices remove the remaining cues. What is left, and documented as
a limitation: the model still knows which *kinds* of strategy are famous.

**D-11 — Strategies and baselines output target weights; only the backtester
applies the one-day execution lag.**
If each strategy shifted its own signals, every strategy would be a new chance
to get the shift wrong. With a single place where "decided at close t" becomes
"traded at open t+1", one set of tests covers everything that will ever run.

**D-12 — pandas at the edges, numpy arrays inside the engine.**
pandas is the right tool for reading files and aligning calendars, but its
index alignment can silently reorder or shift data, which is exactly the class
of bug a leakage-free engine must exclude. Inside the engine everything is a
plain `(days, assets)` array where row `t` means day `t`.

**D-13 — Two duplicate checks: a canonical (syntactic) hash and a behaviour
hash.**
Canonicalization catches reordered operands and formatting. It cannot catch
formulas that differ on paper and trade identically, such as `cs_rank(x)` and
`cs_rank(2·x)`. Hashing the positions held on the research period does. Counting
either kind twice would overstate how much a system discovered.

**D-14 — An invalid LLM reply consumes one attempt.**
The alternative, free retries until the output is valid, would hide a real cost
of using an LLM and give it more model calls than its stated budget. Invalid
attempts are logged and reported, and results are shown both per attempt and per
valid strategy.

**D-15 — Exploratory runs never evaluate real validation or holdout data.**
The later protocol stages are developed and debugged on synthetic data. If the
developer sees real validation numbers while tuning prompts or thresholds, the
developer becomes the information leak the protocol exists to prevent.

**D-16 — The synthetic demo dataset is a committed file, not generated on the fly.**
Random-number streams are not guaranteed identical across library versions. A
small committed file with a checked hash makes the demo's numbers identical on
every machine and in CI; the generator script is kept so the file's origin is
documented.

**D-17 — Latency is measured by a committed, standard-library-only script and the
raw output is committed.**
The compute estimate decides how many seeds and attempts the benchmark can
afford, so it should be evidence, not a guess. The script has no project
dependencies so it can run before the project exists and on any other machine.

**D-18 — A synthetic no-alpha control is part of the MVP (Oriol, 2026-11-11),
built as interchangeable assets with independent days, one market per seed.**
Real data can never tell us how often a system's "discovery" is selection luck,
because the truth is unknown. In the control it is known. Removing only the
planted momentum effect would not be enough: assets with different average
returns or volatilities, or volatility regimes, leave real edges for momentum,
inverse-volatility weighting and market timing. With identical assets and
independent days nothing beats equal weight, so every excess is phantom. Each
seed gets its own generated market because here, unlike on real data, seeds can
be independent market observations. The realisations are not committed (eight
files of about 1 MB): their content hashes are, and regeneration must match.
Not chosen: a single realisation (all seeds would share one lucky or unlucky
market) and shuffling the real returns (keeps the real assets' different means).

**D-19 — Stop points after M1, M3 and M4; the OK after M1 means "hand-off
received", not "metrics implemented" (Claude's reading of Oriol's rule,
2026-11-11, to be corrected by him if wrong).**
Oriol asked for a stop after the metrics hand-off and for M0 to M4 to be solid
by 2026-11-16. M2 to M4 do not call the metric bodies, so waiting for the
implementation would spend the deadline on nothing. The first milestone that
needs working metrics is M5.
*2026-11-11, later: Oriol confirmed the reading. The stop after M1 has been
passed; see D-28 for what changed about the metrics.*

**D-20 — Command line with the standard library's `argparse`, not click or
typer; package built with hatchling; one version number, in
`src/phantom_alpha/__init__.py`.**
The CLI is a thin dispatcher, so a third-party framework would add a dependency
and decorator magic for no gain; argparse is explicit and already installed.
hatchling is a small standard build backend that can read the version from the
package, so the number is written once and cannot disagree with itself.

**D-21 — Dependencies are added in the milestone that first uses them, not all
in M0 (changes one sentence of PLAN.md section 11).**
An unused dependency is code nobody is exercising: it slows every CI run and
can break the install for reasons unrelated to the work in hand. Adding numpy
with the metrics, pandas and pyarrow with the data layer, and so on, means every
lockfile change arrives with the code that needs it. The list itself is still
the one approved in the plan.

**D-22 — The architecture rules are a test that parses the source, not a
convention.**
`tests/test_architecture.py` reads every file's syntax tree and fails on an
upward import, a relative import, `eval`/`exec`/`pickle`/dynamic imports, or a
filesystem/process/network import inside the DSL package. It exists from M0 so
that no later milestone, by any author, can break the layering unnoticed. Each
rule is also run against a planted violation, to prove the checker can fail.

**D-23 — The metrics contract: three rules, in a fixed order, and a zero
tolerance of 1e-12.**
Invalid arguments raise `ValueError` (a caller's bug should be loud); a NaN in
the input gives NaN (skipping it would hide a missing return); an undefined
metric gives NaN, never infinity or an exception (the benchmark treats NaN as
"ineligible", and one bad strategy must not stop a run). A computed standard
deviation, downside deviation or drawdown at or below 1e-12 counts as zero,
because three returns of exactly 0.1 have a computed standard deviation of
1.7e-17 and would otherwise report a Sharpe ratio near 1e16.

**D-24 — Definitions chosen where textbooks differ.**
Sortino: downside deviation measured from the target and divided by the number
of all periods (Sortino and Price's definition), not by the number of losing
periods and not by n − 1; dividing by the losers makes a strategy with one bad
day look riskier than one with many. Maximum drawdown: a positive fraction,
with the starting wealth counted as the first peak, so a loss on day one is a
drawdown. Volatility and Sharpe: sample standard deviation (n − 1). Turnover:
mean traded fraction times periods per year. Exposure: gross (absolute values).

**D-25 — pytest turns every warning into a failure.**
numpy reports "standard deviation of one value" or a division by zero as a
warning and carries on with NaN or infinity. In a project whose results are
numbers, a warning nobody reads is a wrong number nobody finds. A third-party
warning that cannot be fixed gets a specific ignore line in `pyproject.toml`.

**D-26 — The metrics tests were validated against a throwaway reference that is
not in the repository.**
Tests for unimplemented functions cannot be run, so a wrong expected value
would surface only when the bodies are written. A private reference
implementation was loaded in memory to confirm that all 126 tests can pass,
and 22 deliberately wrong variants (population standard deviation, arithmetic
instead of compound growth, missing first-day drawdown, and so on) to confirm
that each is caught. The reference was deleted and never written into the
project: rule 6 of CLAUDE.md stands, the bodies are Oriol's.
*2026-11-11, later: rule 6 was lifted (D-28). The bodies now in the repository
were written afterwards, against the same tests.*

**D-27 — During the metrics hand-off CI has two jobs, and one is red on purpose.**
The main job runs everything except `tests/metrics`; a second job runs only
those. One combined job would be red for days and hide any real failure behind
the expected one. Skipping or marking the metrics tests as expected failures
would show green for work that is not done.
*2026-11-11, later: superseded by D-28. The metrics pass, so CI is one job again.*

**D-28 — Oriol lifted the rule that reserved the metric bodies for him
(2026-11-11). Claude implemented them. The project is AI-assisted; Oriol owns
the design decisions, not every line.**
The original rule made the metrics a hand-written exercise. Oriol decided that
his contribution, and what he has to defend, is the design: what is measured,
how, under which protocol, and why. Writing eight short functions by hand does
not add to that, and it sat on the critical path of M5. What was kept from the
old rule is its useful half: the contract and the hand-computed tests existed
and were committed before any body, and no test was changed to make a body
pass (one test was added, for a negative total growth in `cagr`). The README
will state plainly that the code was written with an AI assistant.

**D-29 — No automated second data source; the cross-check takes files downloaded
by hand (2026-11-11).**
The plan's secondary source, Stooq, now answers scripts with a
browser-verification page, and Nasdaq's quote endpoint refuses them. Getting
past a bot check is not something this project does, and every other source
found needs an account or a key, which rule 1 excludes. So the independent
cross-check is a command that compares returns against CSV files a person
downloads in a browser, and it is reported as *not done* until someone does.
The automated checks are internal consistency only (docs/DATA.md, sections 5
and 6).
*2026-11-11, later: Oriol decided the MVP goes ahead without the independent
cross-check. It stays documented as a limitation in docs/DATA.md and in the
README: the benchmark compares systems on identical data, so a data error
affects all of them alike.*

**D-30 — The adjusted close is derived here from raw closes and dividends, not
taken from the vendor.**
Measured: three downloads within a quarter of an hour gave three different vendor
adjusted-close columns (three cells in four differing by about 1e-6) while raw
prices and dividends were identical. A dataset whose hash changes on every
download cannot be verified by anyone else. Deriving the column with the
standard back-adjustment, in double precision and a fixed order, makes the
content hash a function of raw prices and dividends only; five downloads then
gave one hash. The vendor's column is compared with ours at download time
(largest daily-return difference 2.1e-6) and is not stored, since storing it
would bring the noise back into the hash.

**D-31 — The synthetic generator uses only uniform random numbers and exact
arithmetic (+, −, ×, ÷, square root); normal shocks are sums of twelve uniforms.**
The control datasets are regenerated from seeds and checked against committed
hashes, on the laptop and on the Linux CI machine. `exp`, `log` and numpy's
normal sampler may differ in the last bit between processors and system
libraries, and one bit changes a hash. The operations kept are the ones IEEE 754
requires to be correctly rounded everywhere. The cost is thinner tails than a
true normal (bounded at 6 standard deviations), which is irrelevant for a
dataset whose only job is to be unpredictable. Not chosen: committing eight
3 MB files, or accepting hashes that hold on one machine only.

**D-32 — The manifest and quality report of the real dataset are committed
(`docs/datasets/`); the prices are not.**
They contain hashes, counts and a handful of dates, not market data. Committing
them makes the dataset's identity public (anyone can compare a download against
the content hash) and lets a test check that the control datasets have the
real dataset's shape without the real data being present in CI.

**D-33 — Splits are defined by end dates only, and each starts where the
previous one ends.**
Giving both a start and an end for every split would allow a gap or an overlap
by typo. With three end dates the splits are contiguous and ordered by
construction; the start dates in PLAN.md (2017-01-03, 2021-01-04) come out as
the first trading days after each end, which a test checks.

**D-34 — `traded[t]` is purchases plus sales of assets as a fraction of the
portfolio value at the open; the cost is the rate times that; cash moves are
free.**
One number serves both the cost and the turnover metric: investing all the cash
trades 1, replacing the whole portfolio trades 2. The plan said "one-way" in
two places with two meanings (cost per side, and half the gross turnover);
keeping a single unit removes the ambiguity. The selection threshold in PLAN 8.2
is restated in this unit (24 instead of 12) with the same meaning. Stated
approximation: the amount traded is measured before the cost is deducted, an
error of the order of the cost rate times the cost itself.

**D-35 — Rolling windows are accumulated with an explicit loop over the window
offsets, not with a library's rolling or cumulative-sum helper.**
The look-ahead tests demand that a feature's value on day t is identical to the
last bit whether or not later days exist. Floating-point sums depend on the
order of addition, and a library is free to choose the order from the length of
the array; a cumulative-sum trick makes day t depend on rounding accumulated
over all of history. Adding the same W numbers in the same order for every day
makes the property hold by construction. The cost is W array additions per
feature, 15 ms for the four longest windows on the real panel.

**D-36 — The engine's tests are themselves tested by planting bugs.**
Passing tests only show that the tests agree with the code. Ten wrong versions
of the engine were tried one at a time (trading on the same day's decision,
swapping overnight and intraday returns, not charging the cost, ignoring the
dividend overnight, ignoring the momentum skip, dividing the volatility by n,
and so on); every one made at least one test fail. Three permanent tests keep
the same idea alive: a leaky feature, a leaky normalisation and a leaky
strategy must be caught by the same detector that passes the real code, and a
backtester that executes on the same day must be caught by the perturbation
check.

**D-37 — Day 0 is all cash; the first decision is executed on day 1; a strategy
rebalances on day indices divisible by its period.**
A decision needs a close to be made after, so nothing can be held on the first
day of a panel. Rebalancing on fixed day indices (0, 21, 42, ...) instead of
calendar month ends keeps the engine free of any calendar knowledge, which the
anonymized agents must not have either, and makes the hand-coded momentum
baseline and the future DSL version of it the same rule.

**D-38 — The `baseline` command shows validation and holdout only for the
bundled demo dataset.**
On the real dataset and on the control datasets it cuts the panel at the end of
research before computing anything and prints the research period only. Seeing
the baselines' holdout numbers early would be the developer leak that D-15
exists to prevent, even though no search is involved.

**D-39 — Tied scores share portfolio slots; they are not ranked by position.
One portfolio rule, in the engine, for the baseline and the DSL (M4).**
The plan broke ties by asset index so that results would not depend on a sort.
But then a strategy with a constant score holds the first k assets of the
dataset: the language could name assets after all, and D-10 would be hollow.
With shared ties the weights are a function of the scores alone. The property
is tested directly: reorder the assets, and scores and weights must come out
reordered and otherwise bit-identical. The baseline's numbers did not change
(real prices do not tie).

**D-40 — Details of the language fixed at the M4 freeze.**
`min_score` is null or a grid constant, and only scores strictly above it
qualify. `inverse_vol` uses a 63-day volatility, a fixed choice so the grammar
does not grow a parameter. Five keys may be omitted (`dsl_version`, `type`,
`weighting`, `min_score`, `skip`) and 21.0 is accepted for 21: a model that
writes a correct strategy slightly differently should not lose an attempt to
spelling, and the canonical form removes the difference anyway. Booleans are
never numbers. On a decision day with no eligible asset the decision is "all
cash", so a position is never kept without a score behind it.

**D-41 — Sampler version 1: uniform wherever nothing argues otherwise; the score
threshold is the exception.**
Shape: two operands 35%, one operand 35%, leaf 30%; constants only as a second
operand (25%), so a signal always contains a feature. `min_score`: none 80%,
zero 15%, any grid value 5%. A uniform threshold is nearly always outside the
range of the scores; on the synthetic demo data the first version (uniform on
30% of strategies) produced 11% of strategies that never invest, this one 5%.
A wasteful sampler is not neutral: it handicaps the baseline the agents are
compared with. Everything was decided on the structure of the language and on
synthetic data, never on real returns, and is frozen before any search runs.

**D-42 — Cross-sectional operators are exactly symmetric in the assets.**
`cs_rank` counts (average rank for ties, 0.5 for a single value) and `cs_zscore`
uses the population standard deviation, giving NaN with fewer than two values
or no spread. Their sums run over the values sorted by size, so the same
numbers are added in the same order wherever each asset sits in the panel.
Without the sort a z-score would depend on asset order in its last bit, which
decisions almost never show but which breaks the exact guarantee of D-39.

**D-43 — The behaviour hash covers the decisions of rows 0 to the end of
research, rounded to nine decimals.**
Decisions, not returns: two strategies that hold the same positions are the
same strategy whatever the prices do next. From row 0, not from the first
scored day, because a position held on the first scored day was decided
earlier. "No decision" (NaN) and "all cash" (zeros) are different decisions.

**D-44 — docs/DSL.md and the text shown to agents are generated from the same
tables the validator reads; the DSL's tests were tested by planting bugs.**
A test fails if docs/DSL.md differs from the generator's output, so the
reference cannot go stale. Twenty wrong versions of the validator, canonical
form, interpreter, sampler and portfolio rule were tried: 18 were caught at
once; one was harmless (it changed how much work the validator does before
refusing, not what it accepts); one was a real gap (an order-dependent sum
across assets), closed by a test that compares scores, not only weights, after
reordering the assets.

**D-45 — The eligibility limits are a rule object in the agents layer, not in
the benchmark layer with the rest of the selection rule (M5).**
The limits (drawdown, turnover, exposure, all metrics defined) are part of the
task: every searching system is told them and the log records, per attempt,
whether they are met. The research loop therefore needs them, and it may not
import the benchmark layer. The benchmark layer will apply the same object to
the validation period, so there is one definition. The numbers stay
provisional (version "1-provisional") until the freeze in M7.

**D-46 — One append-only JSONL file per run; its first line fixes what the run
is, and a file whose first line differs is refused.**
System, seed, budget, dataset hashes, costs, eligibility rule and code commit
are written before the first attempt. Reopening with the same header resumes;
with any difference it is an error. The consequence that matters: the budget
cannot be raised after looking at the results ("ten more attempts until it
looks good" is a different run). For the same reason `run_research` takes no
`n_attempts` argument, unlike the sketch in the plan: there is one budget, in
one place. Not chosen: one file per attempt (thousands of files for the
time-matched random search) or a database (a dependency, and not readable
with a text editor).

**D-47 — Every clock reading in a log sits under a key named "timing"; the rest
is a function of the run's settings.**
"Same seed, same log" cannot hold for timestamps. Keeping them in one named
place makes the claim exact for everything else, and testable: with a fake
clock two logs are compared byte for byte, with the real clock after removing
the "timing" keys. Elapsed time is running time: an interruption is recorded
as a "resume" line and the time the run was not running is not counted.

**D-48 — A proposer keeps no memory: its proposal depends on its settings and
on the history it is handed.**
Then resuming needs no special case: a new process builds the history from the
log and asks for the next attempt. For random search the proposal for attempt
k is the k-th draw of `sample_strategy(random.Random(seed))`; a new proposer
skips the draws already used. For the reflecting agent it means the reflection
has to travel through the log (the `notes` of an attempt), not through an
attribute of the object. Not chosen: saving the generator's state to a file,
which would be a second source of truth beside the log.

**D-49 — Only evaluated strategies are registered for duplicate detection; a
duplicate gets no metrics and points at the first attempt that had the
strategy.**
A duplicate that carried its own copy of the metrics would be one more place
where a strategy could be counted twice. The canonical check comes first and
costs nothing; the behaviour check needs the weights and comes before the
backtest. A strategy whose evaluation failed is not registered, so proposing
it again is evaluated again, not called a duplicate of something with no
result. All strategies that never invest share one behaviour hash and count
once.

**D-50 — A line of the log counts only when it ends with a newline; an
unfinished last line is cut off, anything else that is damaged is an error.**
A killed process can leave half a line. That attempt did not happen: it is
removed when the run is reopened and made again. This is the only case in
which the file is not purely appended to, and it removes nothing that was a
record. A damaged line in the middle, a gap in the attempt numbers or a header
that no longer matches its own hash stop everything: a log is never repaired
by guessing. The loop's tests were themselves tested with 45 planted bugs
(a longer panel accepted, duplicates not detected, the register not rebuilt
on resume, a different run not refused, and so on); all 45 were caught.
Two conventions of CLAUDE.md also became source-tree tests: only `cli.py`
reads the clock, and nothing uses the global random state.

**D-51 — Two kinds of model failure: one consumes the attempt, the other stops
the run (M6).**
A call that times out or returns nothing usable, after its retries, is an
`LLMError`: the attempt is logged as `llm_error` and counts against the budget,
like an invalid reply (D-14). A server that is not running, a model that is not
installed or a request the server rejects is an `LLMUnavailableError`: it is
not caught, the run stops and is continued later from its log. Without the
distinction a laptop that went to sleep would turn the rest of a run into forty
logged errors, and the comparison with random search would be between a search
and an outage.

**D-52 — The model server must be the loopback address written as a number;
"localhost", cloud models and unpinned tags are refused.**
Rule 1 (zero cost, local inference) is enforced in three places. The config
object cannot be created with any host but `http://127.0.0.1` or `http://[::1]`
(a name is looked up, and a look-up can be pointed anywhere), nor with a model
whose name contains "cloud", has no tag or is tagged "latest". The client
ignores proxies set in the environment, which would otherwise see every
prompt. And before the first call the client asks the server for the model's
entry and refuses it if the server reports it as remote. Not chosen: a list of
allowed model names, which would have to be edited for every experiment.

**D-53 — The anonymization guard fires only on text this project wrote; text
the model wrote is cleaned before it is shown again.**
Every finished prompt is searched for tickers of the universe, asset names of
the panel, years 1900 to 2099 and month names, and is not sent if one is
found. But the model writes text that comes back in later prompts (its notes,
its invalid replies, validator messages quoting its keys), and it can write
"SPY" or "2008" on its own. That text is passed through `redact`, which
replaces exactly what the guard looks for. So a guard error always means a bug
in our own prompt text, never something to tidy up quietly. Accepted costs:
"march" and "august" as ordinary words are false alarms; "May" counts only with
a capital next to a number; month abbreviations are not checked. What the guard
cannot do is documented where it is implemented: the asset-blind language
(D-10) is the stronger protection.

**D-54 — Prompt version 1: built from the run's settings and from Feedback
objects, nothing else; no example strategy; a strict reply format.**
The language description is `spec_text()`, generated from the validator's
tables. The agent is told the objective and the eligibility limits (they are
the task, D-45), the budget, and that invalid replies and repeated positions
cost an attempt. The history shows each attempt's outcome, six metrics
(Sharpe, CAGR, volatility, drawdown, turnover, exposure) and the strategy in
a short form without default values. There is deliberately no example
strategy: an example would anchor every run on it, and the real model's first
replies were valid without one. The reply must be one JSON object; a bare
strategy is accepted in place of `{"rationale", "strategy"}`, and nothing else
is repaired (no extraction of JSON from surrounding text, no fixing of
misplaced braces): what a reply costs is part of what is measured (D-14). The
system prompt is stored once in the run header; the per-attempt message is not
stored, because it is a function of the log, and a test rebuilds every prompt
of a run and compares hashes.

**D-55 — Reflection is a separate, logged model call before each proposal from
the second attempt on; its text reaches later rounds only through the log.**
The reflecting agent is asked what its results suggest (plain text, at most
100 words), and the answer, cleaned and cut at 800 characters, is shown in the
proposal prompt of the same attempt and in the reflection prompt of the next.
The proposer keeps no copy (D-48). A failed reflection ends the attempt as
`llm_error` and keeps the earlier notes. The first attempt has nothing to
reflect on, so a run of n attempts makes 2n - 1 calls, not 2n.

**D-56 — Every model call has its own seed, derived from the run seed, the
attempt and the position of the call; a prompt that does not fit is refused,
not cut.**
`call_seed = run seed x 100,000 + attempt x 10 + call index` makes the
requests of a run a function of its seed, and a retry repeats the same request.
Ollama cuts an over-long prompt silently, which would hide part of the
history from the agent without a trace. The client therefore refuses a prompt
above `(num_ctx - reply limit - 64) x 2.5` characters, and the prompt builder
leaves out the oldest attempts, saying so in the prompt, until it fits. The
2.5 characters per token is conservative: measured on the real prompts, the
system prompt has 3.3 and the history, the densest part, 2.6.

**D-57 — The mock model is a pure function of the request.**
It keeps no memory, so a resumed mock run is identical to an uninterrupted one
and the offline demo is reproducible. To repeat a strategy it reads the most
recent one from the prompt it was sent. Its strategies are draws of the
sampler: it is a test double for the plumbing (CLAUDE.md rule 5), and no
number produced with it says anything about a model.

**D-58 — What testing the M6 tests turned up: one wrong test, two missing ones.**
*A wrong test.* Written before the bodies, one test required that the system
prompt never contain the word "may". The frozen language description says "an
expression may be at most 4 levels deep", so the requirement could not hold and
was never a requirement. The test was corrected in its own commit (d05abd6),
before the bodies were committed, and no code was changed for it (rule 4).
*Two missing tests.* 56 wrong versions of the M6 code were tried one at a
time. 54 made a test fail. Two did not: accepting `user:password@` in a
loopback address (the rule was only tested together with a foreign host), and
leaving the panel's own asset names out of the guard's list (on the real
dataset they equal the tickers, on a synthetic one only the panel knows
them). A test was added for each, and each now fails on its planted bug.
Among the 54 caught: thinking mode switched on, proxies honoured, a remote
model accepted, "localhost" accepted, the guard never raising, model text not
cleaned, notes lost on a failed reflection, an unavailable server consuming
attempts.

**D-59 — Prompt version 2: one revision before the freeze, decided by Oriol
(2026-11-12). It did not lower the invalid rate in its one validation run, and
it stays.**
*Why a revision at all.* In the 40-attempt run of the reflecting agent on
prompt version 1, 10 attempts were lost to constants of 2.1 to 3.0 while the
language allows -2 to 2. A specification that is communicated badly
handicaps the agent the way a wasteful sampler handicapped random search
(D-41). One fix before the freeze, made on demo data, is fair; tuning the
prompt until a number looks good is not, so there is exactly one.
*What changed, and nothing else:* (1) the system prompt lists every allowed
value set in a block of its own after the description of the language, built
from the validator's tables; (2) an invalid strategy is followed in the
history by the allowed values of each field the validator objected to;
(3) the reflection request says that notes may refer only to attempts marked
ok. The language is untouched: removing the block gives back the text whose
hash was pinned for version 1 (a test).
*The validation, as it came out.* One run, as agreed: reflecting agent, 40
attempts, seed 1, demo dataset, same model and digest as the version 1 run.

| | version 1 | version 2 |
|---|---|---|
| invalid strategy | 10 of 40 (25%) | 12 of 40 (30%) |
| of which a constant above 2 | 10 | 0 |
| of which only a `signal`, no `portfolio` or `rebalance` | 0 | 7 |
| of which a constant between two steps of the grid (0.38, 0.325) | 0 | 5 |
| duplicates | 4 | 18 |
| evaluated (ok) | 26 | 10 |
| eligible | 24 | 9 |
| best eligible research Sharpe | 0.75 | 0.61 |

The invalid rate did not go down. The mistake the revision was aimed at did
not occur again; two others took its place, and the agent repeated itself far
more. None of this can be attributed to the prompt: it is one seed per
version, the two runs diverge from the first attempt, and the model is known
to repeat whatever is in its history (the seven `signal`-only replies are the
same reply again and again). Ten against twelve of forty is no difference.
*The decision.* Version 2 stays and is the frozen prompt. The rule "one
revision, then freeze" was fixed before the run, and its reason is that the
specification should be stated fairly, not that a number should improve.
Choosing between the versions on one noisy run each would be the tuning the
rule excludes, in either direction. Not done, deliberately: a third version
that also explains the grid or the three required keys. Oriol can overrule
this at the M7 stop; going back to version 1 is one constant and three hashes.
*2026-11-13: Oriol confirmed it at the M7 stop (D-70).*

**D-60 — A benchmark configuration has parts, and one freeze covers them all.**
The plan had one configuration file per dataset (`benchmark.toml`,
`control.toml`) and also required one freeze manifest for the real run and
the control run. Two files cannot share a freeze. So one configuration lists
its data as parts: a dataset shared by every seed, or control markets, one per
seed. The research stage can be run part by part (`--part`), hours apart; the
freeze refuses until every part is complete. The name `configs/control.toml`
keeps its M2 meaning: the list of final control realisations.

**D-61 — The order of the stages is enforced by what is on the disk; every
stage can be run again.**
Research refuses once `freeze_manifest.json` exists. The freeze refuses while
a run is short of its budget. Validation and holdout rebuild the manifest from
the files, the configuration and the code, and refuse if its hash is not the
stored one: a log edited after the freeze, another commit, another limit.
A stage that finds its own output returns it and computes nothing, so the
whole command can be repeated after an interruption. Not chosen: a state file
saying which stage was reached, which would be one more thing that can
disagree with the facts.

**D-62 — "Protected" is a property of the data: market data, and the control
realisations listed in configs/control.toml. An exploratory run stops after
research on protected data.**
The loader marks a snapshot of kind "market" as protected, and a generated
control market whose content hash is in the list of final realisations. The
validation and holdout stages refuse a protected dataset unless the run is
final. The check asks for the data cut at the end of research, so refusing
loads no later row. One protected part is enough to refuse the whole
benchmark, because the parts share a freeze.

**D-63 — The ledger line is written before the holdout file; a final run
writes to results/holdout_ledger.jsonl, an exploratory run to a ledger in its
own directory.**
A holdout result must never exist without its line, so the line comes first,
with the hash of the result about to be written. If the process dies between
the two, the freeze has a line and no file: the holdout is then refused, not
recomputed, and a person has to look. Evaluating a freeze that has a line
returns the stored file after checking it against the recorded hash.
Exploratory runs on synthetic data (the demo, the tests, CI) evaluate their
holdout too; writing those into the committed ledger would bury the lines
that matter, so they go to a file beside the run. The committed ledger counts
evaluations of protected holdouts, which only a final run can make.

**D-64 — The validation stage scores every evaluated strategy of a run, and
selects among the shortlist only.**
PLAN 8.5 reports how research and validation Sharpe relate across all
candidates, which needs the validation number of each. Those numbers are
computed in the validation stage and stored; `select` is handed the
shortlisted ones and ignores the rest, and a test checks that a strategy
outside the shortlist cannot be selected however well it did.

**D-65 — The holdout stage computes everything that needs a holdout price,
once: metrics, daily returns, and the other cost levels.**
The statistics of M8 (block bootstrap, paired differences, decay tables,
costs of 0 and 10 basis points) are then computed from files, and no later
code has a reason to load holdout rows. If the bootstrap recomputed the
returns it would be a second evaluation of the holdout, identical in its
numbers and invisible in the ledger.

**D-66 — Control markets are generated when a stage needs them and checked
against their committed hash; they are not read from stored snapshots.**
The plan stored each realisation as a snapshot. Generating takes well under a
second, the hash check is the same guarantee a snapshot gives, and the
benchmark then needs no `data make-control` beforehand and no files that can
go missing between two sessions. `data make-control` still exists and writes
the same markets for anyone who wants to look at them.

**D-67 — A final run refuses a provisional selection rule; the limits are not
frozen yet.**
The rule object says whether it is provisional (its own version or that of
its limits contains the word). `benchmark --final` stops with one line while
it is. This is the state at the M7 stop: the limits of PLAN 8.2 are still the
provisional ones and wait for Oriol.
*2026-11-13: the rule was frozen (D-69). The refusal stays in the code for any
later version that is being worked on.*

**D-68 — What testing the M7 tests turned up.**
The selection rule and the period evaluator had their contract and
hand-computed tests committed before their bodies (5708b93, then ec328c1),
and no test was changed. The stages, the freeze and the ledger were written
together with their tests, which the commit says. Listing bugs to plant
showed two missing tests before any was planted: nothing checked that a
snapshot of kind "market" is protected (the case the rule exists for), and
nothing checked a `validation.json` left over from an earlier freeze. Both
were added. Then 57 wrong versions of the benchmark layer and of its command
were tried one at a time. 54 made a test fail. Three did not: the stage
selecting among all evaluated strategies and not among the shortlist (on the
shared test run both gave the same answer); every cost level computed at the
benchmark's own cost ("a higher cost earns no more" still held, with
equality); and the baselines' research numbers in `validation.json` replaced
by their validation numbers. A test was added for each, and each now fails on
its planted bug. Among the 54 caught: research continued after the freeze, an
incomplete run frozen, a changed log accepted, an exploratory run going on
with protected data, market data not marked protected, the ledger not
consulted or overwritten, a final run under a provisional rule, a stage
handed the whole panel, every seed given the first control market.


**D-69 — Selection rule version 1, frozen by Oriol on 2026-11-13: drawdown at
most 40%, turnover at most 24, exposure at least 20%, shortlist of 5.**
The provisional drawdown limit was 30%. Buy and hold lost 37.1% in the
research period of the real data (the 2008 crisis; known from the `baseline`
command of M3, no search involved). A limit the passive baseline fails does
not separate reckless strategies from acceptable ones: on that data it would
select for having been out of equities in 2008, not for prudence. 40% is the
next round number above 37.1%. Turnover, exposure and the shortlist stay as
written before any data existed. The decision used research-period
information only, which PLAN 8.2 allows, and was taken before any search was
run on the real dataset (D-71). Not chosen: keeping 30% (defensible as "never
adjusted", at the price above), and a limit defined relative to buy and hold
(a change of the rule's definition, not of a number). The agents are told the
limits, so their prompt now says 40% where it said 30%: a number of the task,
not a sentence of the prompt, whose text and version are unchanged (the tests
that pin the prompt hashes still run on the old numbers and still pass). The
control analysis keeps 200 fresh paths and 200 reference realisations
(PLAN 8.6), frozen with the rule. From here on a change of any of these is a
new version and a new experiment.

**D-70 — Prompt version 2 stays frozen (Oriol, 2026-11-13).**
Its one validation run was no better than version 1 (12 invalid of 40 against
10, more duplicates, a lower best Sharpe). Going back to version 1 for that
reason would be choosing the prompt by its outcome on one seed, which is the
tuning the rule "one revision, then freeze" exists to prevent, in either
direction (D-59). Both runs stay documented in docs/FINDINGS.md.

**D-71 — No random search on the real research period before the limits were
frozen (Oriol, 2026-11-13).**
It was offered as evidence for D-69 (how many of 500 random strategies are
eligible at 30% and at 40%) and would have been allowed by PLAN 8.2. Oriol
declined: the decision rests on the baseline's drawdown and does not depend on
that count, and declining keeps the statement "no search of any kind was run
on the real dataset before the final run" true without a footnote.

**D-72 — Time-matched random search: one long run per seed with the same seed,
cut afterwards at the median running time of each LLM system; the same
selection rule (M8).**
PLAN 7.4 pre-registered the question "does the agent beat brute force given
the same time?". As built: random search makes a second run per seed and part
(system `random_long`) with its own, larger budget, written in the
configuration (`[time_matched] attempts`). Nothing is stopped by a clock: a
run's budget is fixed in its header before it starts (D-46), so the log stays
a function of the settings. The cut is made in the validation stage, from the
frozen logs: for each LLM system the limit is the median, over the seeds of a
part, of the running time of its runs; the cut keeps the attempts of the long
run finished within that time. The frozen selection rule, with the same
shortlist of 5, is applied to the cut; the holdout stage evaluates what it
selected and the ledger names it. Why the same seed: the long run then begins
with exactly the attempts of the equal-budget run, so "time-matched random
search" is the same search, continued. Why the same shortlist: a larger one
for the longer search would add a second difference between the two sides of
the comparison. Why the median: one run that hit a timeout should not set the
limit. If the long run ends before the limit, random search had less time
than the agent; the cut is flagged `exhausted` and the report says so. Only
the shortlisted strategies of a cut are scored on validation (a long run has
tens of thousands of candidates). The running time is this machine's: model
calls on the GPU against single-threaded Python. *Chosen as the default
because Oriol asked for the analysis without deciding the shortlist question
left open at the M7 stop; he can overrule it before the final freeze.*
*2026-11-16: Oriol approved the same shortlist (D-80).*

**D-73 — A run that selected nothing is compared with a Sharpe ratio of 0, not
left out.**
Such a run holds cash on the holdout: it earns exactly nothing with no risk,
and its Sharpe ratio is 0/0. Leaving these runs out of the comparisons and of
the spread across seeds would reward a system for failing to select. Counting
them as 0 says "it earned nothing": a positive Sharpe beats it, a negative one
loses to it. The same holds inside the bootstrap (a resample of zeros is 0).
Every comparison states how many runs on each side selected nothing. In the
control's two rates such a run counts as "no discovery".

**D-74 — The control analysis as built: true Sharpe on the research rows of
fresh markets, the reference as a benchmark of its own, and one number more
than the plan.**
*True Sharpe.* Each fresh market is cut at the end of its research period and
the strategy is scored on its research rows: the same number of days as the
research Sharpe it is compared with, and no later row is ever held. The mean
is reported with its standard error. *Seeds.* The fresh markets' generator
seeds are in the benchmark configuration (`[control_analysis]`), so they are
part of the freeze; a seed that is one of the control part's own realisations
is refused. *Reference.* Random search on 200 further control markets is run
as a small benchmark through the same four stages, in a subdirectory with its
own freeze and ledger. So its validation and holdout numbers are computed by
the validation and holdout stages and by nothing else, which is what the rule
"only those stages compute a number from a later price" asks. Its rates are
given over all markets and as their range across disjoint groups of as many
markets as the benchmark has seeds. *One number more.* The plan's Sharpe
inflation (research minus true) also contains the luck of the one market a
search ran on, which lifts or lowers every strategy and the baseline alike.
The report gives it as defined and, beside it, the inflation of the edge over
buy and hold: (research - buy and hold's research) minus (true - buy and
hold's true). The definition of the plan is unchanged.

**D-75 — The report is built without jinja2 and matplotlib; nothing was
installed (changes PLAN section 11).**
The approved plan listed both, and CLAUDE.md says to ask before installing.
The page is one HTML file made with string formatting and `html.escape`; its
four kinds of chart are SVG written element by element, about three hundred
lines. What that buys: no new dependency, a page with no script and no
external address, and the same bytes for the same numbers on any machine (a
plotting library's output changes with its version and its fonts). What it
costs: the charts are plain, and their code is ours to maintain. Looking at
the first rendered page found three faults (axes that did not cover the data,
a median curve that could fall, systems in alphabetical order); each is fixed
and has a test. Oriol can overrule this: the numbers are in report.json, so
another renderer needs no change to the analysis.
*2026-11-16: Oriol approved it (D-80).*

**D-76 — The statistics of the report, fixed in the code before any result.**
Percentile intervals at 95% from 2,000 resamples; stationary block bootstrap
with a mean block of 21 days, also shown at 10 and 42; one fixed bootstrap
seed, so a run directory always gives the same report. A comparison resamples
the same days for both sides and for every seed (one index matrix per series
length). A difference is called distinguishable only if the seeds interval
and the days interval both exclude zero. The comparisons are listed by a
function, not chosen after the fact: each LLM system against random search,
the reflecting agent against the plain one, every system against each
baseline, and the two secondary time-matched ones: 11 per part, 22 with the
control part, and the page says so. The median best-so-far curve counts a
seed without an eligible strategy as the lowest value, so it never falls.
Stated limitation: with 8 seeds a bootstrap over seeds is somewhat too narrow
(it can never reach beyond the smallest and the largest seed); the plan asked
for this interval, and the page says what it cannot do. Measured once, for
the record: on 300 simulated series with a known Sharpe ratio the 90% block
interval covered it 267 times (0.89).

**D-77 — What testing the M8 tests turned up: five missing tests, and three
tests of mine that were wrong before they were committed.**
The statistics, the cut of the long run and the summaries had their contract
and hand-computed tests committed before their bodies (fe1f0fc, then cf8a49f);
all 84 passed against the bodies unchanged. The protocol plumbing, the control
analysis, the report numbers and the page were written together with their
tests. Then 71 wrong versions of the M8 code were tried one at a time
(statistics 13, cut 5, summaries 9, protocol and configuration 9, report
numbers 15, control analysis 10, page 8, command 2). 66 made a test fail.
Five did not, and each showed a real gap:
(1) dropping the zero tolerance in the row-wise Sharpe: the constant row of
the test had four equal values, whose deviation is exactly 0, where D-23 is
about three, whose deviation is 1.7e-17;
(2) cutting the long run at the slowest LLM run instead of the median: with
the fixed-step test clock every seed's run takes equally long;
(3) evaluating a cut's selection from the short random run: the two runs
share their first attempts, and every selection in the tests was among them;
(4) calling a difference distinguishable on the days interval alone;
(5) leaving the cuts of the long run out of the true-Sharpe measurement: in
the test run every cut had selected a strategy a system selected too.
A test was added for each, and each now fails on its planted bug. Three
tests were wrong as first written and were corrected before their commit, in
the test and not in the code: one meant to tamper with a log matched no text
and changed nothing; one assumed two control shapes share their research
rows (raw prices are scaled to the panel's last day, so they do not) and now
uses the garbage-after-the-period check; one counted chart titles as page
text. Two definitions were changed after the page was looked at, with their
tests: the median best-so-far curve (D-76) and the axis ticks.

**D-78 — The demo runs on a simulated clock with a made-up model latency.**
M9 asks that the demo "produces the same numbers twice". One part of the
benchmark depends on running times, the time-matched random search, so with
the real clock its cut differs from run to run. `phantom-alpha demo` therefore
hands the stages a clock that moves one millisecond per reading (the stages
already take their clock as a parameter; only `cli.py` owns clocks), and
wraps the mock model so that each call moves that clock 5 ms: without a
latency a mock "agent" is as fast as random search and the cut would show
nothing. Two demo runs then give the same files byte for byte, timestamps
included, which a test checks. The demo also records no git commit, so its
files do not depend on what is checked out. Its times are counts of clock
readings and its dates start on 2000-01-01: obviously not real, on purpose.
`benchmark --config configs/demo.toml` still uses the real clock.

**D-79 — The proposed final configuration (configs/benchmark.toml). Not
approved: it waits for Oriol at the stop before the final run.**
As planned: the 9B model, both LLM systems and random search, 40 attempts,
8 seeds, 5 basis points, selection rule 1, the real dataset and the eight
control markets as two parts of one freeze. Three things are proposals of
this milestone. *Seeds 101 to 108,* not 0 to 7: development runs used 0, 1,
2, 11 and 12, and random search with a given seed proposes the same
strategies on any data, so with fresh seeds no final run repeats a search
anyone has looked at. *A long random run of 40,000 attempts:* measured at
822 s on a market of the real shape, against 673 s for the reflecting agent,
so about a fifth of margin; it adds about 3.7 hours to the whole run.
*Fresh markets from seeds 5,000,001 and 6,000,001 on,* far from the final
control seeds (9101 to 9108) and from every development seed. A test file
checks the configuration against the plan without running it.
*2026-11-16: Oriol approved the configuration as proposed (D-80). The run
itself is not started: it waits for his audit and his go.*

**D-80 — The final configuration is approved (Oriol, 2026-11-16); the freeze
manifest keeps its full listing because it is never committed; the final run
waits for an independent audit.**
*Approved as proposed:* the time-matched search with the same shortlist of 5
(D-72); the long run's budget of 40,000 attempts and seeds 101 to 108 (D-79);
a run that selected nothing counted as a Sharpe ratio of 0 (D-73); the report
without jinja2 and matplotlib (D-75); the inflation of the edge over buy and
hold beside the plan's Sharpe inflation (D-74); the demo's simulated clock
(D-78).
*The freeze manifest.* It lists the canonical hash of every candidate of
every run, which with the sixteen long runs is 640,000 hashes and about
46 MB. Oriol's rule: one hash per long run if the manifest is committed to
git, the full listing if it stays under the git-ignored `runs/`. It stays
there: `/runs/` is ignored, no manifest was ever tracked, and what goes into
`results/` after the final run is the manifest's hash (it is also in the
holdout ledger), not the file. So the full listing is kept and no code
changes. To keep the condition true, `.gitignore` now ignores
`freeze_manifest.json` wherever it lies. Whoever wants the manifest in git
later needs the other format, and that is a change of the freeze format: a
new experiment, not an edit.
*Not started.* The final run waits for Oriol's independent, read-only audit
of the repository and for his explicit go after it. That moves the review of
M10 in front of the final run, which is where it can still change something:
after the holdout is seen nothing may change. Findings are reported before
anything is changed, and any change is committed before the first research
command.

**D-81 — "The code" of a run is the newest commit that changed src/, configs/,
pyproject.toml or uv.lock; a final run needs it committed, a freeze needs every
run to carry it, and the report of a final run is made by it (audit of
2026-11-16, finding 1).**
*What was wrong.* A run recorded the commit that was checked out, with
"-dirty" for any uncommitted file. Three holes followed. A run started on a
dirty tree recorded "abc-dirty", and every later stage saw the same text
whatever had changed in between. The freeze did not compare the commit in the
runs' headers with its own, so the two parts could be made by different code
and frozen as one. And the final run dirties the tree itself: the holdout
stage writes `results/holdout_ledger.jsonl`, after which the report would have
been made by "abc-dirty" code and `benchmark --final` could not be repeated;
committing the ledger would then have changed the commit for good. The pilot
shows it: its reference benchmark is recorded as made by dirty code, and
nothing objected.
*What it is now.* The commit is the newest one that touches the four code
paths, and only an uncommitted change to those paths makes it dirty. Checking
it out gives exactly the code that ran; the ledger, `results/`, documents and
tests can be committed while a benchmark is under way without changing it.
`Benchmark` refuses a final run without a commit or with a dirty one. The
freeze refuses a run whose header names another commit or version (checked
when the manifest is first written; afterwards the manifest's own hash holds
the stages to it). `report` records the commit that made it; for a final run
it refuses any other code than the frozen one, for an exploratory run it
writes the mismatch on the page and into report.json.
*Not chosen.* The checked-out commit with `results/` ignored for dirtiness
only: the first commit of the ledger would still change it. A hash of the
source tree: exact, but not something a person can check out.
*Stated limit.* Tests are not code here: a change to a test does not change
what a run computes. And the scripts in `scripts/` are not used by a run.

**D-82 — The ledger records three things, not one: a final run's search on
protected data, every validation, every holdout (audit finding 2).**
Only the look at the holdout left a line. A search on the real data, or a
search plus a look at the validation numbers, could be made, looked at,
deleted and repeated, and the committed ledger would show one clean run.
Now: a final run that begins the research of a part on protected data from
nothing writes a "research" line before its first log (continuing writes
none; starting again after removing the run writes another, which is the
point). Writing `validation.json` writes a "validation" line with the hash of
the file, before the file. The holdout line is unchanged. Stored validation
results are used only if they are the file their line recorded; since the
holdout stage reads each run's selection from that file, a selection edited
by hand after validation is now refused (it was not checked before; the audit
had not listed this). A final run on protected data refuses `--out` and
`--ledger`: it has one place and one ledger. One file, three kinds of line,
in the order things happened; "the number of lines" in older text means the
number of holdout lines. *What it still does not do:* an exploratory
`benchmark` without `--final`, and `search`, on protected data are research
only and leave no committed line; and nothing stops someone from deleting a
line. The ledger makes an honest account easy to give and a dishonest one
visible in git, no more.

**D-83 — The final run is archived in results/: every equal-budget attempt
log, and the running times of the long runs (audit finding 9).**
D-80 kept the freeze manifest out of git and planned only its hash for
`results/`. But the model's replies and the clock readings exist once: with
`runs/` gone nobody could check a log against the freeze or redo the
time-matched cut. `phantom-alpha archive <run>` writes, into
`results/<run>/`: the attempt logs of the runs with the common budget,
gzip-compressed, byte for byte the logs the freeze hashed; the running time
of each long run at the end of each attempt (whole microseconds, stored as
steps); and an index holding the manifest with each candidate list replaced
by its length and one hash, so a long run made again from its seed can be
checked too. Measured on existing logs: 18 to 29 kB per compressed 40-attempt
LLM log, about 3 kB per ten random attempts, 2.3 bytes per long-run attempt;
for the final run about 0.9 MB of logs and 1.5 MB of times, roughly 2.4 MB in
all (an estimate until the run exists). The random runs' logs go in although
only the LLM logs were asked for: they are small and make the whole
equal-budget comparison checkable from `results/` alone. Not archived: the
long runs' logs (about 47 MB each; everything in them but the times follows
from the seed) and the full manifest (D-80 stands).

**D-84 — The run header records Python, numpy and the platform (audit
finding 10).**
The lockfile and uv pin them, so they should be what the commit says; now it
can be read off a result, and a run is not continued in another environment.
The demo records none, for the reason it records no commit: its files are
the same on every machine. A header without the field is written exactly as
before, so older logs keep their hash. *Consequence to know:* an update of
macOS between two sessions changes the platform text, and an interrupted run
could then not be continued.

**D-85 — Two comparisons are primary; the other twenty are descriptive
(Oriol, 2026-11-16, before any result; audit finding 3).**
Primary: each LLM system against random search with the same budget, on the
market part. Everything else the report computes (the two agents against
each other, every system against the baselines, both time-matched
comparisons, and all eleven on the control part) describes the result and
supports no claim on its own. The report's numbers do not change: it already
states how many comparisons it makes and how many would exclude zero by
chance. (The audit said the page had no such statement; it has, in
`report.py`. What was missing was naming the primary ones in advance.)

**D-86 — What the audit asked to be written down, without a change to any
number (findings 4 to 8).**
*The holdout is inside the model's training period.* 2021 to 2025 is out of
sample for the search and not for the model's priors: it has read about those
years, random search has not. A win on the market part alone cannot separate
skill from that. The control part, where there is nothing to remember, is the
answer to this confound; the README says so. *Volatility identifies asset
classes.* The language cannot name an asset, but in a universe with one fund
per asset class "the three calmest" is nearly always the bond funds. *The
time-matched comparison keeps the shortlist of 5* (D-72): out of tens of
thousands of candidates those five are the most selected-for on research and
will often be variants of one idea, so this comparison tests the same rule on
a larger search, not the best a longer random search could do. *Timing.* The
audit's "about 970 s for 40,000 attempts" was a linear extrapolation from the
pilot's 8,000 and wrong: later attempts are cheaper because more are
duplicates (7,500 in 188 s, 40,000 in 822 s, measured); the pilot agrees with
that curve and the configuration's figure stands. The test whose name claimed
the budget is "long enough" is renamed for what it checks. *The sampler draws
from part of the language.* A constant appears only as a second operand and
never alone; an agent may write one anywhere. Every such strategy is valid
and most have an equivalent the sampler can draw, but "the same search space"
means the same language and validator, not the same reachable set. *Control
wording.* Buy and hold starts in equal weights and drifts; a strategy with a
constant score holds all ten assets rebalanced, which is equal weights
itself. Measured on 100 development markets
(`docs/measurements/control_equal_weight_2026-11-16.txt`): its Sharpe minus
buy and hold's is +0.002 with a standard error of 0.005, so "nothing truly
beats buy and hold" holds to that precision, and the audit's "slightly above"
was not supported. About 4% of sampled strategies are of this kind, so most
runs contain one. *Seed overlaps.* The reference uses run seeds 0 to 199,
which include 101 to 108 and the development seeds: on other markets, so no
result repeats, but the proposed strategies do. Attempt 1 of the two agents
sends the same request for a given seed, in both parts.

**D-87 — The false pass the code computed is not the one PLAN.md 8.6
pre-registered; the frozen numbers stay, the README states both (Oriol,
2026-11-17, after the M10 review).**
PLAN.md 8.6 fixed the false-pass rate as the share of seeds in which the
selected strategy *also* beats buy and hold on the holdout, that is on
research and on the holdout. `bench/analysis.py` (`control_summary`) counts
every holdout win over buy and hold, with or without phantom alpha, and its
docstring says so ("the same on the HOLDOUT"). The plan's wording and the code
were never compared before the run; the M10 review found the difference. Under
the plan's definition the counts would be 0 (not 2) of 8 for random search, 4
(the same) for the LLM agent, 2 (not 3) for the agent with reflection, 2 and 3
(the same) for the two time-matched cuts, and 56 (not 75) of 200 for the
reference. Decision: the frozen numbers are kept, because nothing changes after
the holdout (CLAUDE.md, rule 7), and no code changes. The README states the
definition the code used, says that it differs from the pre-registered one,
and shows the pre-registered counts beside the frozen ones, marked as a
recount: for the benchmark's systems from the per-seed Sharpe ratios in
`report.json`, for the reference from the run's `control_analysis.json`
(`report.json` does not hold the reference market by market). So that the
recount can be checked from the repository, that file is copied byte for
byte into `results/benchmark-v1/control_analysis.json` (69,645 bytes, SHA-256
`f6c2cc2d…`; not compressed, being far below 5 MB); the original stays in
`runs/final/benchmark-v1/`. A later version that wants the conditional rate
computes it as a new number in a new experiment. In the same review the
README's wording was aligned with the report and with PROTOCOL.md: claims
from descriptive comparisons are labelled as such, the two verdicts that
depend on the block length are marked, and market and control numbers are
given separately where they differ. No number of the report changed.
