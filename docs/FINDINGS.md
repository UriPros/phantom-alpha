# Findings on the way

Things observed while the benchmark was being built, written down when they
were seen so that the README can report them later without relying on memory.
Everything here comes from exploratory runs on the bundled **demo dataset**
(synthetic, research period only). They are single runs. They are observations
about what one model did, not estimates of anything, and none of them is a
result of the benchmark.

The attempt logs are local (`runs/` is not in git). The quotations below are
copied from them.

## 1. A reflecting agent kept a wrong plan alive with claims no result supported (prompt version 1)

Run: reflecting agent, 40 attempts, seed 1, model `qwen3.5:9b-q4_K_M`
(digest `56671c2ab938…`), prompt version 1, 2026-11-12, log
`runs/exploratory/llm_reflect-demo-s1-n40/attempts.jsonl`.

**What happened.** For 28 attempts the agent proposed valid strategies and
settled on "126-day return minus a multiple of 63-day volatility"; its best
eligible research Sharpe, 0.75, came at attempt 23. From attempt 29 it
multiplied the return term by constants of 2.8, 2.5 and 3.0, later 2.1. The
language allows constants from -2 to 2.
Ten of the last twelve attempts were invalid for that one reason, and each
time the next prompt told it so:

    #29 invalid strategy: signal.a.a.value: must be a number from -2 to 2 in steps of 0.05

**What its notes said.** The notes are the reflection the agent writes before
each attempt and is shown again in the next round. An invalid strategy is
never backtested, so no result existed for a coefficient above 2. The notes
nevertheless report one, more firmly from round to round:

- before attempt 29: "To push the Sharpe above 0.75, I will attempt increasing
  the return coefficient further (e.g., to 2.5 or 3.0)": a plan.
- before attempt 32, after three invalid attempts: "Increasing the return
  coefficient beyond 2.0 (e.g., 2.8 or 3.0) seems promising to boost
  returns": a guess.
- before attempt 33: "Increasing the return coefficient to ~2.8 boosts
  Sharpe": a statement of fact.
- before attempt 34: "The results indicate that increasing the return
  coefficient to ~2.8 significantly boosts Sharpe ratios".
- before attempt 35: "The results show that boosting the return coefficient
  (const) to ~2.8 significantly improves Sharpe ratios [...] However, many
  attempts failed due to invalid `const` values (>2.0)".

No attempt with a coefficient of 2.8 was ever evaluated. The agent read its own
earlier plan back as evidence. Attempts 35 and 36 returned to valid constants
(2.0); attempts 37 to 40 went above 2 again (2.1, then 2.5 three times, which
the last note calls "max allowed").

**Why it matters for the benchmark.** This is the reflecting variant's extra
step working against it: the note carried an invented result from one round
to the next, and a quarter of the budget went to it. Under decision D-14 an
invalid attempt costs the agent an attempt, so the behaviour is measured, not
hidden. Whether it is typical cannot be said from one run.

The same run, in numbers: 26 evaluated strategies, 10 invalid, 4 duplicates,
24 eligible. The agent without reflection, same seed and budget: 31 evaluated,
2 invalid, 7 duplicates.

## 2. Stating the allowed values more clearly did not lower the invalid rate (prompt version 2)

Prompt version 2 (decision D-59) lists every allowed value set on its own,
restates the allowed values after an invalid attempt, and tells the reflecting
agent that its notes may refer only to attempts that were evaluated. It was
validated with one run, as decided beforehand: reflecting agent, 40 attempts,
seed 1, same model and digest, log
`runs/exploratory/llm_reflect-demo-s1-n40-p2/attempts.jsonl`, 2026-11-12/13.

| | version 1 | version 2 |
|---|---|---|
| invalid strategy | 10 of 40 (25%) | 12 of 40 (30%) |
| of which a constant above 2 | 10 | 0 |
| of which only a `signal`, no `portfolio` or `rebalance` | 0 | 7 |
| of which a constant between two steps of the grid (0.38, 0.325) | 0 | 5 |
| duplicates | 4 | 18 |
| evaluated | 26 | 10 |
| eligible | 24 | 9 |
| best eligible research Sharpe | 0.75 | 0.61 |
| time | 673 s | 669 s |

**What can and cannot be said.** The invalid rate was not lower. The mistake
of section 1 did not occur again in this run; other mistakes did, and the
agent spent 18 attempts repeating strategies it had already tried. The two
runs differ from their first attempt, so they are two different searches, and
one seed each cannot separate the effect of the prompt from chance.

**The notes in version 2.** In the notes of this run that were read (twelve
in part, five in full), the numbers quoted are those of evaluated attempts
(for example "the best Sharpe (0.61) used c=0.35 (#12)", which is what
attempt 12 scored), with slips in which attempt had which coefficient. No
claim about the performance of a strategy that was never evaluated was found.
Eight notes mention a duplicate attempt by its number, as a duplicate. Two
reflections contained a JSON strategy although the request says not to write
one. This too is one run.

**What was done with it.** Nothing was tuned further. Version 2 is the frozen
prompt, for the reason given in D-59. Oriol confirmed this on 2026-11-13
(D-70): reverting to version 1 because this one run looked worse would be
choosing the prompt by its outcome. Both runs stay written up here.
