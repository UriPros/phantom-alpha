"""Layer 2, second half: the systems that search for strategies, and the loop they share.

    proposer --(a candidate strategy)--> research loop --(research metrics)--> proposer
                                              |
                                         attempt log

Every searching system (random search, the LLM agents) is a `Proposer`: an
object with one method, which is given the history of its run and returns the
next candidate. Everything else is shared code that no system can influence:
validation, duplicate detection, the backtest, the eligibility check, the
budget and the log. The systems are therefore measured in the same way by
construction (PLAN.md section 3).

The loop works on an evaluator that holds a panel ending where the research
period ends. Validation and holdout rows are not in the process at all.

This layer imports dsl, engine, data and metrics. It never imports bench.
"""
