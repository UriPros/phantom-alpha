"""Layer 1: the backtesting engine, the trusted core of the project.

The one rule everything here obeys (PLAN.md section 6.1):

    features in row t use prices up to the close of day t;
    a decision is made after the close of day t;
    it is executed at the open of day t + 1;
    costs are charged on what is traded.

Strategies and baselines only ever produce a matrix of target weights whose row
t is the decision made after the close of day t. The shift from "decided at
close t" to "traded at open t + 1" happens in exactly one place:
backtest.run_backtest. One place to get it right, one place to test (D-11).

This layer imports only the data layer and the metrics.
"""
