"""Layer 3: the benchmark protocol (PLAN.md section 8).

    research -> freeze -> validation -> holdout

This is the only layer that ever holds a price from after the research period,
and the only one that computes a validation or holdout number. Nothing below
it imports it (tests/test_architecture.py), so no such number can reach the
research loop or a prompt through an import.
"""
