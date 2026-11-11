"""Phantom Alpha: do local LLM agents find real alpha or phantom alpha?

The package is organised in layers (see PLAN.md section 3). Imports only point
downward: bench -> agents -> dsl -> engine -> data. `metrics` imports nothing
from the project. tests/test_architecture.py enforces this.
"""

# The single place where the version number lives. pyproject.toml reads it from
# here when the package is built, and the CLI prints it.
__version__ = "0.1.0"
