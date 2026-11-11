"""Command-line entry point: the `phantom-alpha` command.

Each milestone adds its own subcommand here (PLAN.md section 10). A subcommand
is only added once the code behind it exists, so `--help` never lists something
that does not work.

Time assumptions: none. This module only parses arguments and calls into the
layers below.
"""

import argparse
from collections.abc import Sequence

from phantom_alpha import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser. Kept separate from main() so tests can inspect it."""
    parser = argparse.ArgumentParser(
        prog="phantom-alpha",
        description="Benchmark of LLM research agents against a leakage-free backtesting engine.",
    )
    # action="version" prints the string and exits with status 0.
    parser.add_argument("--version", action="version", version=f"phantom-alpha {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the process exit status (0 = success).

    `argv` is the argument list without the program name. `None` (the default)
    means "read the real command line", which is what the installed command
    does; tests pass a list instead. `Sequence[str] | None` is the type-hint
    way of writing "a list of strings or null".
    """
    parser = build_parser()
    parser.parse_args(argv)
    # No subcommands exist yet, so the only useful thing to do is show the help.
    parser.print_help()
    return 0


# True only when this file is run directly (python -m phantom_alpha.cli), not
# when it is imported. It is Python's equivalent of `public static void main`.
if __name__ == "__main__":
    raise SystemExit(main())
