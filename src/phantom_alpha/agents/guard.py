"""The anonymization guard: nothing that identifies the data may reach the model.

The agents are told that there are N anonymous assets and numbered days. They
are never shown a ticker, an asset name, a calendar date or a price (PLAN.md
section 7.5, decision D-10). This module makes that a check instead of a
promise. Every outgoing prompt goes through `check_prompt`, which raises if
the text contains:

  - a name from `names` (the tickers of the universe and the asset names of
    the panel in use), in any case, as a whole word;
  - a four-digit year from 1900 to 2099;
  - the name of a month. "May" counts only with a capital letter next to a
    number ("May 5", "5 May"), because "may" is also an ordinary word.
    Three-letter abbreviations are not checked.

Text written by the model itself comes back into later prompts: its notes, its
invalid replies, the validator's messages that quote its keys. The model can
write "SPY" or "2008" there on its own. Such text is passed through `redact`
before it is used, which replaces exactly what the guard would object to. So
when the guard fires, the leak is in text that this project wrote, which is a
bug to fix and not something to clean up quietly.

What the guard cannot do: stop a model from recognising famous strategies. The
language it writes in cannot name an asset, which is the stronger protection.
"""

from collections.abc import Sequence

REMOVED = "[removed]"


class PromptLeakError(Exception):
    """An outgoing prompt holds something that could identify the data."""


def find_leaks(text: str, names: Sequence[str]) -> list[str]:
    """Every piece of `text` the guard objects to, as written, in order of appearance."""
    raise NotImplementedError


def check_prompt(text: str, names: Sequence[str]) -> None:
    """Raise PromptLeakError if `text` contains anything find_leaks reports."""
    raise NotImplementedError


def redact(text: str, names: Sequence[str]) -> tuple[str, int]:
    """`text` with every such piece replaced by "[removed]", and how many were replaced."""
    raise NotImplementedError
