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

import re
from collections.abc import Sequence
from functools import lru_cache

REMOVED = "[removed]"

# "may" is missing on purpose: it is handled separately below.
MONTHS = (
    "january", "february", "march", "april", "june", "july",
    "august", "september", "october", "november", "december",
)  # fmt: skip

# The pieces below are regular expressions. The parts used:
#   (?<!X)  "not preceded by X"      (?!X)  "not followed by X"
#   (?<=X)  "preceded by X"          (?=X)  "followed by X"
#   (?i:..) "ignore case inside"     (?:a|b) "a or b"
# A year: 19xx or 20xx with no digit directly before or after it.
_YEAR = r"(?<![0-9])(?:19|20)[0-9]{2}(?![0-9])"
# A month name as a whole word, in any case.
_MONTH = r"(?i:(?<![A-Za-z])(?:" + "|".join(MONTHS) + r")(?![A-Za-z]))"
# "May" with a capital, with a number just before it ("5 May", "5th May") or just
# after it ("May 5", "May, 12").
_MAY = (
    r"(?:(?<=[0-9] )|(?<=[0-9](?:st|nd|rd|th) ))May(?![A-Za-z])"
    r"|(?<![A-Za-z])May(?=,? +[0-9])"
)


class PromptLeakError(Exception):
    """An outgoing prompt holds something that could identify the data."""


# lru_cache keeps the compiled pattern for each set of names, so it is built once per run.
@lru_cache(maxsize=32)
def _pattern(names: tuple[str, ...]) -> re.Pattern[str]:
    """One pattern matching everything the guard objects to, for these names."""
    parts = []
    if names:
        # re.escape makes every character of a name stand for itself ("BRK.B": a
        # real dot). Longer names first, so "SPYG" is not cut short at "SPY".
        escaped = sorted((re.escape(name) for name in names), key=len, reverse=True)
        # A name counts only as a whole word: no letter or digit on either side.
        parts.append(r"(?i:(?<![A-Za-z0-9])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9]))")
    parts += [_YEAR, _MONTH, _MAY]
    return re.compile("|".join(parts))


def find_leaks(text: str, names: Sequence[str]) -> list[str]:
    """Every piece of `text` the guard objects to, as written, in order of appearance."""
    return [match.group(0) for match in _pattern(tuple(names)).finditer(text)]


def check_prompt(text: str, names: Sequence[str]) -> None:
    """Raise PromptLeakError if `text` contains anything find_leaks reports."""
    leaks = find_leaks(text, names)
    if leaks:
        shown = ", ".join(repr(leak) for leak in leaks[:10])
        raise PromptLeakError(
            f"a prompt holds {len(leaks)} piece(s) of text that could identify the data: "
            f"{shown}. Nothing was sent."
        )


def redact(text: str, names: Sequence[str]) -> tuple[str, int]:
    """`text` with every such piece replaced by "[removed]", and how many were replaced."""
    # subn is "substitute and count": it returns the new text and the number of replacements.
    return _pattern(tuple(names)).subn(REMOVED, text)
