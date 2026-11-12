"""The prompts of the LLM agents, version 1.

Two messages per call:

    system   the task: what is tested and how, the objective, the eligibility
             limits, the budget, the strategy language (dsl.spec.spec_text, the
             same text the validator's tables generate) and the reply format.
             It is the same for every call of a run and is stored once, in the
             run header.
    user     the attempts made so far with their research-period results, the
             agent's notes if it is the reflecting variant, and the request.

Everything in a prompt comes from three places: fixed text in this file, the
settings of the run (TaskFacts), and Feedback objects, which carry
research-period results only. There is no other input, so there is no way for
a validation or holdout number, a date or an asset name to get in. The guard
(guard.py) checks every finished prompt all the same.

Text the model wrote (notes, invalid replies, validator messages quoting its
keys) is shortened and passed through guard.redact before it is shown again.

The prompt text is part of the experiment. Changing a sentence here changes
what the agents are told, so it needs a new PROMPT_VERSION; the version and
the hash of the system prompt are in every run header.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.agents.llm import Message
from phantom_alpha.agents.types import Feedback
from phantom_alpha.dsl.validate import JsonObject

PROMPT_VERSION = 1
NOTES_LIMIT = 800  # characters of the agent's notes that are carried to the next round
PROPOSED_LIMIT = 300  # characters of an invalid reply that are shown back
ERRORS_SHOWN = 3  # validator messages shown for one invalid strategy


@dataclass(frozen=True)
class TaskFacts:
    """What the prompt says about the task. All of it comes from the run's settings.

    n_assets     number of assets in the panel
    scored_days  length of the research period in trading days
    warmup_days  days before it, used only to fill the look-back windows
    n_attempts   the budget of the run
    cost_bps     cost per unit traded, in basis points
    rule         the eligibility limits
    """

    n_assets: int
    scored_days: int
    warmup_days: int
    n_attempts: int
    cost_bps: float
    rule: EligibilityRule


def system_prompt(task: TaskFacts) -> str:
    """The system message of a run."""
    raise NotImplementedError


def compact_strategy(canonical: JsonObject) -> str:
    """A canonical strategy as short JSON text, the way it is shown in the history.

    Keys that have their default value are left out (dsl_version, type,
    weighting "equal", min_score null, skip 0) and "op" comes first in every
    node. The text is still the same strategy: parsing it and taking the
    canonical hash gives the hash of `canonical`.
    """
    raise NotImplementedError


def clean_model_text(text: str, names: Sequence[str], limit: int) -> str:
    """Text written by the model, made fit to be shown again.

    Line breaks and runs of spaces become one space, the guard's objections
    are replaced by "[removed]", and what is longer than `limit` characters
    is cut and ends in "...".
    """
    raise NotImplementedError


def history_entries(history: Sequence[Feedback], names: Sequence[str]) -> list[str]:
    """One entry per attempt, oldest first: a line with the outcome and, where
    there is one, an indented line with the strategy.

        #1 ok, eligible: sharpe 0.74, cagr 10.9%, volatility 14.7%, max drawdown 22.3%, \
turnover 3.10, exposure 100%
           {"signal":{"op":"ret","window":252,"skip":21},"portfolio":{"k":3},"rebalance":{"every":21}}
        #2 ok, NOT eligible (max drawdown 37.10% is above the limit of 30%): sharpe ...
        #3 duplicate: the same strategy as #1
        #4 duplicate: holds the same positions as #1 on every day
        #5 invalid strategy: portfolio.k: must be a whole number from 1 to 5
        #6 invalid reply: the reply is not valid JSON: ...
        #7 no reply was received: ...
        #8 evaluation failed: ...

    An undefined metric is written "undefined".
    """
    raise NotImplementedError


def propose_messages(
    task: TaskFacts,
    history: Sequence[Feedback],
    notes: str | None,
    names: Sequence[str],
    max_chars: int,
) -> list[Message]:
    """The prompt asking for the strategy of attempt len(history) + 1.

    `notes` is the reflecting agent's text for this round, None otherwise.
    If the prompt would be longer than `max_chars`, the oldest attempts are
    left out, one at a time, and a line says how many. Raises ValueError if
    it does not fit even with no attempt shown, and PromptLeakError if the
    finished prompt does not pass the guard.
    """
    raise NotImplementedError


def reflect_messages(
    task: TaskFacts,
    history: Sequence[Feedback],
    previous_notes: str | None,
    names: Sequence[str],
    max_chars: int,
) -> list[Message]:
    """The prompt asking the agent what its results suggest, before attempt
    len(history) + 1. Same rules as propose_messages."""
    raise NotImplementedError


def parse_reply(text: str) -> tuple[object, str | None]:
    """The candidate strategy in a reply: (candidate, None), or (None, why not).

    The reply must be strict JSON (NaN and Infinity are refused). If it is an
    object with a "strategy" key, the candidate is that value; otherwise the
    candidate is the whole reply, so a bare strategy is accepted. Whether the
    candidate is a valid strategy is not decided here.
    """
    raise NotImplementedError
