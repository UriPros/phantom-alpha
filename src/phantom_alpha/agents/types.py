"""What passes between a proposer and the research loop.

    Proposal   what a proposer hands to the loop: a candidate strategy, or the
               reason there is none, plus the accounting of its model calls;
    Feedback   what the loop tells the proposer about one earlier attempt;
    Proposer   the interface every searching system implements;
    Clock      where the loop gets the time from.

These are plain records (frozen dataclasses) and two interfaces. A `Protocol`
is a structural interface: any class that has the methods satisfies it, without
having to inherit from it or name it. It is the closest Python has to a Java
interface that classes implement implicitly.

Time: nothing here looks at prices. A Feedback carries research-period numbers
only; it has no field in which a validation or holdout number could travel.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.scoring import Score

# --- the possible outcomes of an attempt (PLAN.md section 8.4) ---------------------------
OK = "ok"  # a new valid strategy, evaluated on the research period
INVALID_JSON = "invalid_json"  # the model's reply could not be parsed as JSON
INVALID_STRATEGY = "invalid_strategy"  # parsed, but not a strategy of the language
DUPLICATE_CANONICAL = "duplicate_canonical"  # same strategy as an earlier attempt, respelled
DUPLICATE_BEHAVIOUR = "duplicate_behaviour"  # another formula holding the same positions
EVAL_ERROR = "eval_error"  # a valid strategy made the evaluation fail (should never happen)
LLM_ERROR = "llm_error"  # the model gave no usable reply (timeout, cut-off answer)
STATUSES = (
    OK,
    INVALID_JSON,
    INVALID_STRATEGY,
    DUPLICATE_CANONICAL,
    DUPLICATE_BEHAVIOUR,
    EVAL_ERROR,
    LLM_ERROR,
)
# The two outcomes a proposer itself can report, when it has no candidate to offer.
PROPOSER_FAILURES = (INVALID_JSON, LLM_ERROR)


@dataclass(frozen=True)
class ModelCall:
    """The accounting of one call to a language model. Random search makes none.

    purpose        "propose" or "reflect"
    prompt_sha256  SHA-256 of the exact text that was sent
    seed           the sampling seed given to the model
    tries          1, or more if the call had to be repeated
    prompt_tokens  as counted by the model server; None if the call failed
    output_tokens  likewise
    reply          the reply as raw text; None if the call failed
    error          why it failed; None if it did not
    timing         every clock reading about the call, in seconds ("wall_s" and
                   what the server reported). Kept apart from the rest, like
                   all clock readings in the log (see log.py).
    """

    purpose: str
    prompt_sha256: str
    seed: int
    tries: int
    prompt_tokens: int | None
    output_tokens: int | None
    reply: str | None
    error: str | None
    timing: Mapping[str, float]


@dataclass(frozen=True)
class Proposal:
    """What a proposer returns for one attempt.

    Normally `candidate` holds what the proposer offers as a strategy. It can
    be any value that came out of a JSON parser (a dict, a list, a string, a
    finite number, a boolean, None): deciding whether it is a valid strategy
    is the loop's job, not the proposer's.

    When the proposer could not obtain a candidate at all, `failure` says why
    (INVALID_JSON or LLM_ERROR) and `errors` holds the message. The attempt is
    consumed all the same (decision D-14).

    notes   text the proposer wants to be given back in later rounds (the
            reflection of the reflecting agent). It is stored in the log, so a
            proposer needs no memory of its own.
    calls   the model calls made for this attempt, in order.
    """

    candidate: object = None
    failure: str | None = None
    errors: tuple[str, ...] = ()
    notes: str | None = None
    calls: tuple[ModelCall, ...] = ()


@dataclass(frozen=True)
class Feedback:
    """What a proposer is told about one earlier attempt of its own run.

    attempt       1, 2, 3, ...
    status        one of STATUSES
    errors        the validator's or the model client's messages, if any
    proposed      the candidate as it was proposed (None if there was none)
    canonical     its canonical form, if it was a valid strategy
    metrics       the eight metrics over the RESEARCH period; only for status OK
    ineligible    why the strategy breaks the eligibility limits; () if it does not
    duplicate_of  the earlier attempt this one repeats, for the two duplicate statuses
    notes         the proposer's own notes from that attempt

    Research numbers only. The loop that builds these objects holds no data
    from after the research period (evaluator.py).
    """

    attempt: int
    status: str
    errors: tuple[str, ...]
    proposed: object
    canonical: JsonObject | None
    metrics: Score | None
    ineligible: tuple[str, ...]
    duplicate_of: int | None
    notes: str | None


class Proposer(Protocol):
    """A system that searches for strategies.

    `history` holds one Feedback per attempt already made in this run, oldest
    first, so `len(history) + 1` is the number of the attempt being asked for.

    The contract that makes an interrupted run resumable: what `propose`
    returns must depend only on the proposer's own settings (its seed, its
    model) and on `history`. A proposer keeps no other memory. After an
    interruption a new proposer is created with the same settings and is
    handed the history read back from the log.
    """

    def propose(self, history: Sequence[Feedback]) -> Proposal: ...


class Clock(Protocol):
    """Where the time comes from.

    The real clock is created in cli.py, the only module allowed to read it.
    Everything below receives a Clock as a parameter, so tests can pass a fake
    one and get the same log twice.
    """

    def utc_now(self) -> str:
        """The current time as an ISO 8601 text in UTC."""
        ...

    def seconds(self) -> float:
        """A reading in seconds that only ever grows; differences are durations."""
        ...
