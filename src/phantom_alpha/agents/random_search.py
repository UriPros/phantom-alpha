"""Random search: the baseline every LLM agent is measured against.

It proposes the strategies drawn by the versioned sampler of the language
(dsl/sample.py), one after the other, and never looks at a result. Random
search with seed s and a budget of n attempts is exactly the first n draws of
`sample_strategy(random.Random(s))`.

It goes through the same loop as the agents, so its strategies are validated,
checked for duplicates, backtested, scored and logged by the same code.
"""

from collections.abc import Sequence

from phantom_alpha.agents.types import Feedback, Proposal
from phantom_alpha.dsl.sample import SAMPLER_VERSION

SYSTEM_NAME = "random"


def random_settings() -> dict[str, object]:
    """The settings recorded in the run header for this proposer."""
    return {"sampler_version": SAMPLER_VERSION}


class RandomProposer:
    """Proposes the draws of one random stream, in order.

    The proposal for attempt number k is the k-th draw of the stream, whatever
    the history contains: only its length is used. After an interruption a new
    RandomProposer with the same seed first skips the draws that were already
    used, so the resumed run continues with the same strategies.
    """

    def __init__(self, seed: int) -> None:
        raise NotImplementedError

    def propose(self, history: Sequence[Feedback]) -> Proposal:
        """The next draw. Raises ValueError if `history` is shorter than the
        number of proposals this object has already made."""
        raise NotImplementedError
