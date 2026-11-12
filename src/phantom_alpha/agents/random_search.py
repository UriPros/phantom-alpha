"""Random search: the baseline every LLM agent is measured against.

It proposes the strategies drawn by the versioned sampler of the language
(dsl/sample.py), one after the other, and never looks at a result. Random
search with seed s and a budget of n attempts is exactly the first n draws of
`sample_strategy(random.Random(s))`.

It goes through the same loop as the agents, so its strategies are validated,
checked for duplicates, backtested, scored and logged by the same code.
"""

import random
from collections.abc import Sequence

from phantom_alpha.agents.types import Feedback, Proposal
from phantom_alpha.dsl.sample import SAMPLER_VERSION, sample_strategy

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
        # random.Random uses the absolute value of an integer seed, so -1 and 1
        # would silently be the same run.
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"the seed must be a whole number, 0 or larger; got {seed!r}")
        # A generator of its own: nothing here touches Python's global random state.
        self._rng = random.Random(seed)
        self._drawn = 0  # how many strategies have been drawn from the stream

    def propose(self, history: Sequence[Feedback]) -> Proposal:
        """The next draw. Raises ValueError if `history` is shorter than the
        number of proposals this object has already made."""
        if len(history) < self._drawn:
            raise ValueError(
                f"the history holds {len(history)} attempts, but this proposer has "
                f"already made {self._drawn} proposals"
            )
        while self._drawn < len(history):
            # Resuming: these draws were proposed before the interruption.
            sample_strategy(self._rng)
            self._drawn += 1
        candidate = sample_strategy(self._rng)
        self._drawn += 1
        return Proposal(candidate=candidate)
