"""The LLM agent as a proposer, with and without reflection.

Without reflection, one model call per attempt:
    propose   history of the run -> a strategy as JSON

With reflection, from the second attempt on, two calls per attempt:
    reflect   history + the notes of the previous round -> a short text: what
              the results suggest and what to try next
    propose   history + those notes -> a strategy as JSON

The first attempt has nothing to reflect on and makes one call in both
variants. The notes are the "critique carried between rounds" of PLAN.md
section 7.4. They are returned as Proposal.notes, stored in the log and handed
back through the history, so this object keeps no memory (decision D-48): what
it sends for attempt k depends only on its settings and on the history, and a
run that is interrupted continues exactly.

Seeds. The model's sampling seed for each call is fixed by the run's seed, the
attempt number and the position of the call in the attempt (call_seed), so
two runs with the same seed send the same requests in the same order.

Failures. An LLMError in either call ends the attempt as "llm_error"; a reply
that is not JSON ends it as "invalid_json". Both consume the attempt (D-14).
An LLMUnavailableError is not caught: the run stops.
"""

from collections.abc import Sequence

from phantom_alpha.agents.llm import LLMClient
from phantom_alpha.agents.prompts import TaskFacts
from phantom_alpha.agents.types import Feedback, Proposal

SYSTEM_LLM = "llm"
SYSTEM_LLM_REFLECT = "llm_reflect"
REFLECT_CALL = 0  # position of the reflect call within an attempt
PROPOSE_CALL = 1


def call_seed(run_seed: int, attempt: int, call_index: int) -> int:
    """The model's sampling seed for one call: run_seed * 100,000 + attempt * 10 + call_index.

    Distinct for every (run seed, attempt, call) and below 2**31 as long as
    0 <= run_seed < 20,000, 1 <= attempt < 10,000 and 0 <= call_index < 10;
    ValueError otherwise.
    """
    raise NotImplementedError


class LLMProposer:
    def __init__(
        self,
        client: LLMClient,
        task: TaskFacts,
        seed: int,
        reflect: bool,
        temperature: float,
        propose_max_tokens: int,
        reflect_max_tokens: int,
        names: Sequence[str],
    ) -> None:
        """`names` are the tickers and asset names the guard must keep out of every prompt."""
        raise NotImplementedError

    @property
    def system(self) -> str:
        """SYSTEM_LLM_REFLECT or SYSTEM_LLM: the name of the system in the run header."""
        raise NotImplementedError

    def settings(self) -> dict[str, object]:
        """The settings recorded in the run header: the client's own, the prompt
        version, the full system prompt and its hash, temperature and limits."""
        raise NotImplementedError

    def propose(self, history: Sequence[Feedback]) -> Proposal:
        raise NotImplementedError
