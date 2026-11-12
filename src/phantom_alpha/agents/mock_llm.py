"""A stand-in for the language model: deterministic, offline, and able to misbehave.

It exists so that the whole research loop of the LLM agents can run in the
tests, in CI and in the offline demo, where there is no model server
(CLAUDE.md rule 5 allows exactly this mock). It is not a model of anything:
its strategies are draws of the language's sampler.

A reply is a pure function of the request (the messages and the seed). The
mock keeps no memory, so a resumed run gets the replies an uninterrupted run
would have got.

What it can be told to do wrong, each with a probability (MockFaults), to
exercise the paths a real model takes:
    invalid_json      a reply that is cut off in the middle
    invalid_strategy  valid JSON that is not a strategy of the language
    duplicate         the most recent strategy shown in the prompt, again
    error             no reply at all (raises LLMError)

For a request in JSON mode it answers {"rationale": ..., "strategy": ...};
otherwise (a reflection) it answers a sentence.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from phantom_alpha.agents.llm import LLMResponse, Message

MOCK_MODEL = "mock"
MOCK_VERSION = 1


@dataclass(frozen=True)
class MockFaults:
    """Probability of each kind of misbehaviour per strategy request. Their sum must be <= 1."""

    invalid_json: float = 0.0
    invalid_strategy: float = 0.0
    duplicate: float = 0.0
    error: float = 0.0

    def __post_init__(self) -> None:
        rates = (self.invalid_json, self.invalid_strategy, self.duplicate, self.error)
        if any(not 0.0 <= rate <= 1.0 for rate in rates) or sum(rates) > 1.0:
            raise ValueError(
                f"fault rates must be probabilities that add up to at most 1, got {rates}"
            )


NO_FAULTS = MockFaults()
# What the offline demo uses: every path of the loop shows up in a short run.
DEMO_FAULTS = MockFaults(invalid_json=0.1, invalid_strategy=0.1, duplicate=0.1, error=0.05)


class MockLLM:
    def __init__(self, faults: MockFaults = NO_FAULTS) -> None:
        raise NotImplementedError

    def chat(
        self,
        messages: Sequence[Message],
        *,
        seed: int,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
    ) -> LLMResponse:
        raise NotImplementedError

    def settings(self) -> dict[str, object]:
        """{"model": "mock", "mock_version": 1, "faults": {...}}"""
        raise NotImplementedError

    def prompt_limit(self, max_tokens: int) -> int:
        """The mock has no context window; a large fixed number."""
        raise NotImplementedError
