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

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from phantom_alpha.agents.llm import LLMError, LLMResponse, Message
from phantom_alpha.dsl.sample import sample_strategy
from phantom_alpha.dsl.validate import JsonObject, validate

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


REFLECTIONS = (
    "The eligible attempts so far use long windows. Next: vary the window and hold more assets.",
    "Frequent rebalancing costs too much. Next: rebalance less often and compare.",
    "Too little evidence so far. Next: try a risk-adjusted signal.",
)
CUT_OFF_REPLY = (
    '{"rationale": "a reply that was cut off", "strategy": {"signal": {"op": "ret", "win'
)


def _last_strategy_shown(messages: Sequence[Message]) -> JsonObject | None:
    """The most recent valid strategy in the prompt's history, or None.

    In the history each strategy is on a line of its own that starts with
    three spaces (prompts.history_entries).
    """
    for message in reversed(messages):
        for line in reversed(message.content.split("\n")):
            if not line.startswith("   {"):
                continue
            try:
                shown = json.loads(line)
            except ValueError:
                continue
            if isinstance(shown, dict) and validate(shown) == []:
                return shown
    return None


def _broken(strategy: JsonObject, rng: random.Random) -> JsonObject:
    """`strategy` with one thing wrong, of a kind a real model gets wrong."""
    kind = int(rng.random() * 3)
    if kind == 0:
        strategy["portfolio"]["k"] = 12  # more slots than the language allows
    elif kind == 1:
        strategy["rebalance"] = {"every": 30}  # not one of 1, 5, 21
    else:
        strategy["signal"] = {"op": "momentum", "window": 100}  # an operator that does not exist
    return strategy


class MockLLM:
    def __init__(self, faults: MockFaults = NO_FAULTS) -> None:
        self._faults = faults

    def _strategy_reply(self, messages: Sequence[Message], rng: random.Random) -> str:
        faults = self._faults
        draw = rng.random()
        # The interval [0, 1) is cut into one piece per fault, then the rest.
        if draw < faults.error:
            raise LLMError("mock model: no reply (planted failure)", tries=1, timing={})
        draw -= faults.error
        if draw < faults.invalid_json:
            return CUT_OFF_REPLY
        draw -= faults.invalid_json
        if draw < faults.invalid_strategy:
            broken = _broken(sample_strategy(rng), rng)
            return json.dumps({"rationale": "a planted mistake", "strategy": broken})
        draw -= faults.invalid_strategy
        if draw < faults.duplicate:
            shown = _last_strategy_shown(messages)
            if shown is not None:
                return json.dumps({"rationale": "the same idea again", "strategy": shown})
        return json.dumps({"rationale": "a draw of the sampler", "strategy": sample_strategy(rng)})

    def chat(
        self,
        messages: Sequence[Message],
        *,
        seed: int,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
    ) -> LLMResponse:
        # A generator made from the request's seed: the reply depends on the
        # request only, and nothing is remembered between calls.
        rng = random.Random(seed)
        if json_mode:
            text = self._strategy_reply(messages, rng)
        else:
            text = REFLECTIONS[int(rng.random() * len(REFLECTIONS))]
        prompt_chars = sum(len(message.content) for message in messages)
        return LLMResponse(
            text=text,
            prompt_tokens=max(1, prompt_chars // 4),  # a rough stand-in for a token count
            output_tokens=max(1, len(text) // 4),
            done_reason="stop",
            tries=1,
            timing={},
        )

    def settings(self) -> dict[str, object]:
        """{"model": "mock", "mock_version": 1, "faults": {...}}"""
        return {"model": MOCK_MODEL, "mock_version": MOCK_VERSION, "faults": asdict(self._faults)}

    def prompt_limit(self, max_tokens: int) -> int:
        """The mock has no context window; a large fixed number."""
        return 10_000_000
