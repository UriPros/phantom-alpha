"""What a language model looks like to the rest of the project.

    LLMClient      the interface: one method that sends messages and returns a reply
    OllamaClient   the real one, talking to a local Ollama server (ollama.py)
    MockLLM        a deterministic stand-in for tests and the offline demo (mock_llm.py)

The proposer (llm_proposer.py) only knows the interface, so the whole research
loop runs unchanged with either.

Two kinds of failure, kept apart because they call for opposite reactions:

    LLMError             this one call produced nothing usable, even after its
                         retries: a timeout, an empty or malformed answer. The
                         attempt is consumed and logged as "llm_error", and the
                         run goes on (decision D-14).
    LLMUnavailableError  the model cannot be used at all: the server is not
                         running, the model is not installed, the request is
                         refused. Going on would burn the whole budget on
                         errors, so this is not caught: the run stops and is
                         continued later from its log.

Time: nothing here looks at prices.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Message:
    role: str  # "system" or "user"
    content: str


@dataclass(frozen=True)
class LLMResponse:
    """A reply of the model.

    text           what the model wrote
    prompt_tokens  size of the prompt as the server counted it
    output_tokens  size of the reply
    done_reason    "stop" if the model finished; "length" if it was cut off at
                   the output limit
    tries          1, or more if the call had to be repeated
    timing         clock readings and other values that depend on the state of
                   the machine, not on the request: "wall_s", the server's own
                   durations, the number of prompt tokens it had cached
    """

    text: str
    prompt_tokens: int
    output_tokens: int
    done_reason: str
    tries: int
    timing: Mapping[str, float]


class LLMError(Exception):
    """One call gave nothing usable. Carries how often it was tried and how long it took."""

    def __init__(self, message: str, tries: int, timing: Mapping[str, float]) -> None:
        super().__init__(message)
        self.tries = tries
        self.timing = timing


class LLMUnavailableError(Exception):
    """The model cannot be used at all (server down, model missing, request refused)."""


class PromptTooLongError(ValueError):
    """A prompt does not fit the model's context window. A bug in the caller:
    the proposer is responsible for building prompts that fit."""


class LLMClient(Protocol):
    def chat(
        self,
        messages: Sequence[Message],
        *,
        seed: int,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
    ) -> LLMResponse:
        """Send `messages`, return the reply.

        json_mode asks the server to constrain the reply to syntactically
        valid JSON. max_tokens is the limit on the length of the reply.
        Raises LLMError, LLMUnavailableError or PromptTooLongError.
        """
        ...

    def settings(self) -> dict[str, object]:
        """What identifies the model, for the run header: name, digest, server version, ..."""
        ...

    def prompt_limit(self, max_tokens: int) -> int:
        """The longest prompt, in characters, that is sure to fit together with a
        reply of `max_tokens` tokens."""
        ...


def prompt_sha256(messages: Sequence[Message]) -> str:
    """SHA-256 of a prompt: of the list of [role, content] pairs written as compact JSON."""
    pairs = [[message.role, message.content] for message in messages]
    text = json.dumps(pairs, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
