"""The client of the local Ollama server.

One HTTP request per call: POST /api/chat with streaming off and thinking off
(decision D-5). The server address comes from an LLMConfig, which cannot hold
anything but a loopback address; proxies configured in the environment are
ignored, so a request cannot be routed elsewhere.

Before the first call the client asks the server what it runs (`settings`):
its version, and the digest of the model. A model the server does not have, or
one it reports as running remotely, is refused (LLMUnavailableError).

Retries. A timeout, a broken connection, a server error (5xx) or a reply that
cannot be read is tried again, `retries` times, waiting 1, 2, 4 ... seconds
in between. When all tries fail the call raises LLMError. A refused connection
(the server is not running), an unknown model (404) or a rejected request
(other 4xx) raises LLMUnavailableError at once.

Context window. Ollama cuts a prompt that does not fit `num_ctx` without
saying so. Two defences: before sending, a prompt longer than `prompt_limit`
characters is refused (PromptTooLongError); after the reply, if the prompt's
token count plus the output limit exceeds num_ctx the call fails (LLMError),
because the prompt may have been cut.

The clock and the sleep function are passed in: only cli.py reads the time.
"""

from collections.abc import Callable, Sequence

import httpx

from phantom_alpha.agents.llm import LLMResponse, Message
from phantom_alpha.agents.llm_config import LLMConfig
from phantom_alpha.agents.types import Clock

# How many characters of prompt one token stands for, at least. Used to refuse
# an over-long prompt before sending it. Measured on the real prompts in M6.
CHARS_PER_TOKEN = 2.5
# Tokens set aside for what the server adds around the messages (role markers).
CONTEXT_MARGIN_TOKENS = 64
CONNECT_TIMEOUT_S = 5.0


class OllamaClient:
    def __init__(
        self,
        config: LLMConfig,
        clock: Clock,
        sleep: Callable[[float], None],
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """`transport` replaces the network in tests; None means a real connection."""
        raise NotImplementedError

    def settings(self) -> dict[str, object]:
        """Model name and digest, server version, host and the request settings.

        Asks the server (once; the answer is kept). Raises LLMUnavailableError
        if the server cannot be reached, does not have the model, or reports
        it as a remote model.
        """
        raise NotImplementedError

    def prompt_limit(self, max_tokens: int) -> int:
        """(num_ctx - max_tokens - CONTEXT_MARGIN_TOKENS) * CHARS_PER_TOKEN, as a whole number."""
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

    def close(self) -> None:
        raise NotImplementedError
