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

from phantom_alpha.agents.llm import (
    LLMError,
    LLMResponse,
    LLMUnavailableError,
    Message,
    PromptTooLongError,
)
from phantom_alpha.agents.llm_config import LLMConfig
from phantom_alpha.agents.types import Clock

# How many characters of prompt one token stands for, at least. Used to refuse
# an over-long prompt before sending it. Measured on the real prompts in M6.
CHARS_PER_TOKEN = 2.5
# Tokens set aside for what the server adds around the messages (role markers).
CONTEXT_MARGIN_TOKENS = 64
CONNECT_TIMEOUT_S = 5.0


NANOSECONDS = 1e9  # the server reports its durations in nanoseconds


def _error_text(reply: httpx.Response) -> str:
    """The server's own error message, if it sent one."""
    try:
        data = reply.json()
    except ValueError:
        return reply.text[:200]
    if isinstance(data, dict) and isinstance(data.get("error"), str):
        return str(data["error"])
    return reply.text[:200]


class OllamaClient:
    def __init__(
        self,
        config: LLMConfig,
        clock: Clock,
        sleep: Callable[[float], None],
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """`transport` replaces the network in tests; None means a real connection."""
        self._config = config
        self._clock = clock
        self._sleep = sleep
        self._settings: dict[str, object] | None = None
        self._http = httpx.Client(
            base_url=config.host,
            # Up to timeout_s for the reply, but only a few seconds to connect:
            # a local server either answers at once or is not there.
            timeout=httpx.Timeout(config.timeout_s, connect=CONNECT_TIMEOUT_S),
            trust_env=False,  # ignore HTTP_PROXY and the like: nothing goes through a proxy
            transport=transport,
        )

    def _unreachable(self, error: Exception) -> LLMUnavailableError:
        return LLMUnavailableError(
            f"the Ollama server at {self._config.host} cannot be reached ({error}). "
            "Start it with: ollama serve"
        )

    def settings(self) -> dict[str, object]:
        """Model name and digest, server version, host and the request settings.

        Asks the server (once; the answer is kept). Raises LLMUnavailableError
        if the server cannot be reached, does not have the model, or reports
        it as a remote model.
        """
        if self._settings is not None:
            return self._settings
        config = self._config
        try:
            version = self._http.get("/api/version").json()["version"]
            models = self._http.get("/api/tags").json()["models"]
        except httpx.HTTPError as error:
            raise self._unreachable(error) from error
        except (ValueError, KeyError, TypeError) as error:
            raise LLMUnavailableError(
                f"the server at {config.host} did not answer like an Ollama server"
            ) from error

        entry = None
        for model in models:
            if isinstance(model, dict) and config.model in (model.get("name"), model.get("model")):
                entry = model
        if entry is None:
            raise LLMUnavailableError(
                f"the model {config.model} is not installed on the Ollama server at {config.host}"
            )
        if entry.get("remote_host") or entry.get("remote_model"):
            raise LLMUnavailableError(
                f"the server reports {config.model} as a remote model, run on another "
                "machine; only local models are allowed"
            )
        self._settings = {
            "model": config.model,
            "digest": str(entry.get("digest", "")),
            "ollama_version": str(version),
            "host": config.host,
            "num_ctx": config.num_ctx,
            "think": False,
            "keep_alive": config.keep_alive,
            "timeout_s": config.timeout_s,
            "retries": config.retries,
        }
        return self._settings

    def prompt_limit(self, max_tokens: int) -> int:
        """(num_ctx - max_tokens - CONTEXT_MARGIN_TOKENS) * CHARS_PER_TOKEN, as a whole number."""
        return int((self._config.num_ctx - max_tokens - CONTEXT_MARGIN_TOKENS) * CHARS_PER_TOKEN)

    def _wall(self, started: float) -> float:
        return round(self._clock.seconds() - started, 6)

    def chat(
        self,
        messages: Sequence[Message],
        *,
        seed: int,
        temperature: float,
        json_mode: bool,
        max_tokens: int,
    ) -> LLMResponse:
        config = self._config
        prompt_chars = sum(len(message.content) for message in messages)
        limit = self.prompt_limit(max_tokens)
        if prompt_chars > limit:
            raise PromptTooLongError(
                f"a prompt of {prompt_chars:,} characters does not fit: with {max_tokens} "
                f"tokens for the reply the limit is {limit:,} characters"
            )
        body: dict[str, object] = {
            "model": config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,  # one complete answer, not a stream of pieces
            "think": False,  # decision D-5
            "keep_alive": config.keep_alive,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_ctx": config.num_ctx,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            body["format"] = "json"

        started = self._clock.seconds()
        tries_allowed = config.retries + 1
        problem = ""
        for attempt in range(1, tries_allowed + 1):
            try:
                reply = self._http.post("/api/chat", json=body)
            # The order matters: ConnectError and the timeouts are both kinds
            # of TransportError, so the general case comes last.
            except httpx.ConnectError as error:
                raise self._unreachable(error) from error
            except httpx.TimeoutException:
                problem = f"no reply within {config.timeout_s:g} s"
            except httpx.TransportError as error:
                problem = f"the connection failed ({type(error).__name__}: {error})"
            else:
                if 400 <= reply.status_code < 500:
                    # Unknown model, malformed request: the next call would fail too.
                    raise LLMUnavailableError(
                        f"the Ollama server refused the request (status {reply.status_code}): "
                        f"{_error_text(reply)}"
                    )
                if reply.status_code != 200:
                    problem = f"the server answered with status {reply.status_code}"
                else:
                    outcome = self._read(reply, attempt, started, max_tokens)
                    if isinstance(outcome, LLMResponse):
                        return outcome
                    problem = outcome
            if attempt < tries_allowed:
                self._sleep(float(2 ** (attempt - 1)))  # 1, 2, 4, ... seconds
        raise LLMError(problem, tries=tries_allowed, timing={"wall_s": self._wall(started)})

    def _read(
        self, reply: httpx.Response, tries: int, started: float, max_tokens: int
    ) -> LLMResponse | str:
        """Turn a 200 answer into a response, or say what is wrong with it."""
        try:
            data = reply.json()
        except ValueError:
            return "the server's answer is not JSON"
        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            return "the server's answer holds no message"
        if not content.strip():
            return "empty reply"

        def number(field: str) -> float:
            value = data.get(field, 0)
            return float(value) if isinstance(value, (int, float)) else 0.0

        timing = {
            "wall_s": self._wall(started),
            "total_s": number("total_duration") / NANOSECONDS,
            "load_s": number("load_duration") / NANOSECONDS,
            "prompt_eval_s": number("prompt_eval_duration") / NANOSECONDS,
            "eval_s": number("eval_duration") / NANOSECONDS,
            # Not a clock reading, but like one it depends on what the server
            # happened to have in memory, not on the request.
            "cached_prompt_tokens": number("prompt_eval_cached_count"),
        }
        prompt_tokens = int(number("prompt_eval_count"))
        if prompt_tokens + max_tokens > self._config.num_ctx:
            # Trying again would send the same prompt: fail the call now.
            raise LLMError(
                f"the prompt took {prompt_tokens:,} tokens; with {max_tokens} for the reply "
                f"that is more than the context window of {self._config.num_ctx:,}, so the "
                "prompt may have been cut",
                tries=tries,
                timing={"wall_s": timing["wall_s"]},
            )
        return LLMResponse(
            text=content,
            prompt_tokens=prompt_tokens,
            output_tokens=int(number("eval_count")),
            done_reason=str(data.get("done_reason", "")),
            tries=tries,
            timing=timing,
        )

    def close(self) -> None:
        self._http.close()
