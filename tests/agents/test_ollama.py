"""The Ollama client, tested without a server.

httpx lets a client be built on a "transport" that is a plain function: it
receives each request the client would send and returns the response. So the
real client code runs, unchanged, against replies written here: a good one, a
timeout, a refused connection, a server error, nonsense.

Acceptance of milestone M6 covered here: timeout and retry.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from phantom_alpha.agents.llm import (
    LLMError,
    LLMResponse,
    LLMUnavailableError,
    Message,
    PromptTooLongError,
)
from phantom_alpha.agents.llm_config import LLMConfig
from phantom_alpha.agents.ollama import CHARS_PER_TOKEN, CONTEXT_MARGIN_TOKENS, OllamaClient
from tests.agents.helpers import FakeClock

MODEL = "qwen3.5:9b-q4_K_M"
DIGEST = "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
MESSAGES = [Message("system", "You are a researcher."), Message("user", "Propose a strategy.")]

Handler = Callable[[httpx.Request], httpx.Response]


def config(**changes: Any) -> LLMConfig:
    values: dict[str, Any] = {
        "host": "http://127.0.0.1:11434",
        "model": MODEL,
        "temperature": 0.7,
        "num_ctx": 8192,
        "propose_max_tokens": 400,
        "reflect_max_tokens": 300,
        "timeout_s": 180.0,
        "retries": 2,
        "keep_alive": "30m",
    }
    return LLMConfig(**{**values, **changes})


def chat_reply(content: str = '{"strategy": {}}', **changes: Any) -> httpx.Response:
    """A reply of /api/chat with the fields this Ollama version sends (durations in nanoseconds)."""
    body: dict[str, Any] = {
        "model": MODEL,
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "total_duration": 12_500_000_000,
        "load_duration": 3_000_000,
        "prompt_eval_count": 1200,
        "prompt_eval_cached_count": 1100,
        "prompt_eval_duration": 4_000_000_000,
        "eval_count": 150,
        "eval_duration": 6_000_000_000,
    }
    return httpx.Response(200, json={**body, **changes})


def tags_reply(*models: dict[str, Any]) -> httpx.Response:
    listed = models or ({"name": MODEL, "model": MODEL, "digest": DIGEST},)
    return httpx.Response(200, json={"models": list(listed)})


class Server:
    """A stand-in server: answers /api/version and /api/tags, and for /api/chat
    plays `chat` (a list of responses or exceptions, one per request)."""

    def __init__(self, chat: list[httpx.Response | Exception] | None = None) -> None:
        self.chat = list(chat or [])
        self.requests: list[httpx.Request] = []
        self.tags: httpx.Response | Exception = tags_reply()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.16"})
        if request.url.path == "/api/tags":
            if isinstance(self.tags, Exception):
                raise self.tags
            return self.tags
        assert request.url.path == "/api/chat" and request.method == "POST"
        reply = self.chat.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def chat_requests(self) -> list[httpx.Request]:
        return [request for request in self.requests if request.url.path == "/api/chat"]


def client_for(server: Server, **changes: Any) -> tuple[OllamaClient, list[float]]:
    """A client talking to `server`, with a fake clock and a sleep that only takes notes."""
    sleeps: list[float] = []
    client = OllamaClient(
        config(**changes), FakeClock(), sleeps.append, transport=httpx.MockTransport(server)
    )
    return client, sleeps


def ask(client: OllamaClient, json_mode: bool = True, max_tokens: int = 400) -> LLMResponse:
    return client.chat(
        MESSAGES, seed=300_121, temperature=0.7, json_mode=json_mode, max_tokens=max_tokens
    )


# --- a good call -------------------------------------------------------------------------


def test_the_request_is_one_post_with_thinking_and_streaming_off() -> None:
    server = Server([chat_reply()])
    client, _sleeps = client_for(server)
    ask(client)

    (request,) = server.chat_requests
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:11434/api/chat"
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a researcher."},
            {"role": "user", "content": "Propose a strategy."},
        ],
        "stream": False,
        "think": False,  # decision D-5
        "format": "json",
        "keep_alive": "30m",
        "options": {"temperature": 0.7, "seed": 300_121, "num_ctx": 8192, "num_predict": 400},
    }


def test_a_plain_text_request_does_not_ask_for_json() -> None:
    server = Server([chat_reply("Shorter windows next.")])
    client, _sleeps = client_for(server)
    response = ask(client, json_mode=False, max_tokens=300)
    body = json.loads(server.chat_requests[0].content)
    assert "format" not in body
    assert body["options"]["num_predict"] == 300
    assert response.text == "Shorter windows next."


def test_the_reply_is_read_into_a_response() -> None:
    server = Server([chat_reply('{"strategy": {"signal": 1}}')])
    client, sleeps = client_for(server)
    response = ask(client)
    assert response == LLMResponse(
        text='{"strategy": {"signal": 1}}',
        prompt_tokens=1200,
        output_tokens=150,
        done_reason="stop",
        tries=1,
        timing={
            "wall_s": 0.25,  # the fake clock, read before and after: one step of 0.25 s
            "total_s": 12.5,  # the server's own figures, converted from nanoseconds
            "load_s": 0.003,
            "prompt_eval_s": 4.0,
            "eval_s": 6.0,
            "cached_prompt_tokens": 1100.0,
        },
    )
    assert sleeps == []


def test_a_reply_cut_off_at_the_limit_is_passed_on_as_such() -> None:
    server = Server([chat_reply('{"strategy": {"sig', done_reason="length", eval_count=400)])
    client, _sleeps = client_for(server)
    response = ask(client)
    assert response.done_reason == "length" and response.output_tokens == 400
    assert response.text == '{"strategy": {"sig'  # what to make of it is the proposer's job


# --- what the client reports about the model ---------------------------------------------


def test_the_settings_name_the_model_its_digest_and_the_server_version() -> None:
    server = Server()
    client, _sleeps = client_for(server)
    assert client.settings() == {
        "model": MODEL,
        "digest": DIGEST,
        "ollama_version": "0.40.16",
        "host": "http://127.0.0.1:11434",
        "num_ctx": 8192,
        "think": False,
        "keep_alive": "30m",
        "timeout_s": 180.0,
        "retries": 2,
    }
    asked = len(server.requests)
    client.settings()
    assert len(server.requests) == asked  # the server is asked once


def test_a_model_the_server_does_not_have_is_refused() -> None:
    server = Server()
    server.tags = tags_reply(
        {"name": "qwen3.5:4b-q4_K_M", "model": "qwen3.5:4b-q4_K_M", "digest": "d"}
    )
    client, _sleeps = client_for(server)
    with pytest.raises(LLMUnavailableError, match="not installed"):
        client.settings()


@pytest.mark.parametrize("field", ["remote_host", "remote_model"])
def test_a_model_the_server_runs_remotely_is_refused(field: str) -> None:
    # Whatever its name says: if the server reports that the model lives on
    # another machine, it is not a local model (CLAUDE.md rule 1).
    server = Server()
    entry = {"name": MODEL, "model": MODEL, "digest": DIGEST, field: "https://ollama.com"}
    server.tags = tags_reply(entry)
    client, _sleeps = client_for(server)
    with pytest.raises(LLMUnavailableError, match="remote"):
        client.settings()


def test_a_server_that_is_not_running_is_reported_with_what_to_do() -> None:
    server = Server()
    server.tags = httpx.ConnectError("connection refused")
    client, _sleeps = client_for(server)
    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        client.settings()


# --- retries -----------------------------------------------------------------------------


def test_a_timeout_is_tried_again() -> None:
    server = Server([httpx.ReadTimeout("no reply in time"), chat_reply()])
    client, sleeps = client_for(server)
    response = ask(client)
    assert response.tries == 2 and response.text == '{"strategy": {}}'
    assert len(server.chat_requests) == 2
    assert sleeps == [1.0]  # one second before the second try
    # The second try is the same request, with the same seed.
    assert server.chat_requests[0].content == server.chat_requests[1].content


def test_when_every_try_times_out_the_call_fails() -> None:
    server = Server([httpx.ReadTimeout("no reply in time")] * 3)
    client, sleeps = client_for(server)  # retries = 2: three tries in all
    with pytest.raises(LLMError, match="no reply within 180 s") as raised:
        ask(client)
    assert raised.value.tries == 3
    assert len(server.chat_requests) == 3
    assert sleeps == [1.0, 2.0]  # waits double; none after the last try
    assert raised.value.timing["wall_s"] > 0.0


def test_with_no_retries_one_timeout_is_the_end() -> None:
    server = Server([httpx.ReadTimeout("no reply in time"), chat_reply()])
    client, sleeps = client_for(server, retries=0)
    with pytest.raises(LLMError) as raised:
        ask(client)
    assert raised.value.tries == 1 and sleeps == [] and len(server.chat_requests) == 1


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(500, json={"error": "internal error"}),
        httpx.Response(503, text="busy"),
        httpx.ReadError("connection reset"),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.Response(200, text="this is not json"),
        httpx.Response(200, json={"done": True}),  # no message
        httpx.Response(200, json={"message": {"role": "assistant"}, "done": True}),  # no content
        httpx.Response(200, json=[1, 2, 3]),
    ],
    ids=[
        "500",
        "503",
        "read error",
        "disconnect",
        "not json",
        "no message",
        "no content",
        "a list",
    ],
)
def test_a_passing_failure_is_tried_again_and_then_succeeds(
    failure: httpx.Response | Exception,
) -> None:
    server = Server([failure, chat_reply()])
    client, sleeps = client_for(server)
    assert ask(client).tries == 2
    assert sleeps == [1.0]


def test_an_empty_reply_counts_as_a_failure() -> None:
    server = Server([chat_reply(""), chat_reply("   "), chat_reply("")])
    client, _sleeps = client_for(server)
    with pytest.raises(LLMError, match="empty reply"):
        ask(client)


# --- failures that are not worth trying again --------------------------------------------


def test_a_refused_connection_stops_at_once() -> None:
    server = Server([httpx.ConnectError("connection refused"), chat_reply()])
    client, sleeps = client_for(server)
    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        ask(client)
    assert len(server.chat_requests) == 1 and sleeps == []


def test_an_unknown_model_stops_at_once() -> None:
    reply = httpx.Response(404, json={"error": f"model '{MODEL}' not found"})
    server = Server([reply, chat_reply()])
    client, sleeps = client_for(server)
    with pytest.raises(LLMUnavailableError, match="not found"):
        ask(client)
    assert len(server.chat_requests) == 1 and sleeps == []


def test_a_request_the_server_rejects_stops_at_once() -> None:
    server = Server([httpx.Response(400, json={"error": "invalid options"}), chat_reply()])
    client, sleeps = client_for(server)
    with pytest.raises(LLMUnavailableError, match="invalid options"):
        ask(client)
    assert len(server.chat_requests) == 1 and sleeps == []


# --- the context window ------------------------------------------------------------------


def test_the_longest_prompt_that_is_sure_to_fit() -> None:
    client, _sleeps = client_for(Server())
    # (8192 - 400 - 64) tokens, each standing for at least CHARS_PER_TOKEN characters.
    assert client.prompt_limit(400) == int((8192 - 400 - CONTEXT_MARGIN_TOKENS) * CHARS_PER_TOKEN)
    assert client.prompt_limit(300) > client.prompt_limit(400)
    assert CONTEXT_MARGIN_TOKENS == 64


def test_a_prompt_that_does_not_fit_is_refused_before_anything_is_sent() -> None:
    server = Server([chat_reply()])
    client, _sleeps = client_for(server)
    limit = client.prompt_limit(400)
    fits = [Message("user", "x" * limit)]
    too_long = [Message("user", "x" * (limit + 1))]

    with pytest.raises(PromptTooLongError, match="does not fit"):
        client.chat(too_long, seed=1, temperature=0.7, json_mode=True, max_tokens=400)
    assert server.chat_requests == []  # Ollama would have cut it silently
    client.chat(fits, seed=1, temperature=0.7, json_mode=True, max_tokens=400)
    assert len(server.chat_requests) == 1


def test_a_prompt_the_server_may_have_cut_fails_the_call() -> None:
    # The server counted 7,900 prompt tokens; with 400 for the reply that is
    # more than the 8,192 of the context window, so the prompt may have been cut.
    server = Server([chat_reply(prompt_eval_count=7900), chat_reply()])
    client, sleeps = client_for(server)
    with pytest.raises(LLMError, match="may have been cut") as raised:
        ask(client)
    assert raised.value.tries == 1 and sleeps == []  # the same prompt again would not help
    # Exactly full is still fine: 7,792 + 400 = 8,192.
    server = Server([chat_reply(prompt_eval_count=7792)])
    client, _sleeps = client_for(server)
    assert ask(client).prompt_tokens == 7792


# --- nothing leaves the machine ----------------------------------------------------------


def test_a_proxy_in_the_environment_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    # httpx normally obeys HTTP_PROXY and friends. A proxy would see every
    # prompt, so the client must not use one.
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.setenv(name, "http://proxy.example:8080")
    server = Server([chat_reply()])
    client, _sleeps = client_for(server)
    ask(client)
    assert str(server.chat_requests[0].url) == "http://127.0.0.1:11434/api/chat"
    plain = OllamaClient(config(), FakeClock(), lambda seconds: None)  # no fake transport
    assert plain._http.trust_env is False
    plain.close()


def test_the_client_can_only_be_built_on_a_loopback_config() -> None:
    from phantom_alpha.data.config import ConfigError

    with pytest.raises(ConfigError, match="host"):
        config(host="https://ollama.com")
