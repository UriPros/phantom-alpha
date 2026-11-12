"""The mock model: deterministic, without memory, and able to misbehave on request."""

import json

import pytest

from phantom_alpha.agents.llm import LLMError, Message
from phantom_alpha.agents.mock_llm import (
    DEMO_FAULTS,
    MOCK_MODEL,
    NO_FAULTS,
    MockFaults,
    MockLLM,
)
from phantom_alpha.agents.prompts import parse_reply, propose_messages, reflect_messages
from phantom_alpha.dsl.canonical import canonical_hash, canonicalize
from phantom_alpha.dsl.validate import validate
from tests.agents.helpers import MOMENTUM, SHORT_TREND, TASK, TICKERS, dummy_feedback
from tests.agents.test_prompts import feedback


def first_prompt() -> list[Message]:
    """The prompt of the first attempt of a run: no history."""
    return propose_messages(TASK, [], None, TICKERS, 1_000_000)


def later_prompt() -> list[Message]:
    """A prompt whose history shows two strategies; the most recent one is SHORT_TREND."""
    history = [feedback(1), feedback(2, proposed=SHORT_TREND, canonical=canonicalize(SHORT_TREND))]
    return propose_messages(TASK, history, None, TICKERS, 1_000_000)


def ask(
    model: MockLLM, seed: int, messages: list[Message] | None = None, json_mode: bool = True
) -> str:
    prompt = first_prompt() if messages is None else messages
    return model.chat(prompt, seed=seed, temperature=0.7, json_mode=json_mode, max_tokens=400).text


def test_without_faults_every_reply_holds_a_valid_strategy() -> None:
    model = MockLLM()
    for seed in range(200):
        candidate, error = parse_reply(ask(model, seed))
        assert error is None
        assert validate(candidate) == []


def test_a_reply_has_the_format_the_agents_are_asked_for() -> None:
    reply = json.loads(ask(MockLLM(), 1))
    assert sorted(reply) == ["rationale", "strategy"]
    assert isinstance(reply["rationale"], str)


def test_a_reply_depends_only_on_the_request() -> None:
    first, second = MockLLM(), MockLLM()
    assert ask(first, 7) == ask(second, 7)
    # No memory: asking other things in between changes nothing.
    for seed in (1, 2, 3):
        ask(first, seed)
    assert ask(first, 7) == ask(second, 7)
    replies = {ask(first, seed) for seed in range(30)}
    assert len(replies) > 20  # different seeds, different strategies


def test_the_response_carries_token_counts_and_no_clock_reading() -> None:
    response = MockLLM().chat(
        first_prompt(), seed=1, temperature=0.7, json_mode=True, max_tokens=400
    )
    assert response.prompt_tokens > 0 and response.output_tokens > 0
    assert response.done_reason == "stop" and response.tries == 1
    assert response.timing == {}  # the mock has no clock


def test_a_reflection_request_gets_a_sentence_not_json() -> None:
    messages = reflect_messages(TASK, [dummy_feedback(1)], None, TICKERS, 1_000_000)
    text = ask(MockLLM(DEMO_FAULTS), 5, messages, json_mode=False)
    assert text and not text.lstrip().startswith("{")
    assert ask(MockLLM(DEMO_FAULTS), 5, messages, json_mode=False) == text


def test_planted_invalid_json() -> None:
    model = MockLLM(MockFaults(invalid_json=1.0))
    for seed in range(20):
        candidate, error = parse_reply(ask(model, seed))
        assert candidate is None and error is not None


def test_planted_invalid_strategies() -> None:
    model = MockLLM(MockFaults(invalid_strategy=1.0))
    for seed in range(20):
        candidate, error = parse_reply(ask(model, seed))
        assert error is None  # it is JSON
        assert validate(candidate) != []  # but not a strategy


def test_a_planted_duplicate_repeats_the_most_recent_strategy_in_the_prompt() -> None:
    model = MockLLM(MockFaults(duplicate=1.0))
    candidate, error = parse_reply(ask(model, 3, later_prompt()))
    assert error is None
    assert canonical_hash(candidate) == canonical_hash(SHORT_TREND) != canonical_hash(MOMENTUM)  # type: ignore[arg-type]
    # With nothing to repeat it proposes a new strategy.
    candidate, error = parse_reply(ask(model, 3))
    assert error is None and validate(candidate) == []


def test_a_planted_failure_raises_the_error_a_real_client_would() -> None:
    model = MockLLM(MockFaults(error=1.0))
    with pytest.raises(LLMError) as raised:
        ask(model, 1)
    assert raised.value.tries >= 1


def test_faults_happen_about_as_often_as_asked() -> None:
    model = MockLLM(DEMO_FAULTS)
    counts = {"error": 0, "invalid_json": 0, "invalid_strategy": 0, "valid": 0}
    for seed in range(4000):
        try:
            candidate, error = parse_reply(ask(model, seed))
        except LLMError:
            counts["error"] += 1
            continue
        if error is not None:
            counts["invalid_json"] += 1
        elif validate(candidate):
            counts["invalid_strategy"] += 1
        else:
            counts["valid"] += (
                1  # includes the planted duplicates, which a first prompt cannot show
            )
    # DEMO_FAULTS: 10% invalid JSON, 10% invalid strategy, 5% failures. With
    # 4,000 draws the standard error of a 10% share is 0.5 percentage points.
    assert 0.08 < counts["invalid_json"] / 4000 < 0.12
    assert 0.08 < counts["invalid_strategy"] / 4000 < 0.12
    assert 0.035 < counts["error"] / 4000 < 0.065


def test_the_settings_recorded_for_a_mock_run() -> None:
    assert MOCK_MODEL == "mock"
    assert MockLLM().settings() == {
        "model": "mock",
        "mock_version": 1,
        "faults": {"invalid_json": 0.0, "invalid_strategy": 0.0, "duplicate": 0.0, "error": 0.0},
    }
    assert MockLLM(DEMO_FAULTS).settings()["faults"] == {
        "invalid_json": 0.1,
        "invalid_strategy": 0.1,
        "duplicate": 0.1,
        "error": 0.05,
    }
    assert NO_FAULTS == MockFaults()


def test_the_mock_has_room_for_any_prompt() -> None:
    assert MockLLM().prompt_limit(400) >= 1_000_000


@pytest.mark.parametrize(
    "rates",
    [{"invalid_json": -0.1}, {"error": 1.5}, {"invalid_json": 0.6, "duplicate": 0.6}],
)
def test_fault_rates_must_be_probabilities_that_add_up_to_at_most_one(
    rates: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="fault"):
        MockFaults(**rates)
