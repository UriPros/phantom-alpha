"""The LLM agent as a proposer, and whole runs of it through the loop with the mock model.

Acceptance of milestone M6 covered here: the whole loop runs offline with the
mock (invalid JSON, invalid strategy, duplicate, failure); every prompt of a
full run passes the guard. Timeouts and retries are in test_ollama.py.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.guard import check_prompt
from phantom_alpha.agents.llm import LLMError, LLMResponse, LLMUnavailableError, prompt_sha256
from phantom_alpha.agents.llm_proposer import (
    PROPOSE_CALL,
    REFLECT_CALL,
    SYSTEM_LLM,
    SYSTEM_LLM_REFLECT,
    LLMProposer,
    call_seed,
)
from phantom_alpha.agents.log import open_log, read_log, without_timing
from phantom_alpha.agents.loop import feedback_from, run_research
from phantom_alpha.agents.mock_llm import DEMO_FAULTS, MockFaults, MockLLM
from phantom_alpha.agents.prompts import (
    NOTES_LIMIT,
    PROMPT_VERSION,
    propose_messages,
    reflect_messages,
    system_prompt,
)
from phantom_alpha.agents.types import INVALID_JSON, LLM_ERROR, STATUSES, ModelCall, Proposal
from tests.agents.helpers import (
    MOMENTUM,
    SHORT_TREND,
    TASK,
    TICKERS,
    FakeClock,
    Interrupted,
    InterruptingProposer,
    RecordingLLM,
    ScriptedLLM,
    attempt_lines,
    dummy_feedback,
    make_header,
    reply_with,
    small_evaluator,
)
from tests.agents.test_prompts import feedback

LIMIT = 1_000_000


def proposer(client: Any, reflect: bool = False, seed: int = 3, **changes: Any) -> LLMProposer:
    options: dict[str, Any] = {
        "client": client,
        "task": TASK,
        "seed": seed,
        "reflect": reflect,
        "temperature": 0.7,
        "propose_max_tokens": 400,
        "reflect_max_tokens": 300,
        "names": TICKERS,
    }
    return LLMProposer(**{**options, **changes})


# --- seeds -------------------------------------------------------------------------------


def test_the_seed_of_a_call() -> None:
    # run seed 3, attempt 12, the propose call (index 1): 3 * 100,000 + 12 * 10 + 1
    assert call_seed(3, 12, PROPOSE_CALL) == 300_121
    assert call_seed(3, 12, REFLECT_CALL) == 300_120
    assert call_seed(0, 1, REFLECT_CALL) == 10
    assert (REFLECT_CALL, PROPOSE_CALL) == (0, 1)


def test_no_two_calls_of_any_runs_share_a_seed() -> None:
    seeds = {
        call_seed(run, attempt, call)
        for run in range(12)
        for attempt in range(1, 201)
        for call in (REFLECT_CALL, PROPOSE_CALL)
    }
    assert len(seeds) == 12 * 200 * 2
    assert call_seed(19_999, 9_999, 9) < 2**31  # fits the server's seed


@pytest.mark.parametrize(
    "arguments", [(-1, 1, 0), (20_000, 1, 0), (0, 0, 0), (0, 10_000, 0), (0, 1, 10)]
)
def test_a_seed_outside_the_range_is_refused(arguments: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="seed"):
        call_seed(*arguments)


# --- the plain agent: one call per attempt -----------------------------------------------


def test_a_proposal_is_one_call_built_from_the_history() -> None:
    history = [feedback(1), feedback(2)]
    client = ScriptedLLM([reply_with(SHORT_TREND)], limit=LIMIT)

    proposal = proposer(client).propose(history)

    (request,) = client.requests
    messages = propose_messages(TASK, history, None, TICKERS, LIMIT)
    assert request == {
        "messages": messages,
        "seed": call_seed(3, 3, PROPOSE_CALL),
        "temperature": 0.7,
        "json_mode": True,
        "max_tokens": 400,
    }
    assert proposal == Proposal(
        candidate=SHORT_TREND,
        failure=None,
        errors=(),
        notes=None,
        calls=(
            ModelCall(
                purpose="propose",
                prompt_sha256=prompt_sha256(messages),
                seed=call_seed(3, 3, PROPOSE_CALL),
                tries=1,
                prompt_tokens=1000,
                output_tokens=50,
                reply=reply_with(SHORT_TREND),
                error=None,
                timing={"wall_s": 0.5},
            ),
        ),
    )


def test_the_prompt_is_built_to_the_size_the_client_allows() -> None:
    history = [feedback(k) for k in range(1, 7)]
    small = sum(len(m.content) for m in propose_messages(TASK, history, None, TICKERS, LIMIT)) - 1
    client = ScriptedLLM([reply_with(MOMENTUM)], limit=small)
    proposer(client).propose(history)
    sent = client.requests[0]["messages"]
    assert sent == propose_messages(TASK, history, None, TICKERS, small)
    assert "(attempt 1 is not shown" in sent[1].content


def test_a_bare_strategy_is_accepted_as_a_reply() -> None:
    client = ScriptedLLM([json.dumps(MOMENTUM)])
    assert proposer(client).propose([]).candidate == MOMENTUM


def test_whether_the_candidate_is_a_strategy_is_not_the_proposers_business() -> None:
    client = ScriptedLLM([reply_with({"signal": "momentum"})])
    proposal = proposer(client).propose([])
    assert proposal.candidate == {"signal": "momentum"} and proposal.failure is None


def test_a_reply_that_is_not_json_ends_the_attempt_as_invalid_json() -> None:
    client = ScriptedLLM(['{"rationale": "x", "strategy": {"signal": '])
    proposal = proposer(client).propose([])
    assert proposal.candidate is None and proposal.failure == INVALID_JSON
    (error,) = proposal.errors
    assert error.startswith("the reply is not valid JSON")
    (call,) = proposal.calls
    assert call.reply == '{"rationale": "x", "strategy": {"signal": ' and call.error is None


def test_a_reply_cut_off_at_the_output_limit_says_so() -> None:
    cut = LLMResponse(
        text='{"rationale": "a long explanation that never',
        prompt_tokens=900,
        output_tokens=400,
        done_reason="length",
        tries=1,
        timing={"wall_s": 16.0},
    )
    proposal = proposer(ScriptedLLM([cut])).propose([])
    assert proposal.failure == INVALID_JSON
    assert "cut off at the limit of 400 tokens" in proposal.errors[0]
    assert proposal.calls[0].output_tokens == 400


def test_a_failed_call_ends_the_attempt_as_llm_error() -> None:
    failure = LLMError("no reply within 180 s", tries=3, timing={"wall_s": 543.0})
    proposal = proposer(ScriptedLLM([failure])).propose([dummy_feedback(1)])
    assert proposal.candidate is None and proposal.failure == LLM_ERROR
    assert proposal.errors == ("no reply within 180 s",)
    (call,) = proposal.calls
    assert call == ModelCall(
        purpose="propose",
        prompt_sha256=call.prompt_sha256,
        seed=call_seed(3, 2, PROPOSE_CALL),
        tries=3,
        prompt_tokens=None,
        output_tokens=None,
        reply=None,
        error="no reply within 180 s",
        timing={"wall_s": 543.0},
    )
    assert len(call.prompt_sha256) == 64


def test_a_model_that_cannot_be_used_stops_the_run_instead_of_using_up_the_budget() -> None:
    client = ScriptedLLM([LLMUnavailableError("the Ollama server is not running")])
    with pytest.raises(LLMUnavailableError):
        proposer(client).propose([])


def test_the_plain_agent_never_reflects_and_carries_no_notes() -> None:
    client = ScriptedLLM([reply_with(MOMENTUM)] * 3)
    agent = proposer(client, reflect=False)
    history = [feedback(1, notes="left over from somewhere"), feedback(2)]
    proposal = agent.propose(history)
    assert len(client.requests) == 1 and proposal.notes is None
    assert "left over" not in client.requests[0]["messages"][1].content
    assert agent.system == SYSTEM_LLM == "llm"


# --- the reflecting agent: reflect, then propose -----------------------------------------


def test_the_first_attempt_has_nothing_to_reflect_on() -> None:
    client = ScriptedLLM([reply_with(MOMENTUM)])
    agent = proposer(client, reflect=True)
    proposal = agent.propose([])
    assert len(client.requests) == 1 and client.requests[0]["json_mode"] is True
    assert proposal.notes is None and [call.purpose for call in proposal.calls] == ["propose"]
    assert agent.system == SYSTEM_LLM_REFLECT == "llm_reflect"


def test_from_the_second_attempt_on_it_reflects_and_then_proposes() -> None:
    history = [
        feedback(1, notes="Momentum works; vary k."),
        feedback(2, notes="Try shorter windows."),
    ]
    client = ScriptedLLM(["Short windows trade too much.\nLengthen them.", reply_with(SHORT_TREND)])

    proposal = proposer(client, reflect=True).propose(history)

    reflect, propose = client.requests
    # The reflect call: plain text, its own limit and seed, and the notes of the
    # previous round (attempt 2), not those of older rounds.
    assert reflect == {
        "messages": reflect_messages(TASK, history, "Try shorter windows.", TICKERS, LIMIT),
        "seed": call_seed(3, 3, REFLECT_CALL),
        "temperature": 0.7,
        "json_mode": False,
        "max_tokens": 300,
    }
    # The propose call is given what the reflect call answered, on one line.
    notes = "Short windows trade too much. Lengthen them."
    assert propose == {
        "messages": propose_messages(TASK, history, notes, TICKERS, LIMIT),
        "seed": call_seed(3, 3, PROPOSE_CALL),
        "temperature": 0.7,
        "json_mode": True,
        "max_tokens": 400,
    }
    assert proposal.candidate == SHORT_TREND and proposal.notes == notes
    assert [call.purpose for call in proposal.calls] == ["reflect", "propose"]
    assert proposal.calls[0].reply == "Short windows trade too much.\nLengthen them."  # raw


def test_what_the_model_writes_in_its_notes_is_cleaned_and_limited() -> None:
    wordy = "Like SPY in 2008, buy in January. " + "more " * 400
    client = ScriptedLLM([wordy, reply_with(MOMENTUM)])
    proposal = proposer(client, reflect=True).propose([feedback(1)])
    assert proposal.notes is not None
    assert proposal.notes.startswith("Like [removed] in [removed], buy in [removed]. more more")
    assert len(proposal.notes) == NOTES_LIMIT and proposal.notes.endswith("...")
    check_prompt(client.requests[1]["messages"][1].content, TICKERS)


def test_a_failed_reflection_ends_the_attempt_and_keeps_the_earlier_notes() -> None:
    failure = LLMError("no reply within 180 s", tries=3, timing={"wall_s": 543.0})
    client = ScriptedLLM([failure, reply_with(MOMENTUM)])
    history = [feedback(1, notes="Momentum works; vary k.")]

    proposal = proposer(client, reflect=True).propose(history)

    assert len(client.requests) == 1  # no propose call after a failed reflection
    assert proposal.failure == LLM_ERROR
    assert proposal.errors == ("reflection: no reply within 180 s",)
    assert proposal.notes == "Momentum works; vary k."  # not lost for the next round
    assert [call.purpose for call in proposal.calls] == ["reflect"]


def test_an_empty_reflection_keeps_the_earlier_notes() -> None:
    client = ScriptedLLM(["  \n ", reply_with(MOMENTUM)])
    proposal = proposer(client, reflect=True).propose([feedback(1, notes="Earlier notes.")])
    assert proposal.notes == "Earlier notes." and proposal.failure is None


def test_a_failed_proposal_after_a_reflection_still_carries_the_new_notes() -> None:
    client = ScriptedLLM(["New thoughts.", "not json"])
    proposal = proposer(client, reflect=True).propose([feedback(1)])
    assert proposal.failure == INVALID_JSON and proposal.notes == "New thoughts."
    assert [call.purpose for call in proposal.calls] == ["reflect", "propose"]


# --- no memory ---------------------------------------------------------------------------


@pytest.mark.parametrize("reflect", [False, True])
def test_the_request_depends_only_on_the_settings_and_the_history(reflect: bool) -> None:
    history = [feedback(1, notes="n1"), feedback(2, notes="n2"), feedback(3, notes="n3")]
    replies = ["Some notes.", reply_with(MOMENTUM)] if reflect else [reply_with(MOMENTUM)]

    fresh = ScriptedLLM(replies)
    proposer(fresh, reflect).propose(history)  # a new object, as after a restart

    # The same question put to an object that has already answered another one.
    used = ScriptedLLM([reply_with(SHORT_TREND), *replies])
    agent = proposer(used, reflect)
    agent.propose([])  # attempt 1: one call in both variants
    agent.propose(history)

    assert used.requests[1:] == fresh.requests


def test_the_settings_recorded_in_the_run_header() -> None:
    settings = proposer(ScriptedLLM([]), reflect=True).settings()
    text = system_prompt(TASK)
    assert settings == {
        "client": {"model": "scripted"},
        "reflect": True,
        "prompt_version": PROMPT_VERSION,
        "system_prompt": text,  # the full text, stored once per run
        "system_prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "temperature": 0.7,
        "propose_max_tokens": 400,
        "reflect_max_tokens": 300,
        "notes_limit": NOTES_LIMIT,
    }
    assert json.loads(json.dumps(settings)) == settings  # it can go into the header


# --- whole runs through the loop, with the mock model ------------------------------------


def run(
    path: Path,
    client: Any,
    n_attempts: int,
    reflect: bool,
    seed: int = 3,
    stop_at: int | None = None,
) -> None:
    """A run of the LLM agent on the small market, as `search llm` would set it up."""
    agent = proposer(client, reflect, seed)
    system = SYSTEM_LLM_REFLECT if reflect else SYSTEM_LLM
    header = make_header(n_attempts, seed, system=system, proposer=agent.settings())
    clock = FakeClock()
    with open_log(path, header, clock) as log:
        wrapped = agent if stop_at is None else InterruptingProposer(agent, stop_at)
        run_research(wrapped, small_evaluator(), log, clock)


@pytest.mark.parametrize(
    ("faults", "status"),
    [
        (MockFaults(invalid_json=1.0), "invalid_json"),
        (MockFaults(invalid_strategy=1.0), "invalid_strategy"),
        (MockFaults(error=1.0), "llm_error"),
    ],
)
def test_each_kind_of_bad_reply_is_logged_under_its_status_and_uses_an_attempt(
    tmp_path: Path, faults: MockFaults, status: str
) -> None:
    path = tmp_path / "attempts.jsonl"
    run(path, MockLLM(faults), n_attempts=6, reflect=False)
    lines = attempt_lines(path)
    assert [line["status"] for line in lines] == [status] * 6  # the budget is used all the same
    assert all(line["metrics"] is None and len(line["calls"]) == 1 for line in lines)
    assert all(line["errors"] for line in lines)


def test_a_model_that_repeats_itself_is_logged_as_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    run(path, MockLLM(MockFaults(duplicate=1.0)), n_attempts=5, reflect=False)
    lines = attempt_lines(path)
    assert lines[0]["status"] == "ok"  # nothing to repeat yet: a new strategy
    assert [line["status"] for line in lines[1:]] == ["duplicate_canonical"] * 4
    assert [line["duplicate_of"] for line in lines[1:]] == [1] * 4


@pytest.mark.parametrize("reflect", [False, True])
def test_a_full_mock_run_uses_only_known_statuses_and_every_prompt_passes_the_guard(
    tmp_path: Path, reflect: bool
) -> None:
    client = RecordingLLM(MockLLM(DEMO_FAULTS))
    path = tmp_path / "attempts.jsonl"
    run(path, client, n_attempts=40, reflect=reflect)

    lines = attempt_lines(path)
    assert len(lines) == 40
    statuses = [line["status"] for line in lines]
    assert set(statuses) <= set(STATUSES) and "ok" in statuses
    expected_calls = 40 + (39 if reflect else 0)  # no reflection before the first attempt
    made = sum(len(line["calls"]) for line in lines)
    assert made == len(client.prompts) == expected_calls
    names = (*TICKERS, "S01", "S02", "S03", "S04", "S05")  # the small market's assets too
    for prompt in client.prompts:
        check_prompt(prompt, names)


@pytest.mark.parametrize("reflect", [False, True])
def test_the_same_seed_gives_a_byte_identical_log_for_the_llm_agent(
    tmp_path: Path, reflect: bool
) -> None:
    first, second, other = (tmp_path / name / "attempts.jsonl" for name in ("a", "b", "c"))
    run(first, MockLLM(DEMO_FAULTS), n_attempts=25, reflect=reflect, seed=3)
    run(second, MockLLM(DEMO_FAULTS), n_attempts=25, reflect=reflect, seed=3)
    run(other, MockLLM(DEMO_FAULTS), n_attempts=25, reflect=reflect, seed=4)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() != other.read_bytes()


@pytest.mark.parametrize("reflect", [False, True])
def test_an_interrupted_llm_run_resumes_with_the_same_attempts(
    tmp_path: Path, reflect: bool
) -> None:
    reference = tmp_path / "reference" / "attempts.jsonl"
    run(reference, MockLLM(DEMO_FAULTS), n_attempts=16, reflect=reflect)

    path = tmp_path / "interrupted" / "attempts.jsonl"
    for stop_at in (5, 11):
        with pytest.raises(Interrupted):
            run(path, MockLLM(DEMO_FAULTS), n_attempts=16, reflect=reflect, stop_at=stop_at)
    run(path, MockLLM(DEMO_FAULTS), n_attempts=16, reflect=reflect)

    assert [without_timing(line) for line in attempt_lines(path)] == [
        without_timing(line) for line in attempt_lines(reference)
    ]


@pytest.mark.parametrize("reflect", [False, True])
def test_every_prompt_of_a_run_can_be_rebuilt_from_its_log(tmp_path: Path, reflect: bool) -> None:
    # The log stores the hash of each prompt, not its text. The text is a
    # function of the header (the system prompt) and of the earlier attempts,
    # so it can be reconstructed; this test does that for every call.
    path = tmp_path / "attempts.jsonl"
    run(path, MockLLM(DEMO_FAULTS), n_attempts=20, reflect=reflect)
    header, records = read_log(path)
    assert header.proposer["system_prompt"] == system_prompt(TASK)

    for record in records:
        history = [feedback_from(earlier) for earlier in records[: record.attempt - 1]]
        for call in record.calls:
            if call.purpose == "reflect":
                previous = history[-1].notes
                messages = reflect_messages(TASK, history, previous, TICKERS, 1_000_000)
            else:
                messages = propose_messages(TASK, history, record.notes, TICKERS, 1_000_000)
            assert call.prompt_sha256 == prompt_sha256(messages), (record.attempt, call.purpose)


def test_the_reflecting_agents_notes_travel_through_the_log(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    run(path, MockLLM(), n_attempts=4, reflect=True)
    lines = attempt_lines(path)
    assert lines[0]["notes"] is None  # nothing to reflect on before the first attempt
    assert all(isinstance(line["notes"], str) and line["notes"] for line in lines[1:])
    assert [[call["purpose"] for call in line["calls"]] for line in lines] == [
        ["propose"],
        ["reflect", "propose"],
        ["reflect", "propose"],
        ["reflect", "propose"],
    ]
