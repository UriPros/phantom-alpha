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

import hashlib
from collections.abc import Sequence

from phantom_alpha.agents.llm import LLMClient, LLMError, LLMResponse, Message, prompt_sha256
from phantom_alpha.agents.prompts import (
    NOTES_LIMIT,
    PROMPT_VERSION,
    TaskFacts,
    clean_model_text,
    parse_reply,
    propose_messages,
    reflect_messages,
    system_prompt,
)
from phantom_alpha.agents.types import INVALID_JSON, LLM_ERROR, Feedback, ModelCall, Proposal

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
    if not (0 <= run_seed < 20_000 and 1 <= attempt < 10_000 and 0 <= call_index < 10):
        raise ValueError(
            "the seed of a model call needs 0 <= run seed < 20,000, 1 <= attempt < 10,000 "
            f"and 0 <= call index < 10; got {run_seed}, {attempt}, {call_index}"
        )
    return run_seed * 100_000 + attempt * 10 + call_index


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
        call_seed(seed, 1, PROPOSE_CALL)  # refuses a run seed outside the range, before any call
        self._client = client
        self._task = task
        self._seed = seed
        self._reflect = reflect
        self._temperature = temperature
        self._propose_max_tokens = propose_max_tokens
        self._reflect_max_tokens = reflect_max_tokens
        self._names = tuple(names)

    @property
    def system(self) -> str:
        """SYSTEM_LLM_REFLECT or SYSTEM_LLM: the name of the system in the run header."""
        return SYSTEM_LLM_REFLECT if self._reflect else SYSTEM_LLM

    def settings(self) -> dict[str, object]:
        """The settings recorded in the run header: the client's own, the prompt
        version, the full system prompt and its hash, temperature and limits."""
        text = system_prompt(self._task)
        return {
            "client": self._client.settings(),
            "reflect": self._reflect,
            "prompt_version": PROMPT_VERSION,
            "system_prompt": text,
            "system_prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "temperature": self._temperature,
            "propose_max_tokens": self._propose_max_tokens,
            "reflect_max_tokens": self._reflect_max_tokens,
            "notes_limit": NOTES_LIMIT,
        }

    def _call(
        self, purpose: str, messages: list[Message], seed: int, json_mode: bool, max_tokens: int
    ) -> tuple[LLMResponse | None, ModelCall]:
        """One model call and its accounting. The response is None if the call failed.

        LLMUnavailableError is deliberately not caught here.
        """
        prompt_hash = prompt_sha256(messages)
        try:
            response = self._client.chat(
                messages,
                seed=seed,
                temperature=self._temperature,
                json_mode=json_mode,
                max_tokens=max_tokens,
            )
        except LLMError as error:
            failed = ModelCall(
                purpose=purpose,
                prompt_sha256=prompt_hash,
                seed=seed,
                tries=error.tries,
                prompt_tokens=None,
                output_tokens=None,
                reply=None,
                error=str(error),
                timing=dict(error.timing),
            )
            return None, failed
        call = ModelCall(
            purpose=purpose,
            prompt_sha256=prompt_hash,
            seed=seed,
            tries=response.tries,
            prompt_tokens=response.prompt_tokens,
            output_tokens=response.output_tokens,
            reply=response.text,
            error=None,
            timing=dict(response.timing),
        )
        return response, call

    def propose(self, history: Sequence[Feedback]) -> Proposal:
        attempt = len(history) + 1
        client, task, names = self._client, self._task, self._names
        calls: list[ModelCall] = []
        notes: str | None = None

        if self._reflect and history:
            # The notes of the previous round come from the log, through the
            # history: this object remembers nothing between calls.
            previous = history[-1].notes
            notes = previous
            limit = client.prompt_limit(self._reflect_max_tokens)
            messages = reflect_messages(task, history, previous, names, limit)
            seed = call_seed(self._seed, attempt, REFLECT_CALL)
            response, call = self._call(
                "reflect", messages, seed, json_mode=False, max_tokens=self._reflect_max_tokens
            )
            calls.append(call)
            if response is None:
                return Proposal(
                    failure=LLM_ERROR,
                    errors=(f"reflection: {call.error}",),
                    notes=previous,  # kept, so the next round still has them
                    calls=tuple(calls),
                )
            written = clean_model_text(response.text, names, NOTES_LIMIT)
            if written:
                notes = written

        limit = client.prompt_limit(self._propose_max_tokens)
        messages = propose_messages(task, history, notes, names, limit)
        seed = call_seed(self._seed, attempt, PROPOSE_CALL)
        response, call = self._call(
            "propose", messages, seed, json_mode=True, max_tokens=self._propose_max_tokens
        )
        calls.append(call)
        if response is None:
            assert call.error is not None
            return Proposal(
                failure=LLM_ERROR, errors=(call.error,), notes=notes, calls=tuple(calls)
            )

        candidate, error = parse_reply(response.text)
        if error is not None:
            if response.done_reason == "length":
                error += (
                    f" (the reply was cut off at the limit of {self._propose_max_tokens} tokens)"
                )
            return Proposal(failure=INVALID_JSON, errors=(error,), notes=notes, calls=tuple(calls))
        return Proposal(candidate=candidate, notes=notes, calls=tuple(calls))
