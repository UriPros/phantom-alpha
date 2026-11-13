"""Build the proposer of each system the benchmark compares (PLAN.md section 7.4)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from phantom_alpha.agents.llm import LLMClient
from phantom_alpha.agents.llm_proposer import LLMProposer
from phantom_alpha.agents.prompts import TaskFacts
from phantom_alpha.agents.random_search import RandomProposer, random_settings
from phantom_alpha.agents.types import Proposer
from phantom_alpha.bench.config import (
    SYSTEM_LLM,
    SYSTEM_LLM_REFLECT,
    SYSTEM_RANDOM,
    SYSTEM_RANDOM_LONG,
    SYSTEMS,
)


@dataclass(frozen=True)
class LLMSettings:
    """The model client and how it is asked. The same for every LLM run of a benchmark."""

    client: LLMClient
    temperature: float
    propose_max_tokens: int
    reflect_max_tokens: int


def build_proposer(
    system: str, seed: int, task: TaskFacts, names: Sequence[str], llm: LLMSettings | None
) -> tuple[Proposer, Mapping[str, object]]:
    """The proposer of `system` for one run, and its settings for the run header.

    `names` are what the guard keeps out of every prompt. `llm` may be None
    only if the system is random search.
    """
    if system in (SYSTEM_RANDOM, SYSTEM_RANDOM_LONG):
        # The long run of the time-matched analysis is the same random search
        # with the same seed and a larger budget: its first attempts are the
        # attempts of the short run (bench/timematch.py).
        return RandomProposer(seed), random_settings()
    if system not in (SYSTEM_LLM, SYSTEM_LLM_REFLECT):
        raise ValueError(f"unknown system {system!r}; the systems are {SYSTEMS}")
    if llm is None:
        raise ValueError(f"the system {system!r} needs a model client")
    proposer = LLMProposer(
        llm.client,
        task,
        seed,
        system == SYSTEM_LLM_REFLECT,
        llm.temperature,
        llm.propose_max_tokens,
        llm.reflect_max_tokens,
        names,
    )
    assert proposer.system == system  # the two layers name the systems alike
    return proposer, proposer.settings()
