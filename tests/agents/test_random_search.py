"""Random search as a proposer: the draws of the versioned sampler, in order."""

import random

import pytest

from phantom_alpha.agents.random_search import SYSTEM_NAME, RandomProposer, random_settings
from phantom_alpha.agents.types import INVALID_STRATEGY, Feedback, Proposal
from phantom_alpha.dsl.sample import SAMPLER_VERSION
from phantom_alpha.dsl.validate import validate
from tests.agents.helpers import dummy_feedback
from tests.dsl.helpers import sampled_strategies


def proposals(proposer: RandomProposer, count: int, start: int = 0) -> list[Proposal]:
    """Ask for attempts start+1 .. start+count, with a history of the right length each time."""
    history: list[Feedback] = [dummy_feedback(k + 1) for k in range(start)]
    made = []
    for _ in range(count):
        made.append(proposer.propose(history))
        history.append(dummy_feedback(len(history) + 1))
    return made


def test_the_proposals_are_the_first_draws_of_the_sampler_for_that_seed() -> None:
    made = proposals(RandomProposer(42), 30)
    assert [proposal.candidate for proposal in made] == sampled_strategies(30, seed=42)


def test_a_proposal_is_a_bare_candidate() -> None:
    (proposal,) = proposals(RandomProposer(0), 1)
    assert proposal.failure is None and proposal.errors == ()
    assert proposal.notes is None and proposal.calls == ()  # no model, no memory
    assert validate(proposal.candidate) == []


def test_different_seeds_propose_different_strategies() -> None:
    first = [p.candidate for p in proposals(RandomProposer(1), 10)]
    second = [p.candidate for p in proposals(RandomProposer(2), 10)]
    assert first != second


def test_random_search_does_not_look_at_what_the_history_contains() -> None:
    # Same seed, same length of history, different contents: same proposal.
    plain = RandomProposer(9).propose([dummy_feedback(1), dummy_feedback(2)])
    other = RandomProposer(9).propose(
        [dummy_feedback(1, INVALID_STRATEGY), dummy_feedback(2, INVALID_STRATEGY)]
    )
    assert plain == other


def test_a_new_proposer_continues_where_an_interrupted_run_stopped() -> None:
    # A run was interrupted after 7 attempts. A new proposer with the same
    # seed, given a history of 7, proposes draws number 8, 9 and 10.
    resumed = proposals(RandomProposer(42), 3, start=7)
    assert [proposal.candidate for proposal in resumed] == sampled_strategies(10, seed=42)[7:]


def test_a_history_shorter_than_what_was_already_proposed_is_refused() -> None:
    proposer = RandomProposer(0)
    proposals(proposer, 3)
    with pytest.raises(ValueError, match="history"):
        proposer.propose([dummy_feedback(1)])


def test_two_proposers_do_not_share_a_random_stream() -> None:
    one, two = RandomProposer(5), RandomProposer(5)
    interleaved = [one.propose([]), two.propose([])]
    assert interleaved[0] == interleaved[1]


def test_random_search_leaves_the_global_random_state_alone() -> None:
    random.seed(99)
    expected = random.random()
    random.seed(99)
    proposals(RandomProposer(5), 5)
    assert random.random() == expected


def test_the_settings_recorded_for_a_random_run() -> None:
    assert SYSTEM_NAME == "random"
    assert random_settings() == {"sampler_version": SAMPLER_VERSION} == {"sampler_version": 1}


@pytest.mark.parametrize("seed", [-1, 1.5, True, "7", None])
def test_a_seed_that_is_not_a_whole_number_from_zero_up_is_refused(seed: object) -> None:
    # Added with the body, not changed to fit it: Python's generator uses the
    # absolute value of a whole-number seed, so -1 would silently repeat run 1.
    with pytest.raises(ValueError, match="seed"):
        RandomProposer(seed)  # type: ignore[arg-type]
