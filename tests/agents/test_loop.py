"""The research loop: budget, statuses, duplicates, determinism and resuming.

These are the acceptance tests of milestone M5 (PLAN.md section 10):
  - the same seed gives a byte-identical attempt log;
  - duplicates are flagged by both hashes, with a planted pair;
  - an interrupted run resumes without repeating or skipping an attempt.
(The fourth, that the evaluator's panel ends at the research boundary, is in
test_evaluator.py.)
"""

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.evaluator import Evaluation, ResearchEvaluator, SeenStrategies
from phantom_alpha.agents.log import open_log, read_log, without_timing
from phantom_alpha.agents.loop import feedback_from, run_research
from phantom_alpha.agents.random_search import RandomProposer
from phantom_alpha.agents.types import (
    EVAL_ERROR,
    INVALID_JSON,
    LLM_ERROR,
    Feedback,
    ModelCall,
    Proposal,
    Proposer,
)
from phantom_alpha.data.panel import truncate
from phantom_alpha.dsl.canonical import canonical_hash, canonicalize
from phantom_alpha.dsl.validate import validate
from phantom_alpha.engine.costs import NO_COSTS
from tests.agents.helpers import (
    MOMENTUM,
    MOMENTUM_RANKED,
    MOMENTUM_RESPELLED,
    PROVISIONAL_RULE,
    SHORT_TREND,
    SMALL_RESEARCH,
    FakeClock,
    Interrupted,
    InterruptingProposer,
    ScriptedProposer,
    attempt_lines,
    log_lines,
    make_header,
    small_evaluator,
)
from tests.dsl.helpers import dsl_panel, sampled_strategies
from tests.engine.helpers import garbage_after

NOT_A_STRATEGY: dict[str, Any] = {"signal": 1, "portfolio": {"k": 3}, "rebalance": {"every": 21}}
CALL = ModelCall(
    purpose="propose",
    prompt_sha256="p" * 64,
    seed=17,
    tries=1,
    prompt_tokens=1200,
    output_tokens=150,
    reply="{not json",
    error=None,
    timing={"wall_s": 12.5},
)


def run(
    path: Path,
    proposer: Proposer,
    n_attempts: int,
    evaluator: ResearchEvaluator | None = None,
    **header: Any,
) -> None:
    """Run (or continue) a run on the small market with a fresh fake clock."""
    clock = FakeClock()
    with open_log(path, make_header(n_attempts=n_attempts, **header), clock) as log:
        run_research(proposer, evaluator or small_evaluator(), log, clock)


def comparable(path: Path) -> list[object]:
    """The attempt lines of a log without their clock readings."""
    return [without_timing(line) for line in attempt_lines(path)]


class NeverAsked:
    """A proposer that must not be called."""

    def propose(self, history: Sequence[Feedback]) -> Proposal:
        raise AssertionError("the proposer was asked for an attempt beyond the budget")


# --- budget ------------------------------------------------------------------------------


def test_the_loop_makes_exactly_as_many_attempts_as_the_budget(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    run(path, RandomProposer(3), n_attempts=12, seed=3)
    assert [line["attempt"] for line in attempt_lines(path)] == list(range(1, 13))
    assert [line["record"] for line in log_lines(path)] == ["run"] + ["attempt"] * 12


def test_the_loop_does_nothing_once_the_budget_is_used(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    run(path, RandomProposer(3), n_attempts=6, seed=3)
    before = path.read_bytes()
    run(path, NeverAsked(), n_attempts=6, seed=3)
    assert path.read_bytes() == before


def test_every_attempt_costs_one_attempt_whatever_its_outcome(tmp_path: Path) -> None:
    # Five proposals of which only the first is a new valid strategy. The
    # budget of five is used up all the same (decision D-14).
    path = tmp_path / "attempts.jsonl"
    proposals = [
        MOMENTUM,
        MOMENTUM_RESPELLED,
        NOT_A_STRATEGY,
        Proposal(failure=INVALID_JSON, errors=("the reply is not valid JSON",)),
        Proposal(failure=LLM_ERROR, errors=("no reply within 120 s",)),
    ]
    run(path, ScriptedProposer(proposals), n_attempts=5)
    assert [line["status"] for line in attempt_lines(path)] == [
        "ok", "duplicate_canonical", "invalid_strategy", "invalid_json", "llm_error",
    ]  # fmt: skip


# --- determinism -------------------------------------------------------------------------


def test_the_same_seed_gives_a_byte_identical_log(tmp_path: Path) -> None:
    first, second, other = (tmp_path / name / "attempts.jsonl" for name in ("a", "b", "c"))
    run(first, RandomProposer(11), n_attempts=25, seed=11)
    run(second, RandomProposer(11), n_attempts=25, seed=11)
    run(other, RandomProposer(12), n_attempts=25, seed=12)

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() != other.read_bytes()
    statuses = {line["status"] for line in attempt_lines(first)}
    assert "ok" in statuses  # the comparison is not between two empty runs


def test_a_random_run_proposes_the_draws_of_the_sampler_in_order(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    run(path, RandomProposer(7), n_attempts=20, seed=7)
    assert [line["proposed"] for line in attempt_lines(path)] == sampled_strategies(20, seed=7)


def test_the_log_does_not_depend_on_anything_after_the_research_period(tmp_path: Path) -> None:
    # Two markets that are identical up to the last research day (row 329) and
    # unrelated afterwards. The whole path, from the complete panel to the
    # bytes of the log, must not notice the difference.
    full = dsl_panel(n_days=400)
    other = garbage_after(full, SMALL_RESEARCH.end - 1, seed=3)
    logs = []
    for name, panel in (("a", full), ("b", other)):
        evaluator = ResearchEvaluator(
            truncate(panel, SMALL_RESEARCH.end), SMALL_RESEARCH, rule=PROVISIONAL_RULE
        )
        path = tmp_path / name / "attempts.jsonl"
        run(path, RandomProposer(4), n_attempts=15, evaluator=evaluator, seed=4)
        logs.append(path.read_bytes())
    assert logs[0] == logs[1]


def test_the_timing_entries_come_from_the_clock_that_was_passed_in(tmp_path: Path) -> None:
    # The fake clock advances 0.25 s per reading. Readings: 1 for the header;
    # 2 when the loop starts (0.50 s); then per attempt: before the proposer,
    # after it, after the evaluation, and the timestamp.
    #   attempt 1: 0.75, 1.00, 1.25, timestamp at 1.50
    #   attempt 2: 1.75, 2.00, 2.25, timestamp at 2.50
    path = tmp_path / "attempts.jsonl"
    run(path, RandomProposer(0), n_attempts=2)
    first, second = (line["timing"] for line in attempt_lines(path))
    assert first == {
        "utc": "2026-01-01T00:00:01.500+00:00",
        "elapsed_s": 0.75,  # 1.25 - 0.50: from the start of the loop to the end of the evaluation
        "propose_s": 0.25,  # 1.00 - 0.75
        "evaluate_s": 0.25,  # 1.25 - 1.00
    }
    assert second == {
        "utc": "2026-01-01T00:00:02.500+00:00",
        "elapsed_s": 1.75,  # 2.25 - 0.50
        "propose_s": 0.25,
        "evaluate_s": 0.25,
    }


# --- statuses and duplicates -------------------------------------------------------------


def test_every_outcome_is_logged_with_its_status_and_its_fields(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    proposals = [
        MOMENTUM,  # 1: a new strategy
        MOMENTUM_RESPELLED,  # 2: the same strategy written differently
        MOMENTUM_RANKED,  # 3: another formula, the same positions
        NOT_A_STRATEGY,  # 4: JSON, but not a strategy
        Proposal(failure=INVALID_JSON, errors=("the reply is not valid JSON",), calls=(CALL,)),
        Proposal(failure=LLM_ERROR, errors=("no reply within 120 s",)),
        SHORT_TREND,  # 7: another new strategy
    ]
    run(path, ScriptedProposer(proposals), n_attempts=7)
    lines = attempt_lines(path)
    expected = small_evaluator()

    one = lines[0]
    reference = expected.evaluate(MOMENTUM, SeenStrategies())
    assert reference.metrics is not None
    assert one["status"] == "ok" and one["errors"] == [] and one["duplicate_of"] is None
    assert one["proposed"] == MOMENTUM
    assert one["canonical"] == canonicalize(MOMENTUM)
    assert one["canonical_hash"] == canonical_hash(MOMENTUM)
    assert one["behaviour_hash"] == reference.behaviour_hash
    assert one["metrics"] == reference.metrics.as_dict()
    assert one["eligible"] is (reference.ineligible == ())
    assert one["ineligible"] == list(reference.ineligible)

    two = lines[1]
    assert two["status"] == "duplicate_canonical" and two["duplicate_of"] == 1
    assert two["proposed"] == MOMENTUM_RESPELLED  # as proposed, not as canonicalized
    assert two["canonical_hash"] == one["canonical_hash"]
    assert two["metrics"] is None and two["eligible"] is False

    three = lines[2]
    assert three["status"] == "duplicate_behaviour" and three["duplicate_of"] == 1
    assert three["canonical_hash"] == canonical_hash(MOMENTUM_RANKED) != one["canonical_hash"]
    assert three["behaviour_hash"] == one["behaviour_hash"]
    assert three["metrics"] is None and three["eligible"] is False

    four = lines[3]
    assert four["status"] == "invalid_strategy"
    assert four["errors"] == validate(NOT_A_STRATEGY) != []
    assert four["proposed"] == NOT_A_STRATEGY
    assert four["canonical"] is None and four["canonical_hash"] is None
    assert four["behaviour_hash"] is None and four["metrics"] is None

    five = lines[4]
    assert five["status"] == "invalid_json"
    assert five["errors"] == ["the reply is not valid JSON"]
    assert five["proposed"] is None and five["canonical"] is None and five["metrics"] is None
    assert five["calls"] == [
        {
            "purpose": "propose",
            "prompt_sha256": "p" * 64,
            "seed": 17,
            "tries": 1,
            "prompt_tokens": 1200,
            "output_tokens": 150,
            "reply": "{not json",
            "error": None,
            "timing": {"wall_s": 12.5},
        }
    ]

    six = lines[5]
    assert six["status"] == "llm_error" and six["errors"] == ["no reply within 120 s"]
    assert six["proposed"] is None and six["calls"] == []

    seven = lines[6]
    assert seven["status"] == "ok" and seven["duplicate_of"] is None
    assert seven["canonical_hash"] == canonical_hash(SHORT_TREND)
    assert seven["behaviour_hash"] not in (None, one["behaviour_hash"])


def test_a_duplicate_points_at_the_first_attempt_that_had_the_strategy(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    proposals = [SHORT_TREND, MOMENTUM, MOMENTUM_RANKED, MOMENTUM_RESPELLED, MOMENTUM_RANKED]
    run(path, ScriptedProposer(proposals), n_attempts=5)
    assert [(line["status"], line["duplicate_of"]) for line in attempt_lines(path)] == [
        ("ok", None),
        ("ok", None),
        ("duplicate_behaviour", 2),  # same positions as attempt 2
        ("duplicate_canonical", 2),  # attempt 2 respelled
        # Proposed a second time. It was never registered as a strategy of its
        # own (attempt 3 was a duplicate), so it is again a behaviour
        # duplicate of attempt 2, not a canonical duplicate of attempt 3.
        ("duplicate_behaviour", 2),
    ]


def test_an_exact_repeat_is_a_canonical_duplicate_not_a_behaviour_one(tmp_path: Path) -> None:
    # Both hashes match; the canonical check comes first and is the stronger statement.
    path = tmp_path / "attempts.jsonl"
    run(path, ScriptedProposer([MOMENTUM, MOMENTUM]), n_attempts=2)
    assert attempt_lines(path)[1]["status"] == "duplicate_canonical"


def test_a_candidate_that_is_not_a_json_value_is_an_invalid_strategy(tmp_path: Path) -> None:
    # A proposer that lets a NaN through must not be able to break the log.
    path = tmp_path / "attempts.jsonl"
    not_json = {"signal": float("nan"), "portfolio": {"k": 1}, "rebalance": {"every": 5}}
    run(path, ScriptedProposer([not_json, MOMENTUM]), n_attempts=2)
    first, second = attempt_lines(path)
    assert first["status"] == "invalid_strategy"
    assert first["errors"] == ["the candidate is not a JSON value"]
    assert first["proposed"] is None
    assert second["status"] == "ok"


def test_a_failed_evaluation_is_logged_and_the_run_goes_on(tmp_path: Path) -> None:
    class FailsOnTheSecond(ResearchEvaluator):
        calls = 0

        def evaluate(self, candidate: object, seen: SeenStrategies) -> Evaluation:
            self.calls += 1
            if self.calls != 2:
                return super().evaluate(candidate, seen)
            return Evaluation(
                status=EVAL_ERROR,
                errors=("RuntimeError: planted failure",),
                canonical=canonicalize(SHORT_TREND),
                canonical_hash=canonical_hash(SHORT_TREND),
                behaviour_hash=None,
                duplicate_of=None,
                metrics=None,
                ineligible=(),
            )

    path = tmp_path / "attempts.jsonl"
    evaluator = FailsOnTheSecond(
        truncate(dsl_panel(), SMALL_RESEARCH.end), SMALL_RESEARCH, rule=PROVISIONAL_RULE
    )
    run(path, ScriptedProposer([MOMENTUM, SHORT_TREND, SHORT_TREND]), 3, evaluator=evaluator)
    second, third = attempt_lines(path)[1:]
    assert second["status"] == "eval_error"
    assert second["errors"] == ["RuntimeError: planted failure"]
    assert second["metrics"] is None and second["eligible"] is False
    # A failed attempt is not registered: the same strategy proposed again is
    # evaluated, not called a duplicate of something that has no result.
    assert third["status"] == "ok" and third["duplicate_of"] is None


def test_a_failure_the_loop_does_not_know_is_a_programming_error(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    with pytest.raises(ValueError, match="failure"):
        run(path, ScriptedProposer([Proposal(failure="ok")]), n_attempts=1)
    assert attempt_lines(path) == []


# --- what the proposer is told -----------------------------------------------------------


def test_feedback_has_exactly_these_fields() -> None:
    # Whatever is added to Feedback reaches the agents' prompts. A new field
    # has to be added here too, which is the moment to ask where its value
    # comes from: research-period information only (CLAUDE.md, rule 7).
    assert [field.name for field in dataclasses.fields(Feedback)] == [
        "attempt",
        "status",
        "errors",
        "proposed",
        "canonical",
        "metrics",
        "ineligible",
        "duplicate_of",
        "notes",
    ]


def test_the_proposer_is_given_the_feedback_of_every_earlier_attempt(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    proposals = [
        Proposal(candidate=MOMENTUM, notes="start with the classic"),
        MOMENTUM_RESPELLED,
        NOT_A_STRATEGY,
        SHORT_TREND,
    ]
    proposer = ScriptedProposer(proposals)
    run(path, proposer, n_attempts=4)

    assert [len(history) for history in proposer.histories] == [0, 1, 2, 3]
    _header, records = read_log(path)
    last = proposer.histories[3]
    # What the proposer saw is what the log holds, attempt by attempt.
    assert list(last) == [feedback_from(record) for record in records[:3]]
    # Each history is the previous one plus one attempt.
    assert proposer.histories[2] == last[:2]

    reference = small_evaluator().evaluate(MOMENTUM, SeenStrategies())
    assert last[0] == Feedback(
        attempt=1,
        status="ok",
        errors=(),
        proposed=MOMENTUM,
        canonical=canonicalize(MOMENTUM),
        metrics=reference.metrics,
        ineligible=reference.ineligible,
        duplicate_of=None,
        notes="start with the classic",
    )
    assert last[1].status == "duplicate_canonical" and last[1].duplicate_of == 1
    assert last[1].metrics is None
    assert last[2].status == "invalid_strategy"
    assert last[2].errors == tuple(validate(NOT_A_STRATEGY))
    assert last[2].proposed == NOT_A_STRATEGY and last[2].canonical is None


def test_notes_and_model_calls_are_logged(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    reflect = dataclasses.replace(CALL, purpose="reflect", reply="shorter windows did better")
    proposal = Proposal(
        candidate=MOMENTUM, notes="shorter windows did better", calls=(reflect, CALL)
    )
    run(path, ScriptedProposer([proposal]), n_attempts=1)
    (line,) = attempt_lines(path)
    assert line["notes"] == "shorter windows did better"
    assert [call["purpose"] for call in line["calls"]] == ["reflect", "propose"]
    assert line["calls"][0]["reply"] == "shorter windows did better"


# --- resuming ----------------------------------------------------------------------------


def interrupted_run(path: Path, stops: Sequence[int], n_attempts: int, seed: int) -> None:
    """A run that is killed before each attempt in `stops`, restarted each time, and finished.

    Every restart uses a new proposer, a new evaluator and a newly opened log,
    as a new process would.
    """
    for stop_at in stops:
        with pytest.raises(Interrupted):
            run(path, InterruptingProposer(RandomProposer(seed), stop_at), n_attempts, seed=seed)
    run(path, RandomProposer(seed), n_attempts, seed=seed)


@pytest.mark.parametrize(
    "stops", [(1,), (2,), (6,), (10,), (3, 3), (2, 5, 9)], ids=lambda stops: f"killed at {stops}"
)
def test_an_interrupted_run_resumes_without_repeating_or_skipping_an_attempt(
    tmp_path: Path, stops: tuple[int, ...]
) -> None:
    reference = tmp_path / "reference" / "attempts.jsonl"
    run(reference, RandomProposer(5), n_attempts=10, seed=5)

    path = tmp_path / "interrupted" / "attempts.jsonl"
    interrupted_run(path, stops, n_attempts=10, seed=5)

    assert [line["attempt"] for line in attempt_lines(path)] == list(range(1, 11))
    # Apart from the clock readings, the attempts are those of the run that
    # was never interrupted: same strategies, same statuses, same numbers.
    assert comparable(path) == comparable(reference)
    # Each interruption left its mark, saying after how many attempts it happened.
    resumes = [line for line in log_lines(path) if line["record"] == "resume"]
    assert [line["attempts_done"] for line in resumes] == [stop - 1 for stop in stops]


def test_a_run_killed_while_writing_a_line_resumes_correctly(tmp_path: Path) -> None:
    reference = tmp_path / "reference" / "attempts.jsonl"
    run(reference, RandomProposer(5), n_attempts=8, seed=5)

    path = tmp_path / "torn" / "attempts.jsonl"
    with pytest.raises(Interrupted):
        run(path, InterruptingProposer(RandomProposer(5), 5), n_attempts=8, seed=5)
    data = path.read_bytes()
    path.write_bytes(data[:-30])  # attempt 4 was being written when the process died

    run(path, RandomProposer(5), n_attempts=8, seed=5)
    assert comparable(path) == comparable(reference)
    (resume,) = [line for line in log_lines(path) if line["record"] == "resume"]
    assert resume["attempts_done"] == 3  # attempt 4 did not count and was made again


def test_a_resumed_run_still_recognises_duplicates_of_earlier_attempts(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    proposals = [MOMENTUM, SHORT_TREND, MOMENTUM_RESPELLED, MOMENTUM_RANKED]
    with pytest.raises(Interrupted):
        run(path, InterruptingProposer(ScriptedProposer(proposals), 3), n_attempts=4)
    run(path, ScriptedProposer(proposals), n_attempts=4)  # nothing kept in memory
    assert [(line["status"], line["duplicate_of"]) for line in attempt_lines(path)] == [
        ("ok", None),
        ("ok", None),
        ("duplicate_canonical", 1),
        ("duplicate_behaviour", 1),
    ]


def test_a_resumed_run_hands_the_proposer_the_history_from_the_file(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    proposals = [Proposal(candidate=MOMENTUM, notes="first note"), SHORT_TREND, NOT_A_STRATEGY]
    with pytest.raises(Interrupted):
        run(path, InterruptingProposer(ScriptedProposer(proposals), 3), n_attempts=3)

    uninterrupted = ScriptedProposer(proposals)
    run(tmp_path / "other.jsonl", uninterrupted, n_attempts=3)
    resumed = ScriptedProposer(proposals)
    run(path, resumed, n_attempts=3)

    # The only call after the restart is for attempt 3, and it is given the
    # same two-attempt history as in the run that was never interrupted.
    assert len(resumed.histories) == 1
    assert resumed.histories[0] == uninterrupted.histories[2]
    assert resumed.histories[0][0].notes == "first note"


def test_elapsed_time_carries_on_from_where_the_interrupted_run_stopped(tmp_path: Path) -> None:
    # Attempt 2 of the first process ended at 1.75 s of running time (see the
    # timing test above). The second process starts a new fake clock: its loop
    # starts at 0.50 s and its first evaluation ends at 1.25 s, 0.75 s later.
    path = tmp_path / "attempts.jsonl"
    interrupted_run(path, stops=(3,), n_attempts=4, seed=1)
    elapsed = [line["timing"]["elapsed_s"] for line in attempt_lines(path)]
    assert elapsed == [0.75, 1.75, 2.5, 3.5]


# --- the header must describe the evaluation ---------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"research_start": 274},
        {"research_end": 329, "panel_days": 329},
        {"panel_days": 331},
        {"n_assets": 6},
        {"slippage_bps": 10.0},
        {"commission_bps": 1.0},
        {"eligibility": dataclasses.replace(PROVISIONAL_RULE, max_turnover=12.0)},
    ],
    ids=lambda change: "+".join(change),
)
def test_the_loop_refuses_an_evaluator_the_header_does_not_describe(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    path = tmp_path / "attempts.jsonl"
    with pytest.raises(ValueError, match="header"):
        run(path, NeverAsked(), n_attempts=3, **change)
    assert attempt_lines(path) == []


def test_the_header_may_describe_another_evaluator_if_it_is_the_one_used(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    evaluator = ResearchEvaluator(
        truncate(dsl_panel(), SMALL_RESEARCH.end),
        SMALL_RESEARCH,
        costs=NO_COSTS,
        rule=PROVISIONAL_RULE,
    )
    run(path, RandomProposer(0), n_attempts=3, evaluator=evaluator, slippage_bps=0.0)
    assert len(attempt_lines(path)) == 3
