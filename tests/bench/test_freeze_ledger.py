"""The freeze hash and the holdout ledger."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.eligibility import EligibilityRule
from phantom_alpha.bench.freeze import (
    HASH_KEY,
    FreezeError,
    FrozenRun,
    build_manifest,
    manifest_hash,
    read_manifest,
    write_manifest,
)
from phantom_alpha.bench.ledger import LedgerError, append_entry, find_entry, read_ledger
from phantom_alpha.bench.selection import SelectionRule
from tests.agents.helpers import FakeClock
from tests.bench.helpers import PROVISIONAL_SELECTION, make_config

RUN = FrozenRun(
    part="market",
    system="llm",
    seed=0,
    dataset_version="demo-x-12345678",
    dataset_content_sha256="c" * 64,
    header_sha256="h" * 64,
    log_sha256="l" * 64,
    candidates=("a" * 64, None, "b" * 64),
)
OTHER = dataclasses.replace(RUN, system="random", log_sha256="m" * 64)


def manifest(**changes: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "run_id": "t",
        "kind": "exploratory",
        "config": make_config(),
        "rule": PROVISIONAL_SELECTION,
        "runs": [RUN, OTHER],
        "code_version": "0.1.0",
        "git_commit": "0123abc",
    }
    settings.update(changes)
    return build_manifest(**settings)


def limits(**changes: Any) -> SelectionRule:
    base = PROVISIONAL_SELECTION.eligibility
    return SelectionRule("1-provisional", dataclasses.replace(base, **changes), 5)


# Each entry changes one frozen input. PLAN.md section 8.1 lists them: the
# candidate strategies, the model and prompts (inside every run's header hash),
# the benchmark configuration, the dataset, the selection rule, the code.
CHANGES: dict[str, dict[str, Any]] = {
    "a candidate strategy": {
        "runs": [dataclasses.replace(RUN, candidates=("a" * 64, None, "d" * 64)), OTHER]
    },
    "an attempt that became a candidate": {
        "runs": [dataclasses.replace(RUN, candidates=("a" * 64, "e" * 64, "b" * 64)), OTHER]
    },
    "one byte of a log": {"runs": [dataclasses.replace(RUN, log_sha256="x" * 64), OTHER]},
    "a run header (model, digest, prompt, settings)": {
        "runs": [dataclasses.replace(RUN, header_sha256="y" * 64), OTHER]
    },
    "the dataset": {"runs": [dataclasses.replace(RUN, dataset_content_sha256="z" * 64), OTHER]},
    "the dataset version": {"runs": [dataclasses.replace(RUN, dataset_version="v2"), OTHER]},
    "a run fewer": {"runs": [RUN]},
    "the order of the runs": {"runs": [OTHER, RUN]},
    "the budget": {"config": make_config(n_attempts=13)},
    "the seeds": {"config": make_config(seeds=(0, 2))},
    "the systems": {"config": make_config(systems=("random", "llm"))},
    "the costs": {"config": make_config(slippage_bps=4.0)},
    "the cost sensitivity levels": {"config": make_config(sensitivity_bps=(0.0,))},
    "the model configuration": {"config": make_config(llm="configs/llm.toml")},
    "the name": {"config": make_config(name="u")},
    "the drawdown limit": {"rule": limits(max_drawdown=0.25)},
    "the turnover limit": {"rule": limits(max_turnover=12.0)},
    "the exposure limit": {"rule": limits(min_exposure=0.25)},
    "the size of the shortlist": {
        "rule": SelectionRule("1-provisional", PROVISIONAL_SELECTION.eligibility, 3)
    },
    "the version of the rule": {
        "rule": SelectionRule("2", PROVISIONAL_SELECTION.eligibility, 5),
    },
    "the version of the limits": {
        "rule": SelectionRule(
            "1-provisional",
            EligibilityRule(version="x", max_drawdown=0.3, max_turnover=24.0, min_exposure=0.2),
            5,
        )
    },
    "the git commit": {"git_commit": "fffffff"},
    "a dirty working tree": {"git_commit": "0123abc-dirty"},
    "the code version": {"code_version": "0.2.0"},
    "exploratory or final": {"kind": "final"},
    "the run id": {"run_id": "u"},
}


@pytest.mark.parametrize("what", list(CHANGES))
def test_changing_any_frozen_input_changes_the_freeze_hash(what: str) -> None:
    assert manifest_hash(manifest(**CHANGES[what])) != manifest_hash(manifest())


def test_all_those_changes_give_different_hashes() -> None:
    hashes = {manifest_hash(manifest(**change)) for change in CHANGES.values()}
    assert len(hashes) == len(CHANGES)


def test_the_same_inputs_give_the_same_hash() -> None:
    assert manifest_hash(manifest()) == manifest_hash(manifest())
    assert len(manifest_hash(manifest())) == 64


def test_the_manifest_names_the_versions_of_everything_frozen() -> None:
    content = manifest()
    assert content["selection_rule"] == {
        "version": "1-provisional",
        "shortlist_size": 5,
        "eligibility_version": "1-provisional",
        "max_drawdown": 0.3,
        "max_turnover": 24.0,
        "min_exposure": 0.2,
    }
    assert (content["dsl_version"], content["sampler_version"], content["prompt_version"]) == (
        "1",
        1,
        2,
    )
    assert content["config_sha256"] == make_config().sha256()
    assert content["runs"][0]["candidates"] == ["a" * 64, None, "b" * 64]


def test_the_time_of_the_freeze_is_not_part_of_the_hash(tmp_path: Path) -> None:
    early, late = FakeClock(), FakeClock()
    late.utc_now()
    first = write_manifest(tmp_path / "a.json", manifest(), early)
    second = write_manifest(tmp_path / "b.json", manifest(), late)
    assert first["timing"] != second["timing"]
    assert first[HASH_KEY] == second[HASH_KEY] == manifest_hash(manifest())
    assert read_manifest(tmp_path / "a.json") == first


def test_a_manifest_that_was_edited_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "freeze_manifest.json"
    write_manifest(path, manifest(), FakeClock())
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["selection_rule"]["max_drawdown"] = 0.5
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(FreezeError, match="does not match its own hash"):
        read_manifest(path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(FreezeError, match="not a freeze manifest"):
        read_manifest(path)
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(FreezeError, match="cannot be read"):
        read_manifest(path)


# --- the ledger ------------------------------------------------------------------------------


def entry(freeze: str) -> dict[str, Any]:
    return {"record": "holdout", "freeze_sha256": freeze, "results_sha256": "r" * 64}


def test_a_ledger_that_does_not_exist_is_empty(tmp_path: Path) -> None:
    assert read_ledger(tmp_path / "none.jsonl") == []
    assert find_entry(tmp_path / "none.jsonl", "a") is None


def test_entries_are_appended_one_line_each_and_found_by_their_freeze(tmp_path: Path) -> None:
    path = tmp_path / "results" / "holdout_ledger.jsonl"  # the directory is created
    append_entry(path, entry("a" * 64))
    first = path.read_bytes()
    append_entry(path, entry("b" * 64))
    # Appending never rewrites what is there.
    assert path.read_bytes().startswith(first)
    assert path.read_text(encoding="utf-8").count("\n") == 2
    assert [item["freeze_sha256"] for item in read_ledger(path)] == ["a" * 64, "b" * 64]
    assert find_entry(path, "b" * 64) == entry("b" * 64)
    assert find_entry(path, "c" * 64) is None


def test_a_freeze_gets_one_line_only(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    append_entry(path, entry("a" * 64))
    with pytest.raises(LedgerError, match="already has an entry"):
        append_entry(path, entry("a" * 64))
    assert len(read_ledger(path)) == 1


def test_a_damaged_ledger_is_an_error_not_an_empty_ledger(tmp_path: Path) -> None:
    # Reading a broken ledger as "no holdout was evaluated" would allow a second look.
    path = tmp_path / "ledger.jsonl"
    append_entry(path, entry("a" * 64))
    path.write_text(path.read_text(encoding="utf-8") + "{half a line\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="line 2"):
        find_entry(path, "a" * 64)
    path.write_text('{"record": "holdout"}\n', encoding="utf-8")
    with pytest.raises(LedgerError, match="not a ledger entry"):
        read_ledger(path)


def test_the_ledger_holds_three_kinds_of_line_and_a_freeze_is_found_by_kind(
    tmp_path: Path,
) -> None:
    # D-82: besides the holdout, a final run's search on protected data and
    # every validation are recorded.
    path = tmp_path / "ledger.jsonl"
    search = {"record": "research", "config_sha256": "c" * 64, "run_id": "t", "part": "market"}
    validated = {"record": "validation", "freeze_sha256": "a" * 64, "results_sha256": "v" * 64}
    append_entry(path, search)
    assert find_entry(path, "a" * 64) is None
    append_entry(path, validated)
    # A validation line is not a holdout line: the holdout was not evaluated.
    assert find_entry(path, "a" * 64) is None
    assert find_entry(path, "a" * 64, "validation") == validated
    append_entry(path, entry("a" * 64))
    assert find_entry(path, "a" * 64) == entry("a" * 64)
    assert [item["record"] for item in read_ledger(path)] == ["research", "validation", "holdout"]
    assert read_ledger(path, "research") == [search]
    assert read_ledger(path, "holdout") == [entry("a" * 64)]
    with pytest.raises(ValueError, match="a freeze has a line of the kinds"):
        find_entry(path, "a" * 64, "research")


def test_a_search_may_be_recorded_twice_a_validation_once(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    search = {"record": "research", "config_sha256": "c" * 64}
    append_entry(path, search)
    append_entry(path, search)  # started again: that is what the second line says
    validated = {"record": "validation", "freeze_sha256": "a" * 64, "results_sha256": "v" * 64}
    append_entry(path, validated)
    with pytest.raises(LedgerError, match="already has an entry"):
        append_entry(path, validated)
    assert [item["record"] for item in read_ledger(path)] == ["research", "research", "validation"]


@pytest.mark.parametrize(
    "line",
    [
        {"freeze_sha256": "a" * 64},  # no kind
        {"record": "peek", "freeze_sha256": "a" * 64},  # an unknown kind
        {"record": "research", "freeze_sha256": "a" * 64},  # a search is of a configuration
        {"record": "validation", "config_sha256": "c" * 64},  # a validation is of a freeze
        {"record": "holdout", "freeze_sha256": 7},
    ],
)
def test_a_line_that_is_not_one_of_the_three_kinds_is_neither_written_nor_read(
    tmp_path: Path, line: dict[str, Any]
) -> None:
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(LedgerError, match="not a ledger entry"):
        append_entry(path, line)
    assert not path.exists()
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="not a ledger entry"):
        read_ledger(path)
