"""The report page: self-contained, complete, and showing the numbers it was given.

The numbers themselves are tested in test_analysis.py. Here a real small
benchmark with a control part is analysed once, and the page that `render`
makes of it is read back as text.
"""

import copy
import dataclasses
import math
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.bench.analysis import BOOTSTRAP, analyse
from phantom_alpha.bench.control import control_analysis
from phantom_alpha.bench.protocol import (
    freeze_stage,
    holdout_stage,
    research_stage,
    validation_stage,
)
from phantom_alpha.bench.report import HEIGHT, WIDTH, interval, nice_ticks, num, render, share
from tests.bench.helpers import make_bench, mock_llm
from tests.bench.test_control_analysis import control_bench

FAST = dataclasses.replace(BOOTSTRAP, n_resamples=200)
# Elements that have no closing tag in HTML.
VOID = {"meta", "br", "hr", "img", "input", "link", "line", "circle", "path"}


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The analysed results of a benchmark with a market part, a control part and a long run."""
    bench = control_bench(tmp_path_factory.mktemp("report"))
    research_stage(bench, mock_llm())
    freeze_stage(bench)
    validation_stage(bench)
    holdout_stage(bench)
    control_analysis(bench)
    return analyse(bench.directory, FAST)


@pytest.fixture(scope="module")
def page(report: dict[str, Any]) -> str:
    return render(report)


class Structure(HTMLParser):
    """Checks that every opened element is closed, in order, and collects the text."""

    def __init__(self) -> None:
        super().__init__()
        self.open: list[str] = []
        self.problems: list[str] = []
        self.text: list[str] = []
        self.attributes: list[tuple[str, str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.attributes += [(tag, name, value) for name, value in attrs]
        if tag not in VOID:
            self.open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        if not self.open or self.open[-1] != tag:
            self.problems.append(f"</{tag}> closes {self.open[-1:] or 'nothing'}")
        else:
            self.open.pop()

    def handle_data(self, data: str) -> None:
        # The style sheet and the titles (of the page and of each chart, read
        # by screen readers) are not text a reader sees on the page.
        if not self.open or self.open[-1] not in ("style", "title"):
            self.text.append(data)


def parsed(page: str) -> Structure:
    structure = Structure()
    structure.feed(page)
    structure.close()
    return structure


def visible(page: str) -> str:
    """The text of the page as a reader sees it, with whitespace collapsed."""
    return " ".join(" ".join(parsed(page).text).split())


# --- self-contained ----------------------------------------------------------------------


def test_the_page_is_one_document_whose_elements_are_all_closed(page: str) -> None:
    assert page.startswith("<!doctype html>")
    structure = parsed(page)
    assert structure.problems == [] and structure.open == []
    assert page.count("<html") == 1 and page.rstrip().endswith("</html>")


def test_the_page_needs_no_network_and_no_other_file(page: str) -> None:
    # No address of another machine, no script, nothing loaded from elsewhere.
    for forbidden in (
        "http://",
        "https://",
        "//cdn",
        "<script",
        "<link",
        "<img",
        "<iframe",
        "@import",
    ):
        assert forbidden not in page
    for tag, name, value in parsed(page).attributes:
        assert name not in ("src", "href", "srcset", "action"), (tag, name, value)
        assert not name.startswith("on"), (tag, name)  # no event handlers either
    assert "url(" not in page  # nothing fetched from the style sheet


def test_the_same_numbers_give_the_same_page(report: dict[str, Any], page: str) -> None:
    assert render(copy.deepcopy(report)) == page


def test_every_chart_stays_inside_its_frame(page: str) -> None:
    # A line drawn outside the drawing is a line nobody sees. (The first
    # version of the page had axes that did not cover the data; this test is
    # the result.)
    charts = re.findall(r'<svg viewBox="0 0 (\d+) (\d+)"(.*?)</svg>', page, flags=re.DOTALL)
    assert len(charts) >= 6  # per part: by attempt, by time, decay, differences
    checked = 0
    for width, height, content in charts:
        assert int(width) == WIDTH and int(height) >= HEIGHT - 200
        for path in re.findall(r'<path class="series[^"]*" d="([^"]+)"', content):
            x = 0.0
            for command, numbers in re.findall(r"([MLHV])([-0-9. ]+)", path):
                values = [float(value) for value in numbers.split()]
                xs = values[0::2] if command in "ML" else (values if command == "H" else [])
                ys = values[1::2] if command in "ML" else (values if command == "V" else [])
                for x in xs:
                    assert -0.5 <= x <= int(width) + 0.5
                for y in ys:
                    assert -0.5 <= y <= int(height) + 0.5
                    checked += 1
    assert checked > 50


# --- what the page says ------------------------------------------------------------------


def test_the_page_names_the_run_and_what_was_frozen(report: dict[str, Any], page: str) -> None:
    text = visible(page)
    run = report["run"]
    assert f"Phantom Alpha: {run['name']}" in text
    assert run["freeze_sha256"] in text
    assert "drawdown at most 30%, turnover at most 24 a year, exposure at least 20%" in text
    assert "version 1-provisional: the 5 eligible strategies" in text  # the fixture's rule
    assert "5 basis points" in text
    assert "language 1, prompt 2, sampler 1" in text
    assert "This run used the mock model." in text
    assert "An exploratory run." in text


def test_the_page_lists_invalid_failed_and_duplicate_attempts(
    report: dict[str, Any], page: str
) -> None:
    text = visible(page)
    for heading in (
        "invalid JSON",
        "invalid strategy",
        "duplicate, same strategy",
        "duplicate, same positions",
        "evaluation failed",
        "model failed",
    ):
        assert heading in text
    # The row of the LLM agent on the market part carries the counts of the analysis.
    total = report["parts"][0]["attempts"]["llm"]["total"]
    row = (
        f"LLM agent {report['parts'][0]['attempts']['llm']['runs']} "
        f"{report['parts'][0]['attempts']['llm']['attempts']} {total['ok']} {total['eligible']} "
        f"{total['invalid_json']} {total['invalid_strategy']} {total['duplicate_canonical']} "
        f"{total['duplicate_behaviour']} {total['eval_error']} {total['llm_error']}"
    )
    assert row in text


def test_every_part_has_its_sections(report: dict[str, Any], page: str) -> None:
    text = visible(page)
    assert text.count("How the attempts ended") == len(report["parts"]) == 2
    for heading in (
        "Best eligible research Sharpe so far",
        "From research to holdout",
        "Holdout Sharpe across seeds",
        "Differences in holdout Sharpe",
        "Does the research ranking predict the validation ranking?",
        "Other cost levels",
        "Time-matched random search (secondary analysis)",
    ):
        assert text.count(heading) == 2
    assert "Part market" in text and "Part control" in text


def test_the_comparisons_are_shown_with_both_intervals_and_their_number(
    report: dict[str, Any], page: str
) -> None:
    text = visible(page)
    assert f"This page makes {report['comparisons']} comparisons" in text
    first = report["parts"][0]["differences"][0]
    assert "LLM agent − random search" in text
    assert num(first["mean"]) in text
    assert interval(first["seeds_interval"]) in text
    assert interval(first["days_interval"]["21"]) in text
    found = sum(1 for item in report["parts"][0]["differences"] if item["distinguishable"])
    assert f"{found} of 11 differences have both intervals excluding zero." in text
    assert "No winner is declared unless both intervals of a difference exclude zero." in text


def test_the_control_section_shows_the_three_quantities_with_intervals_and_seeds(
    report: dict[str, Any], page: str
) -> None:
    text = visible(page)
    control = report["control"]
    assert "The no-alpha control (part control)" in text
    for name in ("phantom-alpha rate (research)", "false-pass rate (holdout)", "Sharpe inflation"):
        assert name in text
    for label, entry in control["systems"].items():
        # "k of n (rate) [low, high]": the count, the seeds behind it, the interval.
        assert share(entry["phantom_alpha"]) in text, label
        assert share(entry["false_pass"]) in text, label
        assert f"(n={entry['inflation']['seeds']})" in text
    assert f"{control['seeds']} seeds a rate is known only roughly" in text
    reference = control["reference"]
    assert f"Reference: random search on {reference['markets']} further control markets" in text
    assert share(reference["phantom_alpha"]) in text and share(reference["false_pass"]) in text


def test_a_run_that_stopped_after_research_gets_a_page_that_says_so(tmp_path: Path) -> None:
    bench = make_bench(tmp_path)
    research_stage(bench, mock_llm())
    text = visible(render(analyse(tmp_path, FAST)))
    assert "This run has not been evaluated." in text
    assert "research only, not frozen" in text
    assert "How the attempts ended" in text and "Best eligible research Sharpe so far" in text
    for absent in ("Differences in holdout Sharpe", "From research to holdout", "no-alpha control"):
        assert absent not in text


def test_the_mock_warning_appears_only_for_the_mock_model(report: dict[str, Any]) -> None:
    real = copy.deepcopy(report)
    real["run"]["model"]["model"] = "qwen3.5:9b-q4_K_M"
    text = visible(render(real))
    assert "This run used the mock model." not in text
    assert "model qwen3.5:9b-q4_K_M" in text


def test_a_final_run_is_not_called_exploratory(report: dict[str, Any]) -> None:
    final = copy.deepcopy(report)
    final["run"]["kind"] = "final"
    assert "An exploratory run." not in visible(render(final))


def test_text_from_a_run_cannot_inject_markup(report: dict[str, Any]) -> None:
    hostile = copy.deepcopy(report)
    hostile["run"]["name"] = '<script>alert("x")</script>'
    hostile["run"]["model"]["model"] = '"><img src=x onerror=alert(1)>'
    hostile["parts"][0]["datasets"] = ["<b>data</b>"]
    page = render(hostile)
    assert "<script" not in page and "<img" not in page and "<b>data" not in page
    assert "&lt;script&gt;" in page
    assert parsed(page).problems == []


# --- formatting --------------------------------------------------------------------------


def test_numbers_are_written_for_reading() -> None:
    assert num(0.756) == "0.76"
    assert num(-0.5) == "−0.50"  # a minus sign, not a hyphen
    assert num(12345) == "12,345"
    assert num(None) == "–" and num(math.nan) == "–"
    assert num(0.12345, 3) == "0.123"
    assert interval([-0.25, 1.0]) == "[−0.25, 1.00]" and interval(None) == "–"
    assert share({"successes": 3, "trials": 8, "rate": 0.375, "low": 0.0852, "high": 0.7551}) == (
        "3 of 8 (0.38) [0.09, 0.76]"
    )


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (0.26, 0.71),
        (-1.5, 0.3),
        (0.0, 1.0),
        (1.0, 20.0),
        (3.0, 3.0),
        (-0.004, 0.011),
        (120.0, 9800.0),
    ],
)
def test_ticks_are_round_evenly_spaced_and_cover_the_data(low: float, high: float) -> None:
    ticks = nice_ticks(low, high)
    assert ticks[0] <= low and ticks[-1] >= high  # nothing is drawn outside the axis
    assert 2 <= len(ticks) <= 12
    steps = [later - earlier for earlier, later in zip(ticks, ticks[1:], strict=False)]
    assert all(step == pytest.approx(steps[0]) for step in steps)
    # The step is 1, 2 or 5 times a power of ten.
    mantissa = steps[0] / 10.0 ** math.floor(math.log10(steps[0]) + 1e-9)
    assert any(mantissa == pytest.approx(m) for m in (1.0, 2.0, 5.0, 10.0))
