"""The report: one self-contained HTML page (PLAN.md section 8.5, milestone M8).

    render(report) -> str

`report` is the dict bench/analysis.py computes. This module only formats: it
computes no statistic, reads no file and holds no price. Every number on the
page is in report.json, next to the page.

Self-contained means: one file, the style sheet and the charts inside it, no
script, no font, no image and no address of any other machine. It opens from
the disk without a network, and the same report.json always gives the same
bytes (there is no "generated at" time on the page).

No template engine and no plotting library (D-75). The page is built with
Python's string formatting and `html.escape`; the charts are SVG, a text
format for drawings that every browser shows, written here element by
element. That is about three hundred lines of plain code in exchange for no
dependency, and a page whose bytes do not change with a library's version.

Every piece of text that comes from a run (names, versions, model tags) goes
through `html.escape` before it is put on the page.
"""

import html
import math
from collections.abc import Mapping, Sequence
from typing import Any

MOCK_MODEL = "mock"
PERIODS = ("research", "validation", "holdout")
BASELINES = ("buy_and_hold", "momentum_12_1")
# What the labels of analysis.py are called on the page.
NAMES = {
    "random": "random search",
    "llm": "LLM agent",
    "llm_reflect": "LLM agent + reflection",
    "random_long": "random search, long run",
    "random@llm": "random search, agent's time",
    "random@llm_reflect": "random search, reflecting agent's time",
    "buy_and_hold": "buy and hold",
    "momentum_12_1": "momentum 12-1",
}
# Each label keeps one colour and one line pattern on every chart of the page
# (the classes s1..s7 of the style sheet). Colour is never the only cue: the
# lines also differ in their dashes and each is named at its end.
SERIES_CLASS = {
    "random": "s1",
    "llm": "s2",
    "llm_reflect": "s3",
    "random_long": "s4",
    "random@llm": "s4",
    "random@llm_reflect": "s5",
    "buy_and_hold": "s6",
    "momentum_12_1": "s7",
}

STYLE = """
:root { --bg:#fbfbf9; --fg:#1d1f23; --muted:#5d636d; --line:#d9dbdf; --panel:#f1f2f0;
  --warn-bg:#fff4d6; --warn-fg:#5a4300; --accent:#0b5fa5;
  --s1:#0072b2; --s2:#d55e00; --s3:#009e73; --s4:#8a4f9e; --s5:#b8860b; --s6:#555b66; --s7:#8a8f98; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#16181c; --fg:#e7e9ec; --muted:#a2a8b3; --line:#343841; --panel:#1f2228;
    --warn-bg:#3d3212; --warn-fg:#f3dfa0; --accent:#7cc0f5;
    --s1:#56b4e9; --s2:#ff8a4c; --s3:#2fd1a0; --s4:#c9a0dc; --s5:#f0c04a; --s6:#aab0bb; --s7:#7d838d; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font: 16px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 1.7rem; margin: 0 0 4px; }
h2 { font-size: 1.3rem; margin: 44px 0 8px; padding-top: 14px; border-top: 2px solid var(--line); }
h3 { font-size: 1.05rem; margin: 28px 0 6px; }
p { margin: 8px 0; max-width: 78ch; }
.muted { color: var(--muted); }
.note { background: var(--panel); border-left: 4px solid var(--accent); padding: 10px 14px; margin: 14px 0; }
.warn { background: var(--warn-bg); color: var(--warn-fg); border-left: 4px solid #c99700;
  padding: 10px 14px; margin: 14px 0; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; margin: 10px 0; font-size: 0.92rem; font-variant-numeric: tabular-nums; }
th, td { padding: 4px 10px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
th { font-weight: 600; background: var(--panel); }
th:first-child, td:first-child { text-align: left; }
td.text, th.text { text-align: left; }
tr.secondary td { color: var(--muted); font-style: italic; }
code { font: 0.86em ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
dl.facts { display: grid; grid-template-columns: max-content 1fr; gap: 2px 16px; margin: 12px 0; font-size: 0.92rem; }
dl.facts dt { color: var(--muted); } dl.facts dd { margin: 0; overflow-wrap: anywhere; }
details { margin: 10px 0; } summary { cursor: pointer; color: var(--accent); }
svg { width: 100%; height: auto; max-width: 780px; display: block; margin: 8px 0; }
svg text { fill: var(--fg); font: 12px -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
svg .axis { stroke: var(--muted); stroke-width: 1; fill: none; }
svg .grid { stroke: var(--line); stroke-width: 1; }
svg .zero { stroke: var(--fg); stroke-width: 1; stroke-dasharray: 3 3; }
svg .tick { fill: var(--muted); }
svg .series { fill: none; stroke-width: 2; }
svg .thin { stroke-width: 1.5; } svg .thick { stroke-width: 5; stroke-linecap: butt; opacity: 0.55; }
.s1 { stroke: var(--s1); } .s2 { stroke: var(--s2); } .s3 { stroke: var(--s3); stroke-dasharray: 7 3; }
.s4 { stroke: var(--s4); stroke-dasharray: 2 3; } .s5 { stroke: var(--s5); stroke-dasharray: 9 3 2 3; }
.s6 { stroke: var(--s6); stroke-dasharray: 1 3; } .s7 { stroke: var(--s7); stroke-dasharray: 5 5; }
text.s1 { fill: var(--s1); stroke: none; } text.s2 { fill: var(--s2); stroke: none; }
text.s3 { fill: var(--s3); stroke: none; } text.s4 { fill: var(--s4); stroke: none; }
text.s5 { fill: var(--s5); stroke: none; } text.s6 { fill: var(--s6); stroke: none; }
text.s7 { fill: var(--s7); stroke: none; }
svg .dot { stroke: none; } circle.s1 { fill: var(--s1); } circle.s2 { fill: var(--s2); }
circle.s3 { fill: var(--s3); } circle.s4 { fill: var(--s4); } circle.s5 { fill: var(--s5); }
circle.s6 { fill: var(--s6); } circle.s7 { fill: var(--s7); }
svg .mark { fill: var(--fg); stroke: none; } svg .bar { stroke: var(--fg); }
"""


# --- small formatting helpers --------------------------------------------------------------------


def esc(value: object) -> str:
    """Any value as text that is safe inside HTML."""
    return html.escape(str(value), quote=True)


def name_of(label: str) -> str:
    return NAMES.get(label, label)


def num(value: object, digits: int = 2) -> str:
    """A number for a table; an en dash for a value that does not exist."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    assert isinstance(value, float)
    return f"{value:.{digits}f}".replace("-", "−")  # a real minus sign, as wide as a plus


def interval(pair: Sequence[float] | None, digits: int = 2) -> str:
    if pair is None:
        return "–"
    return f"[{num(float(pair[0]), digits)}, {num(float(pair[1]), digits)}]"


def share(entry: Mapping[str, Any]) -> str:
    """A rate of the control: "3 of 8 (0.38) [0.09, 0.76]"."""
    return (
        f"{entry['successes']} of {entry['trials']} ({num(float(entry['rate']))}) "
        f"{interval((entry['low'], entry['high']))}"
    )


def seconds(value: float | None) -> str:
    if value is None:
        return "–"
    if value < 1.0:
        return f"{value * 1000:.0f} ms"
    return f"{value:,.1f} s" if value < 100 else f"{value:,.0f} s"


def table(
    head: Sequence[str], rows: Sequence[Sequence[str]], secondary: Sequence[bool] = ()
) -> str:
    """An HTML table. Cells are already formatted and escaped by the caller."""
    lines = [
        '<div class="scroll"><table>',
        "<tr>" + "".join(f"<th>{cell}</th>" for cell in head) + "</tr>",
    ]
    for index, row in enumerate(rows):
        marked = ' class="secondary"' if index < len(secondary) and secondary[index] else ""
        lines.append(f"<tr{marked}>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    lines.append("</table></div>")
    return "\n".join(lines)


# --- charts --------------------------------------------------------------------------------------

WIDTH, HEIGHT = 780, 320
LEFT, RIGHT, TOP, BOTTOM = 54, 250, 14, 44


def nice_ticks(low: float, high: float, wanted: int = 5) -> list[float]:
    """Round tick values that COVER [low, high]: the first is at or below
    `low`, the last at or above `high`, in steps of 1, 2 or 5 times a power of
    ten. An axis drawn from the first to the last tick contains every value.
    """
    if not high > low:
        low, high = low - 0.5, high + 0.5
    raw = (high - low) / wanted
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1.0, 2.0, 5.0, 10.0) if m * power >= raw)
    first = math.floor(low / step + 1e-9)
    last = math.ceil(high / step - 1e-9)
    # Whole multiples of the step, rounded to hide binary noise such as 0.30000000000000004.
    return [round(k * step, 10) for k in range(first, last + 1)]


class Scale:
    """Maps data values to positions on the drawing, linearly or by their logarithm."""

    def __init__(
        self, low: float, high: float, start: float, end: float, log: bool = False
    ) -> None:
        self.low, self.high, self.start, self.end, self.log = low, high, start, end, log

    def at(self, value: float) -> float:
        low, high = self.low, self.high
        if self.log:
            value, low, high = math.log10(value), math.log10(low), math.log10(high)
        if high == low:
            return (self.start + self.end) / 2
        return self.start + (value - low) / (high - low) * (self.end - self.start)


def _frame(x_label: str, y_label: str, y: Scale, y_ticks: Sequence[float]) -> list[str]:
    """The parts every chart shares: horizontal grid lines, the two axes, their labels."""
    right, bottom = WIDTH - RIGHT, HEIGHT - BOTTOM
    parts = []
    for tick in y_ticks:
        position = y.at(tick)
        parts.append(
            f'<line class="grid" x1="{LEFT}" y1="{position:.1f}" x2="{right}" y2="{position:.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{LEFT - 6}" y="{position + 4:.1f}" text-anchor="end">{num(tick)}</text>'
        )
    if y.low < 0.0 < y.high:
        parts.append(
            f'<line class="zero" x1="{LEFT}" y1="{y.at(0.0):.1f}" x2="{right}" y2="{y.at(0.0):.1f}"/>'
        )
    parts.append(f'<path class="axis" d="M{LEFT} {TOP} V{bottom} H{right}"/>')
    parts.append(
        f'<text x="{(LEFT + right) / 2:.0f}" y="{HEIGHT - 8}" text-anchor="middle">{esc(x_label)}</text>'
    )
    parts.append(
        f'<text transform="translate(13 {(TOP + bottom) / 2:.0f}) rotate(-90)" text-anchor="middle">'
        f"{esc(y_label)}</text>"
    )
    return parts


def _end_labels(ends: Sequence[tuple[float, str, str]]) -> list[str]:
    """Name each line at its right end, moving labels apart where they would overlap.

    `ends` holds (vertical position, label, class) per line.
    """
    parts = []
    placed = TOP - 20.0
    for position, label, css in sorted(ends):
        placed = max(position, placed + 14.0)
        parts.append(
            f'<text class="{css}" x="{WIDTH - RIGHT + 8}" y="{placed + 4:.1f}">{esc(name_of(label))}</text>'
        )
    return parts


def line_chart(
    series: Mapping[str, tuple[Sequence[float], Sequence[float | None]]],
    x_label: str,
    y_label: str,
    title: str,
    log_x: bool = False,
    steps: bool = True,
) -> str:
    """Lines of (x, y) points, one per label; a None y breaks the line.

    With `steps` a line keeps its value until the next point and then jumps,
    which is what a best-so-far curve does.
    """
    points = [
        (x, y_value)
        for xs, ys in series.values()
        for x, y_value in zip(xs, ys, strict=True)
        if y_value is not None
    ]
    if not points:
        return '<p class="muted">No eligible strategy was found, so there is nothing to draw.</p>'
    all_x = [x for xs, _ in series.values() for x in xs]
    x_low, x_high = min(all_x), max(all_x)
    y_ticks = nice_ticks(min(p[1] for p in points), max(p[1] for p in points))
    x = Scale(x_low, x_high, LEFT, WIDTH - RIGHT, log_x)
    y = Scale(y_ticks[0], y_ticks[-1], HEIGHT - BOTTOM, TOP)
    parts = [
        f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{esc(title)}">',
        f"<title>{esc(title)}</title>",
        *_frame(x_label, y_label, y, y_ticks),
    ]
    if log_x:
        exponent = math.ceil(math.log10(x_low))
        while 10.0**exponent <= x_high:
            tick = 10.0**exponent
            parts.append(
                f'<text class="tick" x="{x.at(tick):.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">'
                f"{esc(seconds(tick))}</text>"
            )
            exponent += 1
    else:
        for tick in nice_ticks(x_low, x_high, 8):
            if tick == int(tick) and x_low <= tick <= x_high:
                parts.append(
                    f'<text class="tick" x="{x.at(tick):.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">'
                    f"{int(tick)}</text>"
                )
    ends = []
    for label, (xs, ys) in series.items():
        css = SERIES_CLASS.get(label, "s6")
        path = []
        last: tuple[float, float] | None = None
        for x_value, y_value in zip(xs, ys, strict=True):
            if y_value is None:
                continue
            px, py = x.at(x_value), y.at(y_value)
            if last is None:
                path.append(f"M{px:.1f} {py:.1f}")
            elif steps:
                path.append(f"H{px:.1f} V{py:.1f}")
            else:
                path.append(f"L{px:.1f} {py:.1f}")
            last = (px, py)
        if last is None:
            continue
        if steps:  # a best-so-far curve keeps its last value to the end of the run
            path.append(f"H{x.at(xs[-1]):.1f}")
        parts.append(f'<path class="series {css}" d="{" ".join(path)}"/>')
        ends.append((last[1], label, css))
    parts += _end_labels(ends)
    parts.append("</svg>")
    return "\n".join(parts)


def interval_chart(rows: Sequence[Mapping[str, Any]], title: str) -> str:
    """One row per comparison: the mean difference as a dot, the days interval
    as a thick bar and the seeds interval as a thin one, against a zero line."""
    if not rows:
        return ""
    row_height = 26
    left, height = 420, TOP + row_height * len(rows) + BOTTOM
    values = [0.0]
    for row in rows:
        values += [*row["seeds_interval"], *row["days_interval"]["21"], row["mean"]]
    ticks = nice_ticks(min(values), max(values))
    x = Scale(ticks[0], ticks[-1], left, WIDTH - 24)
    bottom = height - BOTTOM
    parts = [
        f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{esc(title)}">',
        f"<title>{esc(title)}</title>",
    ]
    for tick in ticks:
        parts.append(
            f'<line class="grid" x1="{x.at(tick):.1f}" y1="{TOP}" x2="{x.at(tick):.1f}" y2="{bottom}"/>'
        )
        parts.append(
            f'<text class="tick" x="{x.at(tick):.1f}" y="{bottom + 16}" text-anchor="middle">{num(tick)}</text>'
        )
    parts.append(
        f'<line class="zero" x1="{x.at(0.0):.1f}" y1="{TOP}" x2="{x.at(0.0):.1f}" y2="{bottom}"/>'
    )
    for index, row in enumerate(rows):
        middle = TOP + row_height * index + row_height / 2
        text = f"{name_of(row['first'])} − {name_of(row['second'])}"
        style = ' font-style="italic"' if row["secondary"] else ""
        parts.append(
            f'<text x="{left - 10}" y="{middle + 4:.1f}" text-anchor="end"{style}>{esc(text)}</text>'
        )
        low, high = row["days_interval"]["21"]
        parts.append(
            f'<line class="bar thick" x1="{x.at(low):.1f}" y1="{middle:.1f}" x2="{x.at(high):.1f}" y2="{middle:.1f}"/>'
        )
        low, high = row["seeds_interval"]
        parts.append(
            f'<line class="bar thin" x1="{x.at(low):.1f}" y1="{middle:.1f}" x2="{x.at(high):.1f}" y2="{middle:.1f}"/>'
        )
        parts.append(
            f'<circle class="mark" cx="{x.at(row["mean"]):.1f}" cy="{middle:.1f}" r="3.5"/>'
        )
    parts.append(
        f'<text x="{(left + WIDTH - 24) / 2:.0f}" y="{height - 8}" text-anchor="middle">'
        "difference in holdout Sharpe ratio (first minus second)</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def decay_chart(decay: Mapping[str, Mapping[str, Any]], title: str) -> str:
    """The median Sharpe ratio on research, validation and holdout, one line per label."""
    series = {}
    for label, entry in decay.items():
        ys = [entry[period] for period in PERIODS]
        if any(value is not None for value in ys):
            series[label] = ([0.0, 1.0, 2.0], ys)
    values = [value for _, ys in series.values() for value in ys if value is not None]
    if not values:
        return ""
    ticks = nice_ticks(min(values), max(values))
    x = Scale(0.0, 2.0, LEFT + 50, WIDTH - RIGHT - 30)
    y = Scale(ticks[0], ticks[-1], HEIGHT - BOTTOM, TOP)
    parts = [
        f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{esc(title)}">',
        f"<title>{esc(title)}</title>",
        *_frame("", "median Sharpe ratio", y, ticks),
    ]
    for index, period in enumerate(PERIODS):
        parts.append(
            f'<text class="tick" x="{x.at(float(index)):.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">'
            f"{period}</text>"
        )
    ends = []
    for label, (xs, ys) in series.items():
        css = SERIES_CLASS.get(label, "s6")
        drawn = [(x.at(a), y.at(b)) for a, b in zip(xs, ys, strict=True) if b is not None]
        path = " ".join(
            f"{'M' if k == 0 else 'L'}{px:.1f} {py:.1f}" for k, (px, py) in enumerate(drawn)
        )
        parts.append(f'<path class="series {css}" d="{path}"/>')
        parts += [
            f'<circle class="dot {css}" cx="{px:.1f}" cy="{py:.1f}" r="3"/>' for px, py in drawn
        ]
        ends.append((drawn[-1][1], label, css))
    parts += _end_labels(ends)
    parts.append("</svg>")
    return "\n".join(parts)


# --- the sections of the page --------------------------------------------------------------------


def _facts(report: Mapping[str, Any]) -> str:
    run = report["run"]
    model = run.get("model") or {}
    rule = run.get("selection_rule")
    limits = run["eligibility"]
    rows = [
        ("run", f"{esc(run['name'])} ({esc(run['kind'])})"),
        (
            "state",
            "evaluated: research, freeze, validation and holdout are done"
            if run["evaluated"]
            else ("frozen, not evaluated" if run["frozen"] else "research only, not frozen"),
        ),
        ("freeze hash", f"<code>{esc(run['freeze_sha256'])}</code>" if run["frozen"] else "–"),
        ("frozen at", esc(run.get("frozen_utc") or "–")),
        (
            "eligible if",
            f"drawdown at most {limits['max_drawdown']:.0%}, turnover at most "
            f"{limits['max_turnover']:g} a year, exposure at least {limits['min_exposure']:.0%} "
            f"(limits version {esc(limits['version'])})",
        ),
        (
            "selection rule",
            f"version {esc(rule['version'])}: the {rule['shortlist_size']} eligible strategies with "
            "the best research Sharpe are scored on validation; the best of them that is eligible "
            "there is selected"
            if rule
            else "–",
        ),
        ("costs", f"{run['cost_bps']:g} basis points on traded value"),
        (
            "model",
            ", ".join(f"{esc(key)} {esc(value)}" for key, value in model.items())
            if model
            else "no LLM system",
        ),
        (
            "versions",
            f"code {esc(run['code_version'])}, commit <code>{esc(run['git_commit'])}</code>, "
            f"language {esc(run['dsl_version'])}, prompt {esc(run.get('prompt_version', '–'))}, "
            f"sampler {esc(run.get('sampler_version', '–'))}",
        ),
        (
            "ran on",
            ", ".join(f"{esc(key)} {esc(value)}" for key, value in run["environment"].items())
            if run.get("environment")
            else "not recorded",
        ),
        (
            "report made by",
            f"the code at commit <code>{esc(run['report_commit'])}</code>"
            if run.get("report_commit")
            else "code whose commit was not recorded",
        ),
    ]
    return '<dl class="facts">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>"


def _reading(report: Mapping[str, Any]) -> str:
    settings = report["settings"]
    blocks = ", ".join(str(block) for block in settings["other_blocks"])
    return f"""
<h2>How to read this page</h2>
<p><strong>Research numbers are biased upwards.</strong> A system tries many strategies on the
research period and keeps the best: part of that best result is luck. The validation period is
used once per run, to choose among {esc(_shortlist(report))} shortlisted strategies. The holdout
period was looked at once, after everything was frozen; it is the only unbiased number here.</p>
<p><strong>Two kinds of uncertainty, kept apart.</strong> The <em>seeds interval</em> resamples
the runs: would the result repeat with other runs of the same system on this market history?
The <em>days interval</em> resamples the days of the holdout in blocks of {settings["mean_block"]}
days on average (also shown for {blocks}), the same days for both sides of a comparison: would it
repeat over another stretch of history? All seeds of the market part share one history: they are
several runs, and one market observation. With few seeds the seeds interval is too narrow: it
can never reach beyond the smallest and the largest seed.</p>
<p><strong>No winner is declared</strong> unless both intervals of a difference exclude zero.
Every interval is a {settings["confidence"]:.0%} interval from {settings["n_resamples"]:,}
resamples. This page makes {report["comparisons"]} comparisons, so about
{report["comparisons"] * (1 - settings["confidence"]):.1f} of them would exclude zero by chance
alone if no system differed from another.</p>
<p>A run that selected nothing holds cash. It is counted with a Sharpe ratio of 0, never left
out, and the tables say how many runs that concerns.</p>
"""


def _shortlist(report: Mapping[str, Any]) -> str:
    rule = report["run"].get("selection_rule")
    return str(rule["shortlist_size"]) if rule else "a few"


def _attempts(part: Mapping[str, Any]) -> str:
    head = [
        "system",
        "runs",
        "attempts",
        "evaluated",
        "eligible",
        "invalid JSON",
        "invalid strategy",
        "duplicate, same strategy",
        "duplicate, same positions",
        "evaluation failed",
        "model failed",
    ]
    rows = []
    for system, entry in part["attempts"].items():
        total = entry["total"]
        rows.append(
            [
                esc(name_of(system)),
                num(entry["runs"]),
                num(entry["attempts"]),
                num(total["ok"]),
                num(total["eligible"]),
                num(total["invalid_json"]),
                num(total["invalid_strategy"]),
                num(total["duplicate_canonical"]),
                num(total["duplicate_behaviour"]),
                num(total["eval_error"]),
                num(total["llm_error"]),
            ]
        )
    return (
        "<h3>How the attempts ended</h3>"
        "<p>Every attempt counts against the budget, whatever its outcome. Summed over the seeds.</p>"
        + table(head, rows)
    )


def _curves(part: Mapping[str, Any]) -> str:
    by_attempt = {}
    by_time = {}
    for system, curves in part["curves"].items():
        median = curves["by_attempt"]["median"]
        if median:
            by_attempt[system] = ([float(k + 1) for k in range(len(median))], median)
        if curves["by_time"]["grid"]:
            by_time[system] = (curves["by_time"]["grid"], curves["by_time"]["median"])
    times = ", ".join(
        f"{esc(name_of(system))} {seconds(curves['median_run_seconds'])}"
        for system, curves in part["curves"].items()
    )
    return (
        "<h3>Best eligible research Sharpe so far</h3>"
        "<p>The median over the seeds. These are research numbers: the curve shows how fast a "
        "search improves its own score, not how good its strategies are.</p>"
        + line_chart(by_attempt, "attempt", "research Sharpe ratio", "Best so far, by attempt")
        + f'<p class="muted">By running time (logarithmic). Median running time of a run: {times}.</p>'
        + line_chart(
            by_time,
            "running time",
            "research Sharpe ratio",
            "Best so far, by running time",
            log_x=True,
        )
    )


def _selected(part: Mapping[str, Any]) -> str:
    decay = part["decay"]
    head = ["", "seeds", "selected a strategy", *PERIODS]
    rows = [
        [
            esc(name_of(label)),
            num(entry["seeds"]),
            num(entry["selected"]),
            *(num(entry[period]) for period in PERIODS),
        ]
        for label, entry in decay.items()
    ]
    secondary = ["@" in label for label in decay]
    detail_head = ["", "seed", "attempt", *PERIODS, "days interval of the holdout Sharpe"]
    detail = []
    for label, entries in part["selected"].items():
        for index, row in enumerate(entries):
            bounds = part["sharpe_intervals"][label][index]["blocks"]
            main = next(iter(bounds.values()))
            chosen = (
                "nothing"
                if not row["selected"]
                else ("–" if row["attempt"] is None else f"#{row['attempt']}")
            )
            detail.append(
                [
                    esc(name_of(label)),
                    str(row["seed"]),
                    chosen,
                    *(num(row[period]) for period in PERIODS),
                    interval(main) if row["selected"] else "–",
                ]
            )
    return (
        "<h3>From research to holdout</h3>"
        "<p>The median Sharpe ratio of the selected strategy on each period, over the seeds that "
        "selected one. A line that falls from left to right is the decay of a result that was "
        "partly luck.</p>"
        + decay_chart(decay, "Median Sharpe ratio by period")
        + table(head, rows, secondary)
        + "<details><summary>Every seed</summary>"
        + table(detail_head, detail)
        + "</details>"
    )


def _spread(part: Mapping[str, Any]) -> str:
    head = [
        "",
        "seeds",
        "selected",
        "min",
        "quartile 1",
        "median",
        "quartile 3",
        "max",
        "mean",
        "seeds interval of the mean",
    ]
    rows = [
        [
            esc(name_of(label)),
            num(entry["seeds"]),
            num(entry["selected"]),
            *(num(entry[key]) for key in ("min", "q1", "median", "q3", "max", "mean")),
            interval((entry["mean_low"], entry["mean_high"])),
        ]
        for label, entry in part["seed_spread"].items()
    ]
    return (
        "<h3>Holdout Sharpe across seeds</h3>"
        "<p>How repeatable each system is on this data. It says nothing about other market periods.</p>"
        + table(head, rows, ["@" in label for label in part["seed_spread"]])
    )


def _differences(part: Mapping[str, Any]) -> str:
    rows_data = part["differences"]
    head = [
        "first − second",
        "seeds",
        "mean difference",
        "seeds interval",
        "days interval",
        *(f"days, blocks of {block}" for block in list(rows_data[0]["days_interval"])[1:]),
        "selected nothing (first / second)",
        "both intervals exclude zero",
    ]
    rows = []
    for row in rows_data:
        blocks = list(row["days_interval"].values())
        rows.append(
            [
                esc(f"{name_of(row['first'])} − {name_of(row['second'])}"),
                num(row["seeds"]),
                num(row["mean"]),
                interval(row["seeds_interval"]),
                *(interval(block) for block in blocks),
                f"{row['first_selected_nothing']} / {row['second_selected_nothing']}",
                "yes" if row["distinguishable"] else "no",
            ]
        )
    found = sum(1 for row in rows_data if row["distinguishable"])
    return (
        "<h3>Differences in holdout Sharpe</h3>"
        "<p>Seed by seed, on the same data. The dot is the mean difference, the thick bar the days "
        "interval, the thin bar the seeds interval. Rows in italics are the secondary, time-matched "
        "analysis.</p>"
        + interval_chart(rows_data, "Differences in holdout Sharpe ratio")
        + table(head, rows, [row["secondary"] for row in rows_data])
        + f"<p>{found} of {len(rows_data)} differences have both intervals excluding zero.</p>"
    )


def _other_tables(part: Mapping[str, Any]) -> str:
    rank = part["rank_correlation"]
    rank_rows = [
        [
            esc(name_of(system)),
            num(entry["median"]),
            ", ".join(num(value) for value in entry["per_seed"]),
            ", ".join(str(count) for count in entry["candidates"]),
        ]
        for system, entry in rank.items()
    ]
    levels = list(next(iter(part["costs"].values())))
    cost_rows = [
        [esc(name_of(label)), *(num(entry[level]) for level in levels)]
        for label, entry in part["costs"].items()
    ]
    text = (
        "<h3>Does the research ranking predict the validation ranking?</h3>"
        "<p>Spearman's rank correlation between research and validation Sharpe across all evaluated "
        "strategies of a run. Near 0: a better research result said little about the next period.</p>"
        + table(["system", "median over seeds", "per seed", "strategies per seed"], rank_rows)
        + "<h3>Other cost levels</h3>"
        "<p>Median holdout Sharpe of the same selected strategies at each cost, in basis points. "
        "Nothing is re-selected.</p>"
        + table(
            ["", *(f"{level} bp" for level in levels)],
            cost_rows,
            ["@" in label for label in part["costs"]],
        )
    )
    matched = part.get("time_matched")
    if matched:
        rows = [
            [
                esc(name_of(system)),
                seconds(entry["limit_s"]),
                ", ".join(f"{count:,}" for count in entry["attempts"]),
                num(entry["budget"]),
                f"{entry['exhausted']} of {len(entry['attempts'])}",
            ]
            for system, entry in matched.items()
        ]
        text += (
            "<h3>Time-matched random search (secondary analysis)</h3>"
            "<p>Random search made one long run per seed. It is cut at the median running time of each "
            "LLM system, and the same selection rule is applied to the attempts finished by then. "
            "Where the budget of the long run ended before the time did, random search had less "
            "time than the agent, and the comparison is in the agent's favour.</p>"
            + table(
                [
                    "matched to",
                    "its median running time",
                    "attempts of random search in that time, per seed",
                    "budget of the long run",
                    "budget ended first",
                ],
                rows,
            )
        )
    return text


def _control(control: Mapping[str, Any]) -> str:
    head = [
        "",
        "seeds",
        "selected",
        "phantom-alpha rate (research)",
        "false-pass rate (holdout)",
        "Sharpe inflation: median [min, max]",
        "inflation of the edge over buy and hold",
    ]
    rows = []
    for label, entry in control["systems"].items():
        gap, edge = entry["inflation"], entry["edge_inflation"]
        rows.append(
            [
                esc(name_of(label)),
                num(entry["seeds"]),
                num(entry["selected"]),
                share(entry["phantom_alpha"]),
                share(entry["false_pass"]),
                f"{num(gap['median'])} {interval((gap['min'], gap['max'])) if gap['seeds'] else ''} (n={gap['seeds']})",
                f"{num(edge['median'])} {interval((edge['min'], edge['max'])) if edge['seeds'] else ''}",
            ]
        )
    reference = control["reference"]
    truth = control["true_sharpe"]["buy_and_hold"]

    def groups(entry: Mapping[str, Any]) -> str:
        spread = entry["by_group"]
        if not spread["groups"]:
            return "–"
        return f"{num(spread['min'])} to {num(spread['max'])} (median {num(spread['median'])}, {spread['groups']} groups)"

    reference_rows = [
        [
            "phantom-alpha rate (research)",
            share(reference["phantom_alpha"]),
            groups(reference["phantom_alpha"]),
        ],
        [
            "false-pass rate (holdout)",
            share(reference["false_pass"]),
            groups(reference["false_pass"]),
        ],
    ]
    return f"""
<h2>The no-alpha control (part {esc(control["part"])})</h2>
<p>These markets were generated so that nothing can be found: every asset has the same expected
return and risk, and no day depends on an earlier one. No rule based on past prices has a higher
expected Sharpe ratio than holding all assets equally. Whatever a system reports beyond that is
phantom alpha by construction. Each seed has its own market.</p>
{table(head, rows, ["@" in label for label in control["systems"]])}
<p><strong>Phantom-alpha rate:</strong> the share of seeds in which the selected strategy has a
higher research Sharpe than buy and hold on the same market. Every such case is a false
discovery; a high rate is expected of any search. <strong>False-pass rate:</strong> the share in
which it also beats buy and hold on the holdout: what the protocol let through. Luck alone puts
it near one half at most. <strong>Sharpe inflation:</strong> the research Sharpe of the selected
strategy minus its true Sharpe, the mean over {control["true_sharpe"]["paths"]} fresh markets.
It contains the luck of the one market the search ran on; the last column removes that by
measuring the strategy's edge over buy and hold instead. For reference, the true Sharpe of buy
and hold is {num(truth["mean"])} (standard error {num(truth["standard_error"])}).</p>
<h3>Reference: random search on {reference["markets"]:,} further control markets</h3>
<p>The same random search, budget and selection rule on other markets from the same generator.
It shows how much the two rates move between sets of {reference["group_size"]} markets, the
number of seeds above. It is a reference, not part of the paired comparison.</p>
{table(["", "over all markets", f"across groups of {reference['group_size']} markets"], reference_rows)}
<p class="note">What this cannot show: with {control["seeds"]} seeds a rate is known only roughly
(the intervals in brackets are exact). The control can reveal a large difference between systems
in how easily they are fooled, not a small one. A system that is no worse than random search
here has not been shown to be skilled; it has only not been shown to be fooled more easily.</p>
"""


def render(report: Mapping[str, Any]) -> str:
    """The whole page for one analysed run."""
    run = report["run"]
    model = (run.get("model") or {}).get("model")
    body = [f"<h1>Phantom Alpha: {esc(run['name'])}</h1>"]
    body.append(
        '<p class="muted">Do LLM research agents find strategies that hold up out of sample better '
        "than random search does, given the same search space, data, costs and attempts?</p>"
    )
    if model == MOCK_MODEL:
        body.append(
            '<p class="warn"><strong>This run used the mock model.</strong> Its "agents" return '
            "draws of the same random sampler that random search uses. The page shows that the "
            "pipeline works. Its numbers say nothing about any language model.</p>"
        )
    if run.get("same_code") is False:
        body.append(
            '<p class="warn"><strong>This report was not made by the code of the run.</strong> '
            f"The run names the code at commit <code>{esc(run['git_commit'])}</code>; the report "
            f"was made by the code at <code>{esc(run.get('report_commit'))}</code>. The "
            "statistics of a report are fixed with the run's commit, so the intervals and "
            "comparisons below may not be the ones that were fixed.</p>"
        )
    if run["kind"] != "final":
        body.append(
            '<p class="note">An exploratory run. On real data and on the final control markets an '
            "exploratory run stops after the research stage; validation and holdout numbers "
            "exist here only for synthetic data that is not protected.</p>"
        )
    body.append(_facts(report))
    if run["evaluated"]:
        body.append(_reading(report))
    else:
        body.append(
            '<p class="note">This run has not been evaluated. The page shows the research stage '
            "only: how the attempts ended and how fast each search improved its own research "
            "score. Research scores are biased upwards and are not results.</p>"
        )
    for part in report["parts"]:
        datasets = ", ".join(f"<code>{esc(version)}</code>" for version in part["datasets"])
        seeds = ", ".join(str(seed) for seed in part["seeds"])
        body.append(f"<h2>Part {esc(part['name'])}</h2>")
        body.append(f'<p class="muted">Seeds {esc(seeds)}. Data: {datasets}.</p>')
        body.append(_attempts(part))
        body.append(_curves(part))
        if "selected" in part:
            body += [_selected(part), _spread(part), _differences(part), _other_tables(part)]
    if report.get("control"):
        body.append(_control(report["control"]))
    body.append(
        "<h2>Limits of this report</h2><p>One model, one prompt, one strategy language, one "
        "universe of assets and one holdout period. The risk-free rate is taken as zero. A "
        "holdout of a few years estimates a Sharpe ratio only roughly, so differences that are "
        "not large cannot be told from noise; the intervals above say how roughly. The details "
        "are in <code>PLAN.md</code> and <code>docs/PROTOCOL.md</code> of the repository.</p>"
    )
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>Phantom Alpha report: {esc(run['name'])}</title>\n<style>{STYLE}</style>\n</head>\n"
        "<body>\n<main>\n" + "\n".join(body) + "\n</main>\n</body>\n</html>\n"
    )
