"""The prompts of the LLM agents, version 2.

Two messages per call:

    system   the task: what is tested and how, the objective, the eligibility
             limits, the budget, the strategy language (dsl.spec.spec_text, the
             same text the validator's tables generate) and the reply format.
             It is the same for every call of a run and is stored once, in the
             run header.
    user     the attempts made so far with their research-period results, the
             agent's notes if it is the reflecting variant, and the request.

Everything in a prompt comes from three places: fixed text in this file, the
settings of the run (TaskFacts), and Feedback objects, which carry
research-period results only. There is no other input, so there is no way for
a validation or holdout number, a date or an asset name to get in. The guard
(guard.py) checks every finished prompt all the same.

Text the model wrote (notes, invalid replies, validator messages quoting its
keys) is shortened and passed through guard.redact before it is shown again.

The prompt text is part of the experiment. Changing a sentence here changes
what the agents are told, so it needs a new PROMPT_VERSION; the version and
the hash of the system prompt are in every run header.

Version 2 (decision D-59) is version 1 plus three things, and nothing else:
  1. every allowed value set is written out on its own, directly after the
     description of the language (allowed_values_block);
  2. an attempt that was an invalid strategy is followed by the allowed values
     of each field the validator objected to;
  3. the reflection request says that the notes may refer only to attempts
     that were evaluated.
It is the one revision made before the benchmark is frozen (milestone M7).
After the freeze a change of this text is a new experiment.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

from phantom_alpha.agents.eligibility import EligibilityRule, percent
from phantom_alpha.agents.guard import check_prompt, redact
from phantom_alpha.agents.llm import Message
from phantom_alpha.agents.types import (
    DUPLICATE_BEHAVIOUR,
    DUPLICATE_CANONICAL,
    INVALID_JSON,
    INVALID_STRATEGY,
    LLM_ERROR,
    OK,
    Feedback,
)
from phantom_alpha.dsl.spec import (
    CONST_MAX,
    CONST_MIN,
    DSL_VERSION,
    K_MAX,
    K_MIN,
    MAX_DEPTH,
    MAX_NODES,
    OPS,
    PORTFOLIO_TYPES,
    REBALANCE_EVERY,
    SKIPS,
    WEIGHTINGS,
    WINDOWS,
    const_grid,
    spec_text,
)
from phantom_alpha.dsl.validate import JsonObject
from phantom_alpha.engine.scoring import Score

PROMPT_VERSION = 2
NOTES_LIMIT = 800  # characters of the agent's notes that are carried to the next round
PROPOSED_LIMIT = 300  # characters of an invalid reply that are shown back
ERRORS_SHOWN = 3  # validator messages shown for one invalid strategy
CUT_MARK = "..."
HISTORY_TITLE = "ATTEMPTS SO FAR (research period)"


@dataclass(frozen=True)
class TaskFacts:
    """What the prompt says about the task. All of it comes from the run's settings.

    n_assets     number of assets in the panel
    scored_days  length of the research period in trading days
    warmup_days  days before it, used only to fill the look-back windows
    n_attempts   the budget of the run
    cost_bps     cost per unit traded, in basis points
    rule         the eligibility limits
    """

    n_assets: int
    scored_days: int
    warmup_days: int
    n_attempts: int
    cost_bps: float
    rule: EligibilityRule


def _any_of(values: Sequence[object]) -> str:
    """(5, 10, 21) -> "5, 10 or 21"; one value alone is written as it is."""
    texts = [str(value) for value in values]
    if len(texts) == 1:
        return texts[0]
    return ", ".join(texts[:-1]) + " or " + texts[-1]


def _quoted(values: Sequence[str]) -> list[str]:
    return [f'"{value}"' for value in values]


def allowed_values() -> dict[str, str]:
    """Every value set of the language as one line of text per field.

    The key is the name of the field as the validator writes it at the end of
    a message's path ("signal.a.window: ..." is about "window"). Built from
    the same tables the validator reads (dsl/spec.py), so the values named
    here are the values that are accepted; a test checks both directions.
    A Python dict keeps the order in which its keys were added: here, the
    order in which a strategy is written.
    """
    grid = const_grid()  # -2.0, -1.95, ..., 2.0
    # ":g" writes a number without trailing zeros: -2.0 -> "-2", 1.95 -> "1.95".
    low = ", ".join(f"{value:g}" for value in grid[:3])
    high = ", ".join(f"{value:g}" for value in grid[-3:])
    step = grid[1] - grid[0]
    constant = (
        f"a number from {CONST_MIN:g} to {CONST_MAX:g} in steps of {step:.2g} "
        f"({low}, ..., {high}); nothing below {CONST_MIN:g} and nothing above {CONST_MAX:g}"
    )
    return {
        "op": f'"op": {", ".join(OPS)}',
        "window": f'"window": {_any_of(WINDOWS)}',
        "skip": f'"skip": {_any_of(SKIPS)}',
        "value": f'"value" of a const: {constant}',
        "k": f'"k": {_any_of(range(K_MIN, K_MAX + 1))}',
        "weighting": f'"weighting": {_any_of(_quoted(WEIGHTINGS))}',
        "min_score": f'"min_score": null, or {constant}',
        "every": f'"every": {_any_of(REBALANCE_EVERY)}',
        "type": f'"type": {_any_of(_quoted(PORTFOLIO_TYPES))} (may be left out)',
        "dsl_version": f'"dsl_version": "{DSL_VERSION}" (may be left out)',
    }


def allowed_values_block() -> str:
    """The part of the system prompt that lists every allowed value (version 2)."""
    lines = [
        "EVERY ALLOWED VALUE",
        "These are all the values the language has. A strategy that uses any other value "
        "is invalid and uses up an attempt.",
    ]
    lines += [f"- {text}" for text in allowed_values().values()]
    lines.append(
        f"- an expression: at most {MAX_DEPTH} levels deep and at most {MAX_NODES} nodes in total"
    )
    return "\n".join(lines) + "\n"


def system_prompt(task: TaskFacts) -> str:
    """The system message of a run."""
    rule = task.rule
    # {n:,} writes a whole number with thousands separators: 2748 -> "2,748".
    return (
        "You are a quantitative researcher. You design daily trading strategies for "
        f"{task.n_assets} anonymous liquid assets. You are not told what the assets are or "
        "which period the data covers: days are numbered, not dated.\n"
        "\n"
        "HOW A STRATEGY IS TESTED\n"
        "- It is backtested on one fixed stretch of history, the research period: "
        f"{task.scored_days:,} trading days, after {task.warmup_days:,} earlier days that "
        "only fill the look-back windows.\n"
        "- A decision is made after the close of a day and executed at the open of the next "
        "day.\n"
        f"- Every purchase and every sale costs {task.cost_bps:g} basis points of the amount "
        "traded.\n"
        "- Long only, no leverage. Money that is not invested stays in cash and earns "
        "nothing.\n"
        "\n"
        "OBJECTIVE\n"
        "Find the strategy with the highest annualised Sharpe ratio over the research period "
        "among the eligible ones. A strategy is eligible if, over the research period:\n"
        f"- its maximum drawdown is at most {percent(rule.max_drawdown)}\n"
        f"- its turnover is at most {rule.max_turnover:g} per year (purchases plus sales as a "
        "multiple of the portfolio value: replacing the whole portfolio once counts as 2)\n"
        f"- on average at least {percent(rule.min_exposure)} of the portfolio is invested\n"
        "- all its metrics are defined (a strategy that never invests has no Sharpe ratio)\n"
        "\n"
        "BUDGET\n"
        f"You have {task.n_attempts} attempts in total. Every reply uses up one attempt: also "
        "a reply that is not valid JSON, a strategy the language does not allow, and a "
        "strategy that holds the same positions as one you already tried.\n"
        "\n"
        f"{spec_text()}"
        "\n"
        f"{allowed_values_block()}"
        "\n"
        "REPLY FORMAT\n"
        "Reply with one JSON object and nothing else:\n"
        '{"rationale": "<at most 40 words: why this strategy>", '
        '"strategy": {"signal": ..., "portfolio": ..., "rebalance": ...}}\n'
    )


def _compact_expression(node: JsonObject) -> JsonObject:
    """An expression node with "op" first and a skip of 0 left out."""
    out: JsonObject = {"op": node["op"]}
    for key in ("window", "skip", "value"):
        if key in node and not (key == "skip" and node[key] == 0):
            out[key] = node[key]
    for key in ("x", "a", "b"):
        if key in node:
            out[key] = _compact_expression(node[key])
    return out


def compact_strategy(canonical: JsonObject) -> str:
    """A canonical strategy as short JSON text, the way it is shown in the history.

    Keys that have their default value are left out (dsl_version, type,
    weighting "equal", min_score null, skip 0) and "op" comes first in every
    node. The text is still the same strategy: parsing it and taking the
    canonical hash gives the hash of `canonical`.
    """
    portfolio: JsonObject = {"k": canonical["portfolio"]["k"]}
    if canonical["portfolio"]["weighting"] != "equal":
        portfolio["weighting"] = canonical["portfolio"]["weighting"]
    if canonical["portfolio"]["min_score"] is not None:
        portfolio["min_score"] = canonical["portfolio"]["min_score"]
    short = {
        "signal": _compact_expression(canonical["signal"]),
        "portfolio": portfolio,
        "rebalance": {"every": canonical["rebalance"]["every"]},
    }
    return json.dumps(short, separators=(",", ":"))


def clean_model_text(text: str, names: Sequence[str], limit: int) -> str:
    """Text written by the model, made fit to be shown again.

    Line breaks and runs of spaces become one space, the guard's objections
    are replaced by "[removed]", and what is longer than `limit` characters
    is cut and ends in "...".
    """
    one_line = " ".join(text.split())  # split() with no argument splits on any white space
    cleaned, _count = redact(one_line, names)
    if len(cleaned) <= limit:
        return cleaned
    kept = limit - len(CUT_MARK)
    piece = cleaned[:kept]
    # Cutting can turn "20081" into "2008", which the guard would then object
    # to. So the cut piece is cleaned once more. A replacement makes it longer
    # than `kept`; cutting again then lands inside "[removed]", which is safe.
    piece, _count = redact(piece, names)
    return piece[:kept] + CUT_MARK


def _metric(value: float, code: str) -> str:
    """A metric as text; `code` is a format code such as ".1%". Undefined if NaN."""
    return format(value, code) if math.isfinite(value) else "undefined"


def _metrics_text(metrics: Score) -> str:
    return (
        f"sharpe {_metric(metrics.sharpe, '.2f')}, cagr {_metric(metrics.cagr, '.1%')}, "
        f"volatility {_metric(metrics.volatility, '.1%')}, "
        f"max drawdown {_metric(metrics.max_drawdown, '.1%')}, "
        f"turnover {_metric(metrics.turnover, '.2f')}, exposure {_metric(metrics.exposure, '.0%')}"
    )


def _errors_text(errors: Sequence[str], names: Sequence[str]) -> str:
    """The first messages, cleaned (they can quote what the model wrote), and how many more."""
    shown = [clean_model_text(error, names, PROPOSED_LIMIT) for error in errors[:ERRORS_SHOWN]]
    text = "; ".join(shown)
    if len(errors) > ERRORS_SHOWN:
        text += f" (and {len(errors) - ERRORS_SHOWN} more)"
    return text


def _allowed_lines(errors: Sequence[str]) -> str:
    """One indented line per field the validator objected to: the values it can take.

    A validator message is "<path>: <what is wrong>", and for a wrong value the
    path ends in the name of the field ("signal.a.value", "portfolio.k"). The
    path is written by the validator from the keys it knows; what the model
    wrote is only ever quoted after the colon. So the field is read from the
    path and from nothing else. A message about structure (a missing operand,
    an unknown key, an expression that is too large) has no value set and adds
    no line. Each field is restated once, in the order of the messages, also
    for messages beyond the ERRORS_SHOWN that are printed.
    """
    table = allowed_values()
    fields: list[str] = []
    for error in errors:
        path = error.split(": ", 1)[0]
        field = path.rsplit(".", 1)[-1]  # the part after the last dot
        if field in table and field not in fields:
            fields.append(field)
    return "".join(f"\n   allowed: {table[field]}" for field in fields)


def _entry(item: Feedback, names: Sequence[str]) -> str:
    head = f"#{item.attempt} "
    strategy = "" if item.canonical is None else f"\n   {compact_strategy(item.canonical)}"
    if item.status == OK and item.metrics is not None:
        verdict = "eligible"
        if item.ineligible:
            verdict = f"NOT eligible ({'; '.join(item.ineligible)})"
        return f"{head}ok, {verdict}: {_metrics_text(item.metrics)}{strategy}"
    if item.status == DUPLICATE_CANONICAL:
        return f"{head}duplicate: the same strategy as #{item.duplicate_of}{strategy}"
    if item.status == DUPLICATE_BEHAVIOUR:
        return (
            f"{head}duplicate: holds the same positions as #{item.duplicate_of} "
            f"on every day{strategy}"
        )
    errors = _errors_text(item.errors, names)
    if item.status == INVALID_STRATEGY:
        try:
            proposed = json.dumps(item.proposed, separators=(",", ":"))
        except (TypeError, ValueError):
            proposed = "(not shown)"
        return (
            f"{head}invalid strategy: {errors}"
            f"{_allowed_lines(item.errors)}"
            f"\n   {clean_model_text(proposed, names, PROPOSED_LIMIT)}"
        )
    if item.status == INVALID_JSON:
        return f"{head}invalid reply: {errors}"
    if item.status == LLM_ERROR:
        return f"{head}no reply was received: {errors}"
    return f"{head}evaluation failed: {errors}{strategy}"


def history_entries(history: Sequence[Feedback], names: Sequence[str]) -> list[str]:
    """One entry per attempt, oldest first: a line with the outcome and, where
    there is one, an indented line with the strategy.

        #1 ok, eligible: sharpe 0.74, cagr 10.9%, volatility 14.7%, max drawdown 22.3%, \
turnover 3.10, exposure 100%
           {"signal":{"op":"ret","window":252,"skip":21},"portfolio":{"k":3},"rebalance":{"every":21}}
        #2 ok, NOT eligible (max drawdown 37.10% is above the limit of 30%): sharpe ...
        #3 duplicate: the same strategy as #1
        #4 duplicate: holds the same positions as #1 on every day
        #5 invalid strategy: portfolio.k: must be a whole number from 1 to 5
           allowed: "k": 1, 2, 3, 4 or 5
           {"signal":{"op":"ret","window":21},"portfolio":{"k":12},"rebalance":{"every":5}}
        #6 invalid reply: the reply is not valid JSON: ...
        #7 no reply was received: ...
        #8 evaluation failed: ...

    An undefined metric is written "undefined".
    """
    return [_entry(item, names) for item in history]


def _messages(
    task: TaskFacts,
    history: Sequence[Feedback],
    names: Sequence[str],
    max_chars: int,
    notes_block: str,
    request: str,
) -> list[Message]:
    """System and user message; the oldest attempts are dropped until they fit `max_chars`."""
    system = system_prompt(task)
    entries = history_entries(history, names)
    for dropped in range(len(entries) + 1):
        lines = [HISTORY_TITLE]
        if not entries:
            lines.append("None yet.")
        elif dropped == 1:
            lines.append("(attempt 1 is not shown: the prompt has a size limit)")
        elif dropped > 1:
            lines.append(f"(attempts 1 to {dropped} are not shown: the prompt has a size limit)")
        lines.extend(entries[dropped:])
        user = "\n".join(lines) + "\n\n" + notes_block + request
        if len(system) + len(user) <= max_chars:
            break
    else:  # the `else` of a `for` runs when the loop ended without `break`
        raise ValueError(
            f"the prompt does not fit {max_chars:,} characters even with no attempt shown"
        )
    check_prompt(system + "\n" + user, names)  # raises PromptLeakError
    return [Message("system", system), Message("user", user)]


def propose_messages(
    task: TaskFacts,
    history: Sequence[Feedback],
    notes: str | None,
    names: Sequence[str],
    max_chars: int,
) -> list[Message]:
    """The prompt asking for the strategy of attempt len(history) + 1.

    `notes` is the reflecting agent's text for this round, None otherwise.
    If the prompt would be longer than `max_chars`, the oldest attempts are
    left out, one at a time, and a line says how many. Raises ValueError if
    it does not fit even with no attempt shown, and PromptLeakError if the
    finished prompt does not pass the guard.
    """
    notes_block = "" if notes is None else f"YOUR NOTES\n{notes}\n\n"
    request = (
        f"This is attempt {len(history) + 1} of {task.n_attempts}. "
        "Reply with the JSON object for your next strategy."
    )
    return _messages(task, history, names, max_chars, notes_block, request)


def reflect_messages(
    task: TaskFacts,
    history: Sequence[Feedback],
    previous_notes: str | None,
    names: Sequence[str],
    max_chars: int,
) -> list[Message]:
    """The prompt asking the agent what its results suggest, before attempt
    len(history) + 1. Same rules as propose_messages."""
    notes_block = ""
    if previous_notes is not None:
        notes_block = f"YOUR NOTES FROM THE PREVIOUS ROUND\n{previous_notes}\n\n"
    request = (
        f"Before attempt {len(history) + 1} of {task.n_attempts}: in at most 100 words of "
        "plain text, say what these results suggest and what you will try next. "
        "Do not write a strategy yet.\n"
        'Refer only to attempts marked "ok": only those were evaluated and have results. '
        "An attempt that was invalid, a duplicate or without a reply was not evaluated: it "
        "shows nothing about how a strategy performs, so do not write that it improved or "
        "worsened anything."
    )
    return _messages(task, history, names, max_chars, notes_block, request)


def _refuse_constant(name: str) -> object:
    # Python's JSON parser accepts NaN and Infinity, which are not JSON. It
    # calls this function when it meets one.
    raise ValueError(f"{name} is not allowed in JSON")


def parse_reply(text: str) -> tuple[object, str | None]:
    """The candidate strategy in a reply: (candidate, None), or (None, why not).

    The reply must be strict JSON (NaN and Infinity are refused). If it is an
    object with a "strategy" key, the candidate is that value; otherwise the
    candidate is the whole reply, so a bare strategy is accepted. Whether the
    candidate is a valid strategy is not decided here.
    """
    try:
        reply = json.loads(text, parse_constant=_refuse_constant)
    except RecursionError:
        return None, "the reply is not valid JSON: it is nested too deeply"
    except ValueError as error:  # json.JSONDecodeError is a kind of ValueError
        return None, f"the reply is not valid JSON: {error}"
    if isinstance(reply, dict) and "strategy" in reply:
        return reply["strategy"], None
    return reply, None
