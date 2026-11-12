"""Latency of the real model calls, read from attempt logs.

PLAN.md section 9 sizes the benchmark from latency measured on this machine.
The first measurement (scripts/measure_llm_latency.py) used stand-in prompts.
This script reads what the real runs logged: every model call of every attempt
with its token counts and timings.

    uv run python scripts/llm_latency_from_logs.py runs/exploratory/<run>/attempts.jsonl ... \
        --out docs/measurements/llm_latency_<date>.json

It reads logs and computes; it runs no model and looks at no prices.

What the numbers mean:
    wall_s          time of the whole call as the client saw it
    prompt_eval_s   time the server spent reading the prompt. The server keeps
                    the beginning of the previous prompt in memory, so only the
                    part that changed is read again ("uncached" tokens).
    eval_s          time the server spent writing the reply
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from phantom_alpha.agents.log import AttemptRecord, RunHeader, read_log


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def calls_of(records: list[AttemptRecord], purpose: str) -> list[dict[str, float]]:
    """One row per successful call of this purpose: attempt, tokens and timings."""
    rows = []
    for record in records:
        for call in record.calls:
            if call.purpose != purpose or call.error is not None:
                continue
            assert call.prompt_tokens is not None and call.output_tokens is not None
            rows.append(
                {
                    "attempt": float(record.attempt),
                    "prompt_tokens": float(call.prompt_tokens),
                    "output_tokens": float(call.output_tokens),
                    **{key: float(value) for key, value in call.timing.items()},
                }
            )
    return rows


def describe_calls(rows: list[dict[str, float]]) -> dict[str, Any]:
    """Medians and rates for one kind of call."""
    uncached = sum(row["prompt_tokens"] - row["cached_prompt_tokens"] for row in rows)
    prompt_eval = sum(row["prompt_eval_s"] for row in rows)
    output = sum(row["output_tokens"] for row in rows)
    eval_s = sum(row["eval_s"] for row in rows)
    half = len(rows) // 2
    return {
        "calls": len(rows),
        "wall_s": _summary([row["wall_s"] for row in rows]),
        # The prompt grows with every attempt: the first and the second half of
        # the run are shown apart, so that the growth is visible.
        "wall_s_first_half_median": round(statistics.median(r["wall_s"] for r in rows[:half]), 3),
        "wall_s_second_half_median": round(statistics.median(r["wall_s"] for r in rows[half:]), 3),
        "prompt_tokens": _summary([row["prompt_tokens"] for row in rows]),
        "output_tokens": _summary([row["output_tokens"] for row in rows]),
        "output_tokens_per_s": round(output / eval_s, 1),
        "ms_per_uncached_prompt_token": round(1000.0 * prompt_eval / uncached, 2),
        "share_of_prompt_tokens_cached": round(
            1.0 - uncached / sum(r["prompt_tokens"] for r in rows), 3
        ),
    }


def describe_run(header: RunHeader, records: list[AttemptRecord]) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    for record in records:
        statuses[record.status] = statuses.get(record.status, 0) + 1
    client = header.proposer.get("client", {})
    assert isinstance(client, dict)
    out: dict[str, Any] = {
        "run_id": header.run_id,
        "system": header.system,
        "seed": header.seed,
        "attempts": len(records),
        "dataset_version": header.dataset_version,
        "git_commit": header.git_commit,
        "model": client.get("model"),
        "digest": client.get("digest"),
        "ollama_version": client.get("ollama_version"),
        "num_ctx": client.get("num_ctx"),
        "prompt_version": header.proposer.get("prompt_version"),
        "temperature": header.proposer.get("temperature"),
        "statuses": statuses,
        "eligible": sum(1 for record in records if record.eligible),
        "elapsed_s": records[-1].timing.elapsed_s,
        "seconds_per_attempt": round(records[-1].timing.elapsed_s / len(records), 2),
        "retried_calls": sum(1 for r in records for call in r.calls if call.tries > 1),
        "failed_calls": sum(1 for r in records for call in r.calls if call.error is not None),
    }
    for purpose in ("propose", "reflect"):
        rows = calls_of(records, purpose)
        if rows:
            out[purpose] = describe_calls(rows)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", type=Path, help="attempts.jsonl files of LLM runs")
    parser.add_argument("--out", type=Path, default=None, help="write the result as JSON here")
    parser.add_argument("--measured", default=None, help="date of the measurement, for the file")
    parser.add_argument("--machine", default=None, help="a line describing the machine")
    args = parser.parse_args()

    runs = [describe_run(*read_log(path)) for path in args.logs]
    for run in runs:
        print(f"\n{run['run_id']}: {run['system']}, {run['attempts']} attempts, {run['model']}")
        print(f"  statuses {run['statuses']}, eligible {run['eligible']}")
        print(
            f"  {run['elapsed_s']:.0f} s in all, {run['seconds_per_attempt']} s per attempt; "
            f"{run['retried_calls']} calls retried, {run['failed_calls']} failed"
        )
        for purpose in ("propose", "reflect"):
            if purpose not in run:
                continue
            calls = run[purpose]
            wall, prompt, output = calls["wall_s"], calls["prompt_tokens"], calls["output_tokens"]
            print(
                f"  {purpose}: {calls['calls']} calls, wall median {wall['median']} s "
                f"({wall['min']} to {wall['max']}); first half {calls['wall_s_first_half_median']} s, "
                f"second half {calls['wall_s_second_half_median']} s"
            )
            print(
                f"    prompt {prompt['min']:.0f} to {prompt['max']:.0f} tokens, "
                f"{calls['share_of_prompt_tokens_cached']:.0%} of them cached, "
                f"{calls['ms_per_uncached_prompt_token']} ms per uncached token; "
                f"reply median {output['median']:.0f} tokens at {calls['output_tokens_per_s']} tokens/s"
            )
    result = {"measured": args.measured, "machine": args.machine, "runs": runs}
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
