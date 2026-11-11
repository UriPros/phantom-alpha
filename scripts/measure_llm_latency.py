#!/usr/bin/env python3
"""Measure local Ollama latency for the two kinds of call the research loop makes.

Purpose: PLAN.md sizes the benchmark (seeds x trials) from numbers measured on
the actual machine, not from guesses. This script produces those numbers.

It is deliberately standalone: standard library only, no project imports, so it
can run before the project exists and can be re-run on any machine.

    python3 scripts/measure_llm_latency.py --models qwen3.5:4b-q4_K_M --calls 5

The prompts are STAND-INS with the size and shape we expect (a DSL spec of
roughly 1,000 tokens plus a history of earlier attempts). They are not the
final prompts; the real ones are measured again in milestone M6.
"""

from __future__ import annotations  # lets us write `list[str]` on Python 3.9 too

import argparse
import json
import platform
import statistics
import time
import urllib.request
from datetime import datetime, timezone

HOST = "http://127.0.0.1:11434"  # loopback only: inference never leaves the machine

SYSTEM_PROMPT = """You are a quantitative researcher. You design daily trading strategies for a
universe of 10 anonymous liquid assets labelled A to J. You never see tickers or
calendar dates; days are relative indices. You propose one strategy per round as a
JSON object in the strategy language below and then receive its backtest metrics
on the research period only.

STRATEGY LANGUAGE (version 1)
A strategy is a JSON object with exactly these keys:
  "signal":    an expression tree giving one score per asset per day
  "portfolio": how scores become long-only weights
  "rebalance": how often the portfolio is rebuilt

Expression nodes. Every node is an object with an "op" key.
 Leaves (computed per asset from information up to the close of the current day):
  {"op":"ret","window":W,"skip":S}   total return from day t-W-S to day t-S
  {"op":"vol","window":W}            standard deviation of daily returns over W days
  {"op":"sma_ratio","window":W}      price divided by its W-day average, minus 1
  {"op":"drawdown","window":W}       price divided by its W-day maximum, minus 1
  {"op":"const","value":C}           the constant C, with -2 <= C <= 2
 Unary:
  {"op":"neg","x":E}  {"op":"abs","x":E}  {"op":"sign","x":E}
  {"op":"cs_rank","x":E}    cross-sectional rank across assets, scaled to [0,1]
  {"op":"cs_zscore","x":E}  cross-sectional z-score across assets
 Binary:
  {"op":"add","a":E,"b":E} {"op":"sub","a":E,"b":E} {"op":"mul","a":E,"b":E}
  {"op":"div","a":E,"b":E}  safe division: a near-zero divisor gives a missing score
  {"op":"min","a":E,"b":E} {"op":"max","a":E,"b":E}
  {"op":"gt","a":E,"b":E}   1.0 where a > b, else 0.0

Limits: W must be one of 5, 10, 21, 42, 63, 126, 189, 252. S must be 0, 5 or 21.
Expression depth at most 4. At most 12 nodes in total. Any other key or operator
makes the strategy invalid.

Portfolio: {"type":"top_k","k":K,"weighting":"equal"|"inverse_vol","min_score":M|null}
  hold the K highest-scoring assets (1 <= K <= 5). With min_score set, an asset whose
  score is not above M is replaced by cash.
Rebalance: {"every":N} with N one of 1, 5, 21 trading days.

Costs: 5 basis points per unit of traded notional. Trades execute at the next day's
open. Objective: maximise the annualised Sharpe ratio on the research period subject
to maximum drawdown below 25% and annual turnover below 12.

Reply with ONE JSON object: {"rationale": "<at most 40 words>", "strategy": {...}}.
"""


def history_block(n_attempts: int, salt: int) -> str:
    """Build a fake history of earlier attempts, sized like the real one will be."""
    windows = [5, 10, 21, 42, 63, 126, 189, 252]
    lines = []
    for i in range(n_attempts):
        w = windows[(i + salt) % len(windows)]
        strategy = {
            "signal": {
                "op": "cs_rank",
                "x": {"op": "ret", "window": w, "skip": 21 if i % 2 else 0},
            },
            "portfolio": {
                "type": "top_k",
                "k": 1 + (i + salt) % 5,
                "weighting": "equal",
                "min_score": None,
            },
            "rebalance": {"every": [1, 5, 21][(i + salt) % 3]},
        }
        sharpe = round(0.2 + 0.07 * ((i * 7 + salt) % 9), 2)
        lines.append(
            f"Round {i + 1}: {json.dumps(strategy, separators=(',', ':'))}\n"
            f"  -> sharpe={sharpe} cagr={round(sharpe * 0.06, 3)} max_drawdown=0.{20 + (i + salt) % 15} "
            f"turnover={round(1.5 + (i + salt) % 7, 1)} exposure=1.0 status=ok"
        )
    return "\n".join(lines)


def chat(model: str, user: str, *, as_json: bool, seed: int, think: bool, num_predict: int) -> dict:
    """One non-streaming call to Ollama's /api/chat. Returns timing fields in seconds.

    The bare `*` in the signature makes every parameter after it keyword-only,
    so call sites must spell out `as_json=True` and cannot mix up the booleans.
    """
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": think,
        "keep_alive": "10m",
        "options": {"temperature": 0.7, "seed": seed, "num_ctx": 8192, "num_predict": num_predict},
    }
    if as_json:
        body["format"] = "json"  # constrains the output to syntactically valid JSON
    request = urllib.request.Request(
        f"{HOST}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()  # monotonic clock: the right tool for measuring durations
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.load(response)
    wall = time.perf_counter() - started

    content = reply.get("message", {}).get("content", "")
    parsed_ok = None
    if as_json:
        try:
            parsed_ok = isinstance(json.loads(content), dict)
        except json.JSONDecodeError:
            parsed_ok = False
    ns = 1e9  # Ollama reports durations in nanoseconds
    return {
        "wall_s": round(wall, 3),
        "load_s": round(reply.get("load_duration", 0) / ns, 3),
        "prompt_tokens": reply.get("prompt_eval_count", 0),
        "prompt_eval_s": round(reply.get("prompt_eval_duration", 0) / ns, 3),
        "output_tokens": reply.get("eval_count", 0),
        "output_eval_s": round(reply.get("eval_duration", 0) / ns, 3),
        "thinking_chars": len(reply.get("message", {}).get("thinking", "") or ""),
        "done_reason": reply.get("done_reason"),
        "json_parsed": parsed_ok,
        "content_preview": content[:160],
    }


def summarise(calls: list[dict]) -> dict:
    walls = [c["wall_s"] for c in calls]
    out_tok = sum(c["output_tokens"] for c in calls)
    out_s = sum(c["output_eval_s"] for c in calls)
    return {
        "n": len(calls),
        "wall_s_median": round(statistics.median(walls), 2),
        "wall_s_min": min(walls),
        "wall_s_max": max(walls),
        "prompt_tokens_median": statistics.median(c["prompt_tokens"] for c in calls),
        "output_tokens_median": statistics.median(c["output_tokens"] for c in calls),
        "output_tokens_per_s": round(out_tok / out_s, 1) if out_s else None,
        "json_parse_rate": (
            sum(1 for c in calls if c["json_parsed"]) / len(calls)
            if calls[0]["json_parsed"] is not None
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--calls", type=int, default=5, help="timed calls per scenario")
    parser.add_argument(
        "--history", type=int, default=10, help="earlier attempts shown in the prompt"
    )
    parser.add_argument("--out", default=None, help="write the raw results to this JSON file")
    args = parser.parse_args()

    with urllib.request.urlopen(f"{HOST}/api/version", timeout=5) as response:
        ollama_version = json.load(response)["version"]

    results: dict = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "ollama_version": ollama_version,
        "settings": {"num_ctx": 8192, "temperature": 0.7, "history_attempts": args.history},
        "models": {},
    }

    for model in args.models:
        print(f"\n=== {model} ===", flush=True)
        # Cold call: includes loading the weights into memory. Reported separately.
        cold = chat(
            model,
            'Reply with the JSON object {"ok": true}.',
            as_json=True,
            seed=0,
            think=False,
            num_predict=16,
        )
        print(f"cold load: {cold['load_s']}s (wall {cold['wall_s']}s)", flush=True)

        scenarios = {
            # name: (user message builder, as_json, think, num_predict)
            "propose": (
                lambda i: (
                    f"History so far:\n{history_block(args.history, i)}\n\nPropose round {args.history + 1}."
                ),
                True,
                False,
                400,
            ),
            "reflect": (
                lambda i: (
                    f"History so far:\n{history_block(args.history, i)}\n\nIn at most 100 words: what do these results suggest, and what should be tried next?"
                ),
                False,
                False,
                300,
            ),
            "propose_thinking": (
                lambda i: (
                    f"History so far:\n{history_block(args.history, i)}\n\nPropose round {args.history + 1}."
                ),
                True,
                True,
                3000,
            ),
        }
        per_model: dict = {"cold_load_s": cold["load_s"], "scenarios": {}}
        for name, (build, as_json, think, num_predict) in scenarios.items():
            n = args.calls if name != "propose_thinking" else min(2, args.calls)
            calls = []
            for i in range(n):
                call = chat(
                    model,
                    build(i),
                    as_json=as_json,
                    seed=1000 + i,
                    think=think,
                    num_predict=num_predict,
                )
                calls.append(call)
                print(
                    f"{name:17s} #{i}: wall={call['wall_s']:6.2f}s prompt_tok={call['prompt_tokens']:5d} "
                    f"out_tok={call['output_tokens']:4d} json={call['json_parsed']} done={call['done_reason']}",
                    flush=True,
                )
            per_model["scenarios"][name] = {"summary": summarise(calls), "calls": calls}
            print(f"{name:17s} summary: {per_model['scenarios'][name]['summary']}", flush=True)
        results["models"][model] = per_model

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=2)
        print(f"\nraw results written to {args.out}")


if __name__ == "__main__":
    main()
