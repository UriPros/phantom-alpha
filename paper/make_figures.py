"""Figures, tables and numbers of the paper, read from the results of benchmark-v1.

Every number the paper reports about the run is produced here, from three
sources and nothing else:

- results/benchmark-v1/report.json        (the frozen report)
- results/benchmark-v1/control_analysis.json  (the control analysis it was made from)
- results/benchmark-v1/ and results/holdout_ledger.jsonl  (the archive: attempt
  logs and the ledger, used for compute counts and to map each control
  selection to its true Sharpe ratio)

Outputs:

- paper/generated/numbers.tex   one \\newcommand per number used in the text
- paper/generated/tab_*.tex     the result tables
- paper/figures/fig_*.pdf       the figures

Run from the repository root, without touching the project's environment:

    uv run --no-project --with matplotlib==3.11.2 python paper/make_figures.py

(The figures in the repository were made with matplotlib 3.11.2; the numbers
and tables do not depend on matplotlib at all.)

Two kinds of number are not in the frozen report and are labelled as such in
the paper: the false-pass count under the pre-registered definition (D-87)
and the binomial tail probability of the control's phantom-alpha count. Both
are recomputed below from the stored per-seed and per-market Sharpe ratios.
The script checks that every frozen count it can recompute agrees with the
report, and stops if one does not.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "benchmark-v1"
OUT_GEN = ROOT / "paper" / "generated"
OUT_FIG = ROOT / "paper" / "figures"

REPORT = json.loads((RESULTS / "report.json").read_text())
CONTROL = json.loads((RESULTS / "control_analysis.json").read_text())
ARCHIVE = json.loads((RESULTS / "archive.json").read_text())
LEDGER = [json.loads(line) for line in (ROOT / "results" / "holdout_ledger.jsonl").open()]

PARTS = {p["name"]: p for p in REPORT["parts"]}
MARKET = PARTS["market"]
CONTROL_PART = PARTS["control"]

# Display names, in a fixed order. Colours follow the system, never its rank
# (categorical slots of the dataviz reference palette; baselines in ink).
SYSTEMS = ["random", "llm", "llm_reflect", "random@llm", "random@llm_reflect"]
BASELINES = ["buy_and_hold", "momentum_12_1"]
NAME = {
    "random": "Random search",
    "llm": "LLM agent",
    "llm_reflect": "LLM agent + reflection",
    "random@llm": "Random search, agent's time",
    "random@llm_reflect": "Random search, reflecting agent's time",
    "buy_and_hold": "Buy and hold",
    "momentum_12_1": "Momentum 12-1",
}
SHORT = {
    "random": "Random",
    "llm": "LLM",
    "llm_reflect": "LLM+refl.",
    "random@llm": "Random\n(LLM time)",
    "random@llm_reflect": "Random\n(refl. time)",
    "buy_and_hold": "Buy and hold",
    "momentum_12_1": "Momentum",
}
COLOR = {
    "random": "#2a78d6",
    "llm": "#eb6834",
    "llm_reflect": "#1baf7a",
    "random@llm": "#eda100",
    "random@llm_reflect": "#e87ba4",
    "random_long": "#6250d6",
    "buy_and_hold": "#0b0b0b",
    "momentum_12_1": "#898781",
}
MARKER = {
    "random": "o",
    "llm": "s",
    "llm_reflect": "D",
    "random@llm": "^",
    "random@llm_reflect": "v",
    "random_long": "P",
}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"

# ---------------------------------------------------------------------------
# Formatting. Numbers go into LaTeX as text; a minus sign is typeset as math.


def num(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        if float(s) == 0:
            s = s[1:]
        else:
            return f"$-${s[1:]}"
    return s


def sgn(x: float, d: int = 2) -> str:
    s = f"{x:+.{d}f}"
    if float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$").replace("+", "$+$")


def interval(lo: float, hi: float, d: int = 2) -> str:
    return f"[{sgn(lo, d)}, {sgn(hi, d)}]"


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}\\%"


def thousands(n: float) -> str:
    return f"{n:,.0f}".replace(",", "{,}")


NUMBERS: dict[str, str] = {}


def define(name: str, value: str) -> None:
    assert name.isalpha(), name
    assert name not in NUMBERS, name
    NUMBERS[name] = value


def macro_part(key: str) -> str:
    return {
        "random": "Rand",
        "llm": "Llm",
        "llm_reflect": "Refl",
        "random@llm": "RandLlm",
        "random@llm_reflect": "RandRefl",
        "buy_and_hold": "Bh",
        "momentum_12_1": "Mom",
        "random_long": "Long",
        "market": "Mkt",
        "control": "Ctl",
    }[key]


def excludes_zero(iv: list[float]) -> bool:
    return iv[0] > 0 or iv[1] < 0


def check(cond: bool, what: str) -> None:
    if not cond:
        raise SystemExit(f"inconsistent with the report: {what}")


# ---------------------------------------------------------------------------
# Run facts


run = REPORT["run"]
define("FreezeShort", run["freeze_sha256"][:8])
define("FreezeFull", run["freeze_sha256"])
define("CommitShort", run["git_commit"][:7])
define("ModelDigestShort", run["model"]["digest"][:12])
define("OllamaVersion", run["model"]["ollama_version"])
define("Temperature", f"{run['model']['temperature']}")
define("NumCtx", thousands(run["model"]["num_ctx"]))
define("ProposeMaxTokens", str(run["model"]["propose_max_tokens"]))
define("ReflectMaxTokens", str(run["model"]["reflect_max_tokens"]))
define("PromptVersion", str(run["prompt_version"]))
define("NAttempts", str(run["config"]["n_attempts"]))
define("NSeeds", str(len(run["config"]["seeds"])))
define("SeedFirst", str(run["config"]["seeds"][0]))
define("SeedLast", str(run["config"]["seeds"][-1]))
define("CostBps", f"{run['cost_bps']:.0f}")
define("LongBudget", thousands(run["config"]["time_matched_attempts"]))
define("FrozenUtc", run["frozen_utc"][:10])
define("PythonVersion", run["environment"]["python"])
define("NumpyVersion", run["environment"]["numpy"])
define("NResamples", thousands(REPORT["settings"]["n_resamples"]))
define("MeanBlock", str(REPORT["settings"]["mean_block"]))
define("NComparisons", str(REPORT["comparisons"]))
define("ExpectedByChance", f"{REPORT['comparisons'] * (1 - REPORT['settings']['confidence']):.1f}")
define("TruePaths", str(CONTROL["true_sharpe"]["paths"]))
define("RefMarkets", str(CONTROL["reference"]["realisations"]))
define("BootstrapSeed", str(REPORT["settings"]["seed"]))
check(
    REPORT["run"]["same_code"] and REPORT["run"]["report_commit"] == run["git_commit"],
    "report made by the frozen commit",
)

ledger_kinds = [line["record"] for line in LEDGER if line.get("run_id") == "benchmark-v1"]
define("LedgerLines", str(len(ledger_kinds)))
check(ledger_kinds == ["research", "research", "validation", "holdout"], "ledger lines")
check(
    all(line.get("freeze_sha256", run["freeze_sha256"]) == run["freeze_sha256"] for line in LEDGER),
    "ledger freeze",
)

# A five-year holdout estimates a Sharpe ratio of about 0.5 with this standard
# error (the textbook approximation quoted in PLAN.md section 1).
define("HoldoutSe", f"{math.sqrt((1 + 0.5**2 / 2) / 5):.2f}")

# ---------------------------------------------------------------------------
# Compute, counted from the archived attempt logs


calls = {}
for entry in ARCHIVE["logs"]:
    key = (entry["part"], entry["system"])
    acc = calls.setdefault(
        key, {"calls": 0, "prompt": 0, "output": 0, "wall": 0.0, "retries": 0, "failed": 0}
    )
    with gzip.open(RESULTS / entry["file"], "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("record") != "attempt":
                continue
            for call in rec.get("calls") or []:
                acc["calls"] += 1
                acc["prompt"] += call.get("prompt_tokens") or 0
                acc["output"] += call.get("output_tokens") or 0
                acc["wall"] += (call.get("timing") or {}).get("wall_s", 0.0)
                acc["retries"] += call.get("tries", 1) - 1
                acc["failed"] += call.get("error") is not None
total_calls = sum(v["calls"] for v in calls.values())
define("ModelCalls", thousands(total_calls))
define("PromptTokensM", f"{sum(v['prompt'] for v in calls.values()) / 1e6:.1f}")
define("OutputTokensK", thousands(sum(v["output"] for v in calls.values()) / 1e3))
define("ModelHours", f"{sum(v['wall'] for v in calls.values()) / 3600:.1f}")
define("ModelRetries", str(sum(v["retries"] for v in calls.values())))
define("ModelFailures", str(sum(v["failed"] for v in calls.values())))
for part in ("market", "control"):
    for sysname in ("llm", "llm_reflect"):
        define(
            f"Calls{macro_part(part)}{macro_part(sysname)}",
            thousands(calls[(part, sysname)]["calls"]),
        )
define("ArchivedLogs", str(len(ARCHIVE["logs"])))
define("LongRunAttempts", thousands(ARCHIVE["long_run_timing"]["attempts"]))

for part_name, part in PARTS.items():
    for sysname, curve in part["curves"].items():
        define(
            f"Secs{macro_part(part_name)}{macro_part(sysname)}",
            f"{curve['median_run_seconds']:.0f}",
        )
        define(
            f"TotHours{macro_part(part_name)}{macro_part(sysname)}",
            f"{sum(curve['run_seconds']) / 3600:.1f}",
        )

# ---------------------------------------------------------------------------
# Comparisons


def verdict(d: dict, block: str) -> bool:
    return excludes_zero(d["seeds_interval"]) and excludes_zero(d["days_interval"][block])


for part in PARTS.values():
    for d in part["differences"]:
        check(verdict(d, "21") == d["distinguishable"], f"verdict {d['first']}-{d['second']}")
        check(
            d["first_selected_nothing"] == 0 and d["second_selected_nothing"] == 0,
            "no empty selection",
        )

prim = {
    d["first"]: d for d in MARKET["differences"] if not d["secondary"] and d["second"] == "random"
}
for sysname, d in prim.items():
    p = macro_part(sysname)
    define(f"Prim{p}Mean", sgn(d["mean"], 3))
    define(f"Prim{p}MeanTwo", sgn(d["mean"], 2))
    define(f"Prim{p}Seeds", interval(*d["seeds_interval"], 3))
    define(f"Prim{p}Days", interval(*d["days_interval"]["21"], 3))
    define(f"Prim{p}DaysWidth", f"{d['days_interval']['21'][1] - d['days_interval']['21'][0]:.2f}")
    define(f"Prim{p}SeedMin", sgn(min(d["per_seed"])))
    define(f"Prim{p}SeedMax", sgn(max(d["per_seed"])))
    define(f"Prim{p}SeedsPositive", str(sum(x > 0 for x in d["per_seed"])))
    for b in ("10", "42"):
        define(
            f"Prim{p}Days{'Ten' if b == '10' else 'FortyTwo'}", interval(*d["days_interval"][b], 3)
        )
    check(
        not any(verdict(d, b) for b in ("10", "21", "42")),
        "primary verdicts are no at every block length",
    )
d = prim["llm"]
define(
    "PrimLlmWidthRatio",
    f"{(d['days_interval']['21'][1] - d['days_interval']['21'][0]) / d['mean']:.1f}",
)


# Descriptive comparisons that the text names.
def find(part: dict, first: str, second: str) -> dict:
    return next(x for x in part["differences"] if x["first"] == first and x["second"] == second)


for first, second in [
    ("random", "buy_and_hold"),
    ("llm", "buy_and_hold"),
    ("llm_reflect", "buy_and_hold"),
    ("random", "momentum_12_1"),
    ("llm", "momentum_12_1"),
    ("llm_reflect", "momentum_12_1"),
    ("llm_reflect", "llm"),
    ("llm", "random@llm"),
    ("llm_reflect", "random@llm_reflect"),
]:
    x = find(MARKET, first, second)
    tag = f"D{macro_part(first)}{macro_part(second)}"
    define(f"{tag}Mean", sgn(x["mean"]))
    define(f"{tag}Seeds", interval(*x["seeds_interval"]))
    for b, word in (("10", "Ten"), ("21", ""), ("42", "FortyTwo")):
        lo, hi = x["days_interval"][b]
        define(f"{tag}Days{word}", interval(lo, hi, 4 if abs(hi) < 0.005 or abs(lo) < 0.005 else 2))
market_bh = [find(MARKET, s, "buy_and_hold")["mean"] for s in ("random", "llm", "llm_reflect")]
check(all(x < 0 for x in market_bh), "searching systems below buy and hold on average")

# Verdicts that change with the block length.
changes = []
for part_name, part in PARTS.items():
    for x in part["differences"]:
        vs = [verdict(x, b) for b in ("10", "21", "42")]
        if len(set(vs)) > 1:
            changes.append((part_name, x["first"], x["second"], vs))
define("BlockSensitiveCount", str(len(changes)))
check(len(changes) == 2, "two verdicts depend on block length")
ctl_dist = [
    x for x in CONTROL_PART["differences"] if any(verdict(x, b) for b in ("10", "21", "42"))
]
check(not ctl_dist, "no control comparison distinguishable")
cprim = {
    x["first"]: x
    for x in CONTROL_PART["differences"]
    if not x["secondary"] and x["second"] == "random"
}
define("CtlLlmRandMean", sgn(cprim["llm"]["mean"]))
define("CtlReflRandMean", sgn(cprim["llm_reflect"]["mean"]))
dist21 = sum(x["distinguishable"] for p in PARTS.values() for x in p["differences"])
define("DistinguishableTwentyOne", str(dist21))

# ---------------------------------------------------------------------------
# Decay, spread, rank correlation, costs


for part_name, part in PARTS.items():
    pp = macro_part(part_name)
    for sysname, dec in part["decay"].items():
        s = macro_part(sysname)
        for stage in ("research", "validation", "holdout"):
            define(f"Med{pp}{s}{stage.capitalize()}", num(dec[stage]))
    for sysname, spread in part["seed_spread"].items():
        s = macro_part(sysname)
        define(f"Mean{pp}{s}Holdout", num(spread["mean"]))
        define(f"Range{pp}{s}Holdout", f"{num(spread['min'])} to {num(spread['max'])}")
    for sysname, rc in part["rank_correlation"].items():
        s = macro_part(sysname)
        define(f"Rank{pp}{s}", num(rc["median"]))
        define(f"RankRange{pp}{s}", f"{num(min(rc['per_seed']))} to {num(max(rc['per_seed']))}")
    for sysname, c in part["costs"].items():
        s = macro_part(sysname)
        define(f"CostZero{pp}{s}", num(c["0"]))
        define(f"CostTen{pp}{s}", num(c["10"]))
    for sysname, curve in part["curves"].items():
        # Median best eligible research Sharpe at the end of the run: after the
        # last attempt, or for the long run (no per-attempt curve) at its end.
        series = curve["by_attempt"]["median"] or curve["by_time"]["median"]
        last = [v for v in series if v is not None][-1]
        define(f"Best{pp}{macro_part(sysname)}", num(last))
    for sysname, tm in part["time_matched"].items():
        s = macro_part(sysname)
        define(f"TmAttempts{pp}{s}", thousands(statistics.median(tm["attempts"])))
        define(f"TmMin{pp}{s}", thousands(min(tm["attempts"])))
        define(f"TmMax{pp}{s}", thousands(max(tm["attempts"])))
        define(f"TmLimit{pp}{s}", f"{tm['limit_s']:.0f}")
        check(tm["exhausted"] == 0, "no time-matched cut exhausted")

# Identical holdout results among the 24 market selections (counted for the paper).
holdouts = [
    sel["holdout"] for s in ("random", "llm", "llm_reflect") for sel in MARKET["selected"][s]
]
define("MarketSelections", str(len(holdouts)))
# Rounded to nine decimals, the precision of the behaviour hash: random search's
# selections on seeds 101 and 106 are different formulas with the same decisions,
# and their Sharpe ratios differ only in the fourteenth decimal.
define("DistinctHoldouts", str(len({round(x, 9) for x in holdouts})))

# ---------------------------------------------------------------------------
# Attempt outcomes


for part_name, part in PARTS.items():
    for sysname in ("random", "llm", "llm_reflect"):
        t = part["attempts"][sysname]["total"]
        n = part["attempts"][sysname]["attempts"]
        dup = t["duplicate_canonical"] + t["duplicate_behaviour"]
        inv = t["invalid_json"] + t["invalid_strategy"]
        tag = f"{macro_part(part_name)}{macro_part(sysname)}"
        define(f"Ok{tag}", str(t["ok"]))
        define(f"Inv{tag}", str(inv))
        define(f"InvPct{tag}", pct(inv / n, 1 if inv / n < 0.1 else 0))
        define(f"Dup{tag}", str(dup))
        define(f"DupPct{tag}", pct(dup / n, 1 if dup / n < 0.1 else 0))
        check(t["eval_error"] == 0 and t["llm_error"] == 0, "no failed attempt")
        check(t["ok"] + inv + dup == n, "attempt outcomes add up")
agent_totals = [p["attempts"][s]["total"] for p in PARTS.values() for s in ("llm", "llm_reflect")]
define("InvalidJson", str(sum(t["invalid_json"] for t in agent_totals)))
define("InvalidAll", str(sum(t["invalid_json"] + t["invalid_strategy"] for t in agent_totals)))
define("AttemptsPerSystem", str(MARKET["attempts"]["random"]["attempts"]))

# ---------------------------------------------------------------------------
# The control: frozen rates, D-87 recount, inflation, reference


ctl = REPORT["control"]
bh_by_seed = {sel["seed"]: sel for sel in CONTROL_PART["selected"]["buy_and_hold"]}
recount = {}
for sysname in SYSTEMS:
    phantom = frozen_fp = prereg_fp = 0
    for sel in CONTROL_PART["selected"][sysname]:
        bh = bh_by_seed[sel["seed"]]
        won_research = sel["research"] > bh["research"]
        won_holdout = sel["holdout"] > bh["holdout"]
        phantom += won_research
        frozen_fp += won_holdout
        prereg_fp += won_research and won_holdout
    stats = ctl["systems"][sysname]
    check(phantom == stats["phantom_alpha"]["successes"], f"phantom alpha {sysname}")
    check(frozen_fp == stats["false_pass"]["successes"], f"false pass {sysname}")
    recount[sysname] = prereg_fp

ref = ctl["reference"]
ref_phantom = ref_frozen = ref_prereg = 0
for market in CONTROL["reference"]["markets"]:
    sr, bh_r = market["research"]["selected"], market["research"]["buy_and_hold"]
    sh, bh_h = market["holdout"]["selected"], market["holdout"]["buy_and_hold"]
    won_r = sr is not None and sr > bh_r
    won_h = sh is not None and sh > bh_h
    ref_phantom += won_r
    ref_frozen += won_h
    ref_prereg += won_r and won_h
check(ref_phantom == ref["phantom_alpha"]["successes"], "reference phantom alpha")
check(ref_frozen == ref["false_pass"]["successes"], "reference false pass")
check(
    sum(m["selected"] is None for m in CONTROL["reference"]["markets"])
    == ref["markets"] - ref["selected"],
    "reference selections",
)
# D-87 states the pre-registered counts; they must come out the same here.
check([recount[s] for s in SYSTEMS] == [0, 4, 2, 2, 3] and ref_prereg == 56, "D-87 recount")

for sysname in SYSTEMS:
    s = macro_part(sysname)
    st = ctl["systems"][sysname]
    define(f"Pa{s}", str(st["phantom_alpha"]["successes"]))
    define(
        f"PaCi{s}",
        f"{100 * st['phantom_alpha']['low']:.0f}--{100 * st['phantom_alpha']['high']:.0f}\\%",
    )
    define(f"Fp{s}", str(st["false_pass"]["successes"]))
    define(f"FpPre{s}", str(recount[sysname]))
    define(f"Infl{s}", num(st["inflation"]["median"]))
    define(f"InflRange{s}", f"{num(st['inflation']['min'])} to {num(st['inflation']['max'])}")
    define(f"Edge{s}", num(st["edge_inflation"]["median"]))
    define(
        f"EdgeRange{s}", f"{num(st['edge_inflation']['min'])} to {num(st['edge_inflation']['max'])}"
    )
define("RefPa", str(ref["phantom_alpha"]["successes"]))
define("RefPaRate", pct(ref["phantom_alpha"]["rate"]))
define(
    "RefPaCi",
    f"{100 * ref['phantom_alpha']['low']:.0f}--{100 * ref['phantom_alpha']['high']:.0f}\\%",
)
define("RefFp", str(ref["false_pass"]["successes"]))
define("RefFpRate", pct(ref["false_pass"]["rate"]))
define("RefFpPre", str(ref_prereg))
define("RefFpPreRate", pct(ref_prereg / ref["markets"]))
define("RefSelected", str(ref["selected"]))
define("RefGroups", str(ref["phantom_alpha"]["by_group"]["groups"]))
define("RefGroupMin", pct(ref["phantom_alpha"]["by_group"]["min"]))
define("RefGroupMax", pct(ref["phantom_alpha"]["by_group"]["max"]))
define("BhTrue", num(ctl["true_sharpe"]["buy_and_hold"]["mean"], 3))
define("BhTrueSe", num(ctl["true_sharpe"]["buy_and_hold"]["standard_error"], 3))


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


k_rand = ctl["systems"]["random"]["phantom_alpha"]["successes"]
define("BinomAtRate", pct(binom_cdf(k_rand, 8, ref["phantom_alpha"]["rate"])))
define("BinomAtLow", pct(binom_cdf(k_rand, 8, ref["phantom_alpha"]["low"])))
define("BinomAtHigh", pct(binom_cdf(k_rand, 8, ref["phantom_alpha"]["high"])))
check(
    k_rand / 8 < ref["phantom_alpha"]["by_group"]["min"],
    "random search below every reference group",
)

# True Sharpe of each control selection, through the ledger's canonical hashes.
holdout_line = next(line for line in LEDGER if line["record"] == "holdout")
true_of = CONTROL["true_sharpe"]["strategies"]
bh_true = ctl["true_sharpe"]["buy_and_hold"]["mean"]
control_points: dict[str, list[tuple[float, float]]] = {s: [] for s in SYSTEMS}
for e in holdout_line["evaluated"]:
    if e["part"] != "control" or "system" not in e:
        continue
    sysname = e["system"] if e["system"] != "random_long" else f"random@{e['matched_to']}"
    sel = next(x for x in CONTROL_PART["selected"][sysname] if x["seed"] == e["seed"])
    control_points[sysname].append((true_of[e["canonical_hash"]]["mean"], sel["research"]))
    edge_points = control_points.setdefault(f"edge:{sysname}", [])
    edge_points.append(
        (
            (sel["research"] - bh_by_seed[e["seed"]]["research"]),
            true_of[e["canonical_hash"]]["mean"] - bh_true,
        )
    )
for sysname in SYSTEMS:
    pts = control_points[sysname]
    check(len(pts) == 8, f"eight control selections {sysname}")
    infl = statistics.median(r - t for t, r in pts)
    check(
        abs(infl - ctl["systems"][sysname]["inflation"]["median"]) < 1e-12, f"inflation {sysname}"
    )
    edge = statistics.median(a - b for a, b in control_points.pop(f"edge:{sysname}"))
    check(
        abs(edge - ctl["systems"][sysname]["edge_inflation"]["median"]) < 1e-12,
        f"edge inflation {sysname}",
    )
max_true = max(t for s in SYSTEMS for t, _ in control_points[s])
define("MaxTrueSelected", num(max_true, 3))
define("MaxTrueGap", num(max_true - bh_true, 3))
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
above = sum(t > bh_true for s in SYSTEMS for t, _ in control_points[s])
define("SelectionsAboveBhTrue", WORDS[above] if above < 10 else str(above))
define("ControlSelections", str(sum(len(control_points[s]) for s in SYSTEMS)))
define("DatasetHash", ARCHIVE["freeze"]["runs"][0]["dataset_content_sha256"])
check(ARCHIVE["freeze"]["freeze_sha256"] == run["freeze_sha256"], "archive freeze")

# When the long random run's median best research Sharpe first reached the level
# the slower agent ended at (market and control part).
for part_name, part in PARTS.items():
    target = max(
        [v for v in part["curves"][s]["by_attempt"]["median"] if v is not None][-1]
        for s in ("llm", "llm_reflect")
    )
    c = part["curves"]["random_long"]["by_time"]
    first = next(
        t for t, v in zip(c["grid"], c["median"], strict=True) if v is not None and v >= target
    )
    define(f"LongPass{macro_part(part_name)}", f"{first:.1f}")
define("CtlLongResearchRandLlm", num(CONTROL_PART["decay"]["random@llm"]["research"]))
define("CtlLongResearchRandRefl", num(CONTROL_PART["decay"]["random@llm_reflect"]["research"]))

# ---------------------------------------------------------------------------
# Tables


def write(name: str, text: str) -> None:
    (OUT_GEN / name).write_text(text)


rows = []
for sysname in ("llm", "llm_reflect"):
    x = prim[sysname]
    rows.append(
        f"{NAME[sysname]} $-$ random search & {sgn(x['mean'], 3)}"
        f" & {interval(*x['seeds_interval'], 3)}"
        f" & {interval(*x['days_interval']['21'], 3)}"
        f" & {'yes' if x['distinguishable'] else 'no'} \\\\"
    )
write(
    "tab_primary.tex",
    "\\begin{tabular}{@{}lrccc@{}}\n\\toprule\n"
    "Comparison & Mean & Seeds interval & Days interval & Distinguishable \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n",
)

rows = []
for sysname in SYSTEMS + BASELINES:
    cells = []
    for part in (MARKET, CONTROL_PART):
        dec = part["decay"][sysname]
        cells += [num(dec["research"]), num(dec["validation"]), num(dec["holdout"])]
    mean_h = (
        num(MARKET["seed_spread"][sysname]["mean"]) if sysname in MARKET["seed_spread"] else "--"
    )
    rows.append(
        f"{NAME[sysname]} & "
        + " & ".join(cells[:3])
        + f" & {mean_h} & "
        + " & ".join(cells[3:])
        + " \\\\"
    )
write(
    "tab_decay.tex",
    "\\begin{tabular}{@{}lcccc@{\\hspace{1.4em}}ccc@{}}\n\\toprule\n"
    "& \\multicolumn{4}{c}{Market part} & \\multicolumn{3}{c}{Control part} \\\\\n"
    "\\cmidrule(r{1.4em}){2-5}\\cmidrule(l){6-8}\n"
    "System & Res. & Val. & Hold. & Mean hold. & Res. & Val. & Hold. \\\\\n\\midrule\n"
    + "\n".join(rows[:5])
    + "\n\\midrule\n"
    + "\n".join(rows[5:])
    + "\n\\bottomrule\n\\end{tabular}\n",
)


def cmp_name(first: str, second: str) -> str:
    sec = {
        "random": "random",
        "buy_and_hold": "buy and hold",
        "momentum_12_1": "momentum",
        "llm": "LLM agent",
        "random@llm": "random, same time",
        "random@llm_reflect": "random, same time",
    }[second]
    fst = {"random": "Random", "llm": "LLM agent", "llm_reflect": "LLM + refl."}[first]
    return f"{fst} $-$ {sec}"


def yn(v: bool) -> str:
    return "\\textbf{yes}" if v else "no"


rows = []
for part_name, part in PARTS.items():
    rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{part_name.capitalize()} part}}}} \\\\")
    for x in part["differences"]:
        label = cmp_name(x["first"], x["second"])
        if part_name == "market" and not x["secondary"] and x["second"] == "random":
            label = f"{label}$^{{\\ast}}$"
        if x["secondary"]:
            label = f"{label}$^{{\\dagger}}$"
        days21 = x["days_interval"]["21"]
        rows.append(
            f"\\quad {label} & {sgn(x['mean'])} & {interval(*x['seeds_interval'])} & "
            f"{interval(*days21, 4 if min(abs(v) for v in days21) < 0.005 else 2)} & "
            + " & ".join(yn(verdict(x, b)) for b in ("10", "21", "42"))
            + " \\\\"
        )
write(
    "tab_comparisons.tex",
    "\\begin{tabular}{@{}lrcc@{\\hspace{1em}}ccc@{}}\n\\toprule\n"
    "& & & & \\multicolumn{3}{c}{Distinguishable} \\\\\n\\cmidrule(l){5-7}\n"
    "Comparison & Mean & Seeds interval & Days interval (21) & 10 d & 21 d & 42 d \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n",
)


def median_range(x: dict) -> str:
    return f"{num(x['median'])} ({num(x['min'])}, {num(x['max'])})"


rows = []
for sysname in SYSTEMS:
    st = ctl["systems"][sysname]
    rows.append(
        f"{NAME[sysname]} & {st['phantom_alpha']['successes']} of 8 "
        f"({100 * st['phantom_alpha']['low']:.0f}--{100 * st['phantom_alpha']['high']:.0f}\\%) & "
        f"{st['false_pass']['successes']} of 8 & {recount[sysname]} of 8 & "
        f"{median_range(st['inflation'])} & {median_range(st['edge_inflation'])} \\\\"
    )
rows.append(
    f"Reference: random search, {ref['markets']} markets"
    f" & {ref['phantom_alpha']['successes']} of {ref['markets']} "
    f"({100 * ref['phantom_alpha']['low']:.0f}--{100 * ref['phantom_alpha']['high']:.0f}\\%) & "
    f"{ref['false_pass']['successes']} of {ref['markets']}"
    f" & {ref_prereg} of {ref['markets']} & & \\\\"
)
write(
    "tab_control.tex",
    "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{3.4cm}ccccc@{}}\n\\toprule\n"
    "& & \\multicolumn{2}{c}{False pass} & & \\\\\n\\cmidrule(lr){3-4}\n"
    "System & Phantom alpha & Frozen & Pre-reg.\\ (recount)"
    " & Sharpe inflation & Edge inflation \\\\\n\\midrule\n"
    + "\n".join(rows[:5])
    + "\n\\midrule\n"
    + rows[5]
    + "\n\\bottomrule\n\\end{tabular}\n",
)

rows = []
for part_name, part in PARTS.items():
    for sysname in ("random", "llm", "llm_reflect"):
        t = part["attempts"][sysname]["total"]
        n = part["attempts"][sysname]["attempts"]
        inv = t["invalid_json"] + t["invalid_strategy"]
        dup_c, dup_b = t["duplicate_canonical"], t["duplicate_behaviour"]
        rows.append(
            f"{part_name.capitalize()} & {NAME[sysname]} & {t['ok']} & {t['eligible']}"
            f" & {inv} ({pct(inv / n, 1)}) & {dup_c} & {dup_b} & {pct((dup_c + dup_b) / n, 1)}"
            f" & {part['curves'][sysname]['median_run_seconds']:.0f} \\\\"
        )
write(
    "tab_attempts.tex",
    "\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\n"
    "& & & & & \\multicolumn{3}{c}{Duplicates} & \\\\\n\\cmidrule(lr){6-8}\n"
    "Part & System & Evaluated & Eligible & Invalid & Written & Behaviour & Share"
    " & Median s \\\\\n\\midrule\n"
    + "\n".join(rows[:3])
    + "\n\\midrule\n"
    + "\n".join(rows[3:])
    + "\n\\bottomrule\n\\end{tabular}\n",
)

# ---------------------------------------------------------------------------
# Figures

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def tidy(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# Figure 1: holdout Sharpe of every selection, with its block-bootstrap interval.
fig, ax = plt.subplots(figsize=(6.3, 2.4))
for i, sysname in enumerate(SYSTEMS):
    sels = MARKET["selected"][sysname]
    ivs = MARKET["sharpe_intervals"][sysname]
    for j, (sel, iv) in enumerate(zip(sels, ivs, strict=True)):
        x = i + (j - 3.5) * 0.075
        lo, hi = iv["blocks"]["21"]
        ax.plot(
            [x, x],
            [lo, hi],
            color=COLOR[sysname],
            linewidth=0.9,
            alpha=0.55,
            solid_capstyle="round",
        )
        ax.plot(
            x,
            sel["holdout"],
            MARKER[sysname],
            color=COLOR[sysname],
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
    mean = MARKET["seed_spread"][sysname]["mean"]
    ax.plot([i - 0.33, i + 0.33], [mean, mean], color=INK, linewidth=1.2)
bh = MARKET["decay"]["buy_and_hold"]["holdout"]
mom = MARKET["decay"]["momentum_12_1"]["holdout"]
ax.axhline(bh, color=INK, linestyle="--", linewidth=0.9)
ax.axhline(mom, color=MUTED, linestyle=":", linewidth=1.1)
ax.axhline(0, color="#c3c2b7", linewidth=0.8)
ax.text(
    len(SYSTEMS) - 0.4,
    bh,
    f"buy and hold {bh:.2f}",
    va="bottom",
    ha="left",
    fontsize=7.5,
    color=INK,
    clip_on=False,
)
ax.text(
    len(SYSTEMS) - 0.4,
    mom,
    f"momentum {mom:.2f}",
    va="top",
    ha="left",
    fontsize=7.5,
    color=MUTED,
    clip_on=False,
)
ax.set_xticks(range(len(SYSTEMS)), [SHORT[s] for s in SYSTEMS])
ax.set_xlim(-0.55, len(SYSTEMS) - 0.45)
ax.set_ylabel("Holdout Sharpe ratio (2021–2025)")
tidy(ax)
fig.savefig(OUT_FIG / "fig_holdout.pdf")
plt.close(fig)

# Figure 2: every comparison, seeds interval and days interval, both parts.
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.9), sharey=True, sharex=True)
for ax, (part_name, part) in zip(axes, PARTS.items(), strict=True):
    diffs = part["differences"]
    for k, x in enumerate(diffs):
        y = len(diffs) - 1 - k
        primary = part_name == "market" and not x["secondary"] and x["second"] == "random"
        col = COLOR["llm"] if primary else INK
        lo, hi = x["days_interval"]["21"]
        ax.plot([lo, hi], [y + 0.14, y + 0.14], color=col, linewidth=0.9, alpha=0.8)
        slo, shi = x["seeds_interval"]
        ax.plot(
            [slo, shi],
            [y - 0.14, y - 0.14],
            color=col,
            linewidth=2.6,
            alpha=0.45,
            solid_capstyle="round",
        )
        ax.plot(
            x["mean"],
            y,
            "o",
            color=col,
            markersize=3.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
    ax.axvline(0, color="#c3c2b7", linewidth=0.8)
    ax.set_title(f"{part_name.capitalize()} part", loc="left")
    ax.set_xlabel("Difference in holdout Sharpe")
    tidy(ax, "x")
labels = [
    cmp_name(x["first"], x["second"]).replace("$-$", "−") + (" (time)" if x["secondary"] else "")
    for x in MARKET["differences"]
]
labels = [lab.replace("random, same time (time)", "random, same time") for lab in labels]
axes[0].set_yticks(range(len(labels)), labels[::-1])
for tick, x in zip(axes[0].get_yticklabels(), MARKET["differences"][::-1], strict=True):
    if not x["secondary"] and x["second"] == "random":
        tick.set_fontweight("bold")
handles = [
    plt.Line2D([], [], color=INK, linewidth=0.9, label="days interval (mean block 21 days)"),
    plt.Line2D([], [], color=INK, linewidth=2.6, alpha=0.45, label="seeds interval"),
    plt.Line2D(
        [], [], marker="o", linestyle="none", color=INK, markersize=3.8, label="mean over seeds"
    ),
    plt.Line2D([], [], color=COLOR["llm"], linewidth=1.6, label="primary comparison"),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7)
fig.savefig(OUT_FIG / "fig_comparisons.pdf")
plt.close(fig)

# Figure 3: research -> validation -> holdout, median over seeds.
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
stages = ["research", "validation", "holdout"]
for ax, (part_name, part) in zip(axes, PARTS.items(), strict=True):
    for sysname in SYSTEMS + BASELINES:
        dec = part["decay"][sysname]
        ys = [dec[s] for s in stages]
        style = {
            "linestyle": "--"
            if sysname == "buy_and_hold"
            else (":" if sysname == "momentum_12_1" else "-")
        }
        ax.plot(
            range(3),
            ys,
            marker=MARKER.get(sysname, None),
            color=COLOR[sysname],
            linewidth=1.6,
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=NAME[sysname],
            **style,
        )
    ax.set_xticks(range(3), ["Research\n2006–2016", "Validation\n2017–2020", "Holdout\n2021–2025"])
    if part_name == "control":
        ax.set_xticklabels(["Research", "Validation", "Holdout"])
    ax.set_title(f"{part_name.capitalize()} part", loc="left")
    ax.set_xlim(-0.15, 2.15)
    tidy(ax)
axes[0].set_ylabel("Median Sharpe ratio over 8 seeds")
axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
fig.savefig(OUT_FIG / "fig_decay.pdf")
plt.close(fig)


# Figure 4: best eligible research Sharpe so far, by attempt and by running time.
def clean(values: list) -> list[float]:
    return [math.nan if v is None else v for v in values]


fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.7), sharey="row")
for col, (part_name, part) in enumerate(PARTS.items()):
    ax = axes[0, col]
    for sysname in ("random", "llm", "llm_reflect"):
        med = clean(part["curves"][sysname]["by_attempt"]["median"])
        ax.step(
            range(1, len(med) + 1),
            med,
            where="post",
            color=COLOR[sysname],
            linewidth=1.6,
            label=NAME[sysname],
        )
    ax.set_xlabel("Attempt")
    ax.set_title(f"{part_name.capitalize()} part", loc="left")
    ax.set_xlim(1, 40)
    tidy(ax)
    ax = axes[1, col]
    for sysname in ("random", "llm", "llm_reflect", "random_long"):
        c = part["curves"][sysname]["by_time"]
        ax.step(
            c["grid"],
            clean(c["median"]),
            where="post",
            color=COLOR[sysname],
            linewidth=1.6,
            label="Random search, 40,000 attempts" if sysname == "random_long" else NAME[sysname],
        )
    ax.set_xscale("log")
    ax.set_xlabel("Running time (s, log scale)")
    tidy(ax)
axes[0, 0].set_ylabel("Best eligible\nresearch Sharpe (median)")
axes[1, 0].set_ylabel("Best eligible\nresearch Sharpe (median)")
fig.tight_layout(h_pad=1.2)
fig.legend(
    handles=axes[1, 1].get_legend_handles_labels()[0],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncol=4,
    fontsize=7,
)
fig.savefig(OUT_FIG / "fig_curves.pdf")
plt.close(fig)

# Figure 5: the control. Left, research Sharpe against true Sharpe for every
# selection; right, phantom-alpha rates against the reference.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
ts_all = [t for pts in control_points.values() for t, _ in pts]
rs_all = [r for pts in control_points.values() for _, r in pts]
xlo, xhi = min(ts_all) - 0.04, max(max(ts_all), bh_true) + 0.06
ylo, yhi = min(rs_all) - 0.06, max(rs_all) + 0.06
for sysname in SYSTEMS:
    ts = [t for t, _ in control_points[sysname]]
    rs = [r for _, r in control_points[sysname]]
    ax1.plot(
        ts,
        rs,
        MARKER[sysname],
        color=COLOR[sysname],
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.5,
        linestyle="none",
        label=NAME[sysname],
    )
ax1.plot(
    [min(xlo, ylo), max(xhi, yhi)], [min(xlo, ylo), max(xhi, yhi)], color="#c3c2b7", linewidth=0.8
)
ax1.axvline(bh_true, color=INK, linestyle="--", linewidth=0.9)
ax1.text(bh_true + 0.005, yhi - 0.03, "buy and hold,\ntrue Sharpe", fontsize=7, va="top", ha="left")
ax1.set_xlim(xlo, xhi)
ax1.set_ylim(ylo, yhi)
ax1.set_xlabel("True Sharpe ratio (mean over 200 fresh markets)")
ax1.set_ylabel("Research Sharpe ratio")
ax1.set_title("Selections on the control part", loc="left")
tidy(ax1, "both")
ys = list(range(len(SYSTEMS)))[::-1]
ax2.axvspan(
    ref["phantom_alpha"]["low"], ref["phantom_alpha"]["high"], color=GRID, alpha=0.8, linewidth=0
)
ax2.axvline(ref["phantom_alpha"]["rate"], color=INK, linewidth=0.9)
ax2.text(
    ref["phantom_alpha"]["rate"] - 0.01,
    -0.55,
    f"reference, {ref['markets']} markets: {100 * ref['phantom_alpha']['rate']:.0f}%",
    fontsize=7,
    va="bottom",
    ha="right",
)
for y, sysname in zip(ys, SYSTEMS, strict=True):
    st = ctl["systems"][sysname]["phantom_alpha"]
    ax2.plot([st["low"], st["high"]], [y, y], color=COLOR[sysname], linewidth=1.0)
    ax2.plot(
        st["rate"],
        y,
        MARKER[sysname],
        color=COLOR[sysname],
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.5,
    )
    ax2.text(1.03, y, f"{st['successes']}/8", va="center", fontsize=7.5)
ax2.set_yticks(ys, [SHORT[s].replace("\n", " ") for s in SYSTEMS])
ax2.set_xlim(0, 1.12)
ax2.set_ylim(-0.6, len(SYSTEMS) - 0.1)
ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
ax2.set_xlabel("Phantom-alpha rate (exact 95% interval)")
ax2.set_title("Selection beat buy and hold on research", loc="left")
tidy(ax2, "x")
fig.tight_layout(w_pad=1.5)
fig.legend(
    handles=ax1.get_legend_handles_labels()[0],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncol=3,
    fontsize=7,
)
fig.savefig(OUT_FIG / "fig_control.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------

lines = [
    "% Generated by paper/make_figures.py from results/benchmark-v1. Do not edit by hand.",
    f"% matplotlib {matplotlib.__version__}",
]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUMBERS.items()]
(OUT_GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"{len(NUMBERS)} numbers, 5 tables, 5 figures; matplotlib {matplotlib.__version__}")
