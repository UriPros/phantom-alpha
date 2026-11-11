# Progress

Read `CLAUDE.md` first, then this file, then `PLAN.md`.
Words used precisely: **implemented** = the code exists; **tested** = automated
tests pass and their output was shown; **verified** = run end to end and the
result inspected.

## Current state (2026-11-11)

**Phase: `PLAN.md` approved by Oriol on 2026-11-11 (section 13 defaults accepted;
no-alpha control moved into the MVP, D-18; stop points after M1, M3, M4, D-19).
M0 is next. No project code exists yet.**

Deadline that shapes the order of work: M0 to M4 done and solid by 2026-11-16.

## Done

| Item | State |
|---|---|
| Hardware and tool check (M2 Pro, 16 GB RAM, 10 cores, macOS 27) | verified |
| Installed with Homebrew: `uv` 0.13.7, `ollama` 0.40.16, `gh` 2.103.3 | verified (versions printed) |
| Pulled `qwen3.5:9b-q4_K_M` (6.6 GB) and `qwen3.5:4b-q4_K_M` (3.3 GB) | verified (`ollama list`) |
| `scripts/measure_llm_latency.py` | implemented and run; no automated test (standalone measurement script) |
| LLM latency measured on this machine, raw output in `docs/measurements/` | verified |
| git repository on `main`, remote `origin`, `.gitignore` | verified |
| `PLAN.md`, `CLAUDE.md`, `docs/DECISIONS.md` (D-1 to D-17) | written |

## Next

1. **M0:** scaffold (`pyproject.toml`, uv lockfile, `src/` layout, ruff, mypy,
   pytest, CLI stub, CI workflow).
2. **M1:** metrics signatures, docstrings, beginner-friendly hand-computed tests
   and `docs/METRICS_GUIDE.md`, handed to Oriol to implement. **Stop point.**

## Known issues and things to remember

- **GitHub access:** `git push` over HTTPS works through credentials already in
  the macOS keychain (only outside Claude Code's sandbox). `gh` is installed but
  **not logged in**; `gh auth login` is needed before CI results can be read from
  the terminal in M0. Oriol runs it, since it is a login.
- **The Ollama server is not a background service.** Start it when needed:
  `ollama serve` (leave it running in a terminal tab). The latency numbers were
  taken with `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1`.
- **Installing Ollama pulled in `python@3.15` as a Homebrew dependency** and
  re-pointed `/opt/homebrew/bin/python3` from 3.14 to 3.15. `python3.14` is still
  installed. The shell's default `python3` is still the system 3.9.6. The project
  uses neither (uv pins 3.12), but other things on this Mac that call Homebrew's
  `python3` now get 3.15.
- **`uv` was already installed in `~/.local/bin`** (not visible from Claude Code's
  sandboxed shell, which is why it was reported missing). The Homebrew copy is a
  second install of the same tool. Either works; `brew uninstall uv` removes the
  duplicate if wanted.
- **Model disk use is 9.9 GB**, more than the ~8 GB estimated when asking,
  because the current Qwen builds include a vision encoder.
- **Thinking mode must stay off** (`think: false`); see D-5.
- **Data sources are not yet tested.** Whether Yahoo Finance and Stooq downloads
  work today is the first check of M2.
- **CI on a private repo uses GitHub's included Actions allowance:** USD 12 of
  compute per month on the Free plan, about 2,000 minutes on the standard Linux
  runner (checked in GitHub's billing docs on 2026-11-11). With no payment
  method on file, jobs are blocked once it is used up, never billed. The
  workflow will use one Python version to stay well inside it.
- Claude Code's sandbox blocks `sysctl`, `.git` writes, Homebrew and the Ollama
  port; those commands have to run outside it.
