# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Zalo AI Challenge 2026 — **LifeMate**: a voice assistant agent. Input is audio + context + history + installed tool schemas; output is a `submission.jsonl` line per sample: `{"id", "tool_calls", "state_hash"}`. The pipeline is ASR (PhoWhisper) → LLM agent → organizer's `ToolEnv` tools. Score = state-hash gate × tool-call F1 (see `plans/archive/TEAMMATE_MVP.md`, "Phase 3"). Docs are partly Vietnamese (`data/README.md` is the organizer's spec — read it for data/tool formats).

Run everything from the repo root. Python 3.10+ (3.12 recommended for ASR). Unit tests, replay, and history `--dry-run`/`--audit-only` use only the standard library; model inference needs `pip install -e '.[asr]'` plus a PyTorch build matched to the GPU. If present, use `.runtime/asr-venv/bin/python` for ASR commands.

## Commands

```bash
python -B -m unittest discover -s tests -v                 # all tests (no data/model needed)
python -B -m unittest tests.test_asr_tools.<Class>.<test>    # single test
python -B -m codes.evaluation.replay [--limit 20 --output-dir reports/gold-replay-smoke]   # gold replay; exit 0 pass / 1 failures / 2 setup error
python -B -m codes.asr_tools.history --dry-run --report-dir reports/history-preflight       # coverage check, no model
python -B -m codes.asr_tools.history --device cuda:0 --batch-size 8 [--limit 20 --output <new file>]   # transcribe train history (rerun to resume)
python -B -m codes.asr_tools.history --audit-only           # rebuild WER/review reports, no model
```

No linter/formatter is configured.

## Architecture

- `codes/zaic_asr/` — ASR **library** for the agent (`ASR` in `model.py`: thread-safe, content-keyed cache, pinned revision; `audio.py`, `fingerprint.py`, `runtime.py`; paths in, text out, no record format); only library files live here. `python -m codes.zaic_asr` transcribes individual files. See `codes/zaic_asr/README.md`.
- `codes/asr_tools/` — dev/data-exploration tools that use the library but are never imported by it: history/final transcript export with atomic checkpoints and resume (`history.py`), WER and risk-flag reports (`metrics.py`, `audit.py`), record enumeration (`dataset.py`). See `codes/asr_tools/README.md`.
- `codes/demos/asr_agent/` — LangChain + local Qwen (Ollama) demo that exercises the ASR library; not the solution (9B model). `python -m codes.demos.asr_agent --bench 16` or with a question.
- `codes/evaluation/replay.py` — replays gold train labels through the organizer's `ToolEnv` and checks calls, results, call log, and state hash. Validates dataset/runtime consistency, not predictions.
- `codes/agent/` — implemented local Qwen backend, bounded controller, raw-audio ASR/agent runner, traces and actual submission export. The complete 634-row public draft exists locally; accuracy/timing gates remain open. The agent uses its own Transformers 5.22.1 environment; preserve ASR's 4.57.1 environment.
- `codes/evaluation/{matching,score,splits}.py` — implemented train-only local approximate scorer and frozen 200-case validation; 35 development/example IDs are reserved and 1,310 records form the training pool. See `codes/evaluation/README.md`. Updated-ASR validation baseline and Docker remain pending.
- `data/` (organizer kit, git-ignored, **never modify**): `train/`, `public_test/`, each with its own `zaic_tools` package, tool catalog, per-sample `*_environment/<id>/state.json`, and audio.
- `asr_output/`: final-request transcripts (`train_final.jsonl`, `public_test_final.jsonl`) and generated history transcripts. `reports/`, `.runtime/` are git-ignored generated outputs.
- `plans/`: plans grouped by area — `agent/` (agent workstream), `asr/` (ASR workstream), `archive/` (finished or superseded plans and result records), `PROJECT_LAYOUT.md` (owners and status). Notebook: `notebooks/data_explore_with_asr_result.ipynb`.

## Plans

When you draft a plan (including in plan mode), also save it inside this repository as `plans/<area>/<TOPIC>.md` (`asr/` for ASR work) and link it from `plans/README.md`. Do not leave it only in `~/.claude/plans/`. Update the saved file when the plan changes, and tick boxes as work is finished.

Current plan to the Nov 16 freeze: `plans/agent/OPEN_WORK_DIVISION.md`. Move a plan to `plans/archive/` once it is finished or superseded.
The user is the agent member and owns predicted-call scoring/frozen validation
as well as agent integration; the other member owns ASR internals and exports.

## Hard rules (competition + data integrity)

- **Never open, copy, or parse environment `state.json` files directly**; app data is accessed only through the organizer's tools. State snapshots via `get_state()` are training/debug only, never inference inputs.
- One `ToolEnv` per sample. Submit every executed call, including rejected/failed ones. Use `env.validate` before `env.call`. Take `tool_calls`/`state_hash` from `env.get_tool_calls()` / `env.get_state_hash()`; the model never supplies them. Never replay history actions (already applied).
- Different splits' `zaic_tools` packages must run in **separate Python processes**; load exactly one split per process.
- Labels, `audio_text`, transcript `ref`, expected hashes, and state snapshots must never reach model prompts (gold text only in an explicit train-only diagnostic mode). Do not create labels for public/private test.
- History: only `user` turns in `train.history` are transcribed. Join by `(id, turn_index)`, where `turn_index` is the history list index (assistant turns count) — not the `_uN` audio filename suffix.
- Keep raw ASR transcripts unchanged. Use a new output filename when changing model/revision/device/seed/batch size; only one process may write a given output file. Generated report files are overwritten — keep handwritten review notes elsewhere.
- Constraints: total params <6B, LLM <5B, context ≤16,384 tokens, offline inference, ≤30 s/sample (portal rules: A30, 64 GB RAM; the Docker guide says RTX 5090 32 GB — unresolved, design for the A30 and keep the image runnable on both; see `plans/agent/OPEN_WORK_DIVISION.md`), fixed seeds and deterministic/greedy decoding, pinned model revisions.
- ASR WER counts digits vs. spoken numbers as errors; review-queue risk flags are heuristics, not semantic accuracy.
