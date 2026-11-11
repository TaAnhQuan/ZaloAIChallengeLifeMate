# Local-first LLM selection and fail-fast runtime check

Written November 6, 2026. Owner: ASR member (changes touch `codes/agent`; tell the agent member).

## Problem

`codes.agent.infer` always loaded `Qwen/Qwen3.5-4B` from `.runtime/huggingface` (offline), after the 12-minute ASR stage.
With the weights missing it failed late with a misleading "couldn't connect to huggingface.co" (the real cause was an
incomplete snapshot: the two weight shards were never downloaded). The Ollama-first choice existed only in `benchmark.py`.

## Rule (benchmark.py and infer.py)

1. A matching model in the local machine's Ollama (`qwen3.5:4b`, else `qwen3.5:9b`) is used. It is development only
   (not revision-pinned, may exceed the 5B limit); in `infer.py` it writes `preview.jsonl`, never `submission.jsonl`.
2. Else the pinned Transformers snapshot in `.runtime/huggingface` is used, after a filesystem completeness check.
3. Else the run stops in under a second, before the ASR stage and before creating an output folder, listing the
   missing files and the download command.

Flags: `--backend auto|ollama|transformers` (default `auto`), `--ollama-url`, `--ollama-model`.

## Audit of model loading

| Place | Model | Result |
|---|---|---|
| `codes/agent/backend.py` | Qwen via Transformers | runtime path, unchanged |
| `codes/agent/benchmark.py` | `select_backend` | Ollama-first (earlier change) |
| `codes/agent/infer.py` | was `TransformersBackend` directly | now `preflight_backend` + `select_backend` |
| `asr_worker.py`, `prepare_asr.py`, `codes/zaic_asr`, `asr_tools/history.py` | PhoWhisper (HF cache) | unchanged: no Ollama equivalent |
| `codes/demos/asr_agent` | Ollama only | unchanged |

## Done

- [x] `backend_select.py`: `runtime_snapshot_status`, `choose_backend`/`preflight_backend`, `build_backend`, `select_backend`.
- [x] `infer.py`: backend flags, preflight before the ASR stage, `release=backend.is_production`, preview-only for Ollama,
  `manifest["backend"]`, `summary["production_backend"]`.
- [x] Tests: snapshot status (missing, shards missing, complete, single file), preflight fail-fast, Ollama preferred over an
  incomplete runtime, infer Ollama run writes preview only, infer stops before ASR. Existing infer/benchmark tests pass
  `--backend transformers` so they never reach the machine's real Ollama. 218 tests green.
- [x] Real checks: forced runtime on the incomplete cache fails in 0.2 s; `infer --limit 2` on local `qwen3.5:9b` wrote a preview.
- [x] Docs: `codes/agent/README.md`, root `README.md`, `docs/wiki/ASR-Module.md`.
- [x] Cache cleanup (Qwen leftovers only): partial Qwen3.5-4B in `.runtime/huggingface`, Qwen3-4B stub in
  `~/.cache/huggingface`. PhoWhisper and the jina embeddings were kept.

## Still open

- [ ] A release candidate needs the real Qwen3.5-4B weights (about 8 GB) in `.runtime/huggingface`
  (`--backend transformers`); only that path can write `submission.jsonl`.
- [ ] Tell the agent member: `benchmark.py`, `infer.py`, `benchmark_report.py` were edited; `--backend` defaults to `auto`,
  so on a machine with a local Qwen in Ollama pass `--backend transformers` for reproducible baseline runs.
