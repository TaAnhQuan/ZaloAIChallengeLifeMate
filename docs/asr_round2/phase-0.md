# Phase 0: discovery (read-only)

Date 2026-11-09. Nothing was trained or decoded. Plan: `plans/asr/ASR_ROUND2_EXECUTION_PLAN.md`. Decisions so far: `decision_log.md`.
Phase S (shared setup) is in place: `validation_looks.py` (counter at 0 of 3, refuses a 4th), `paired_bootstrap.py`, `gpu_preflight.ps1`, `run_round2.ps1`, 17 new tests (105 round-2 tests pass).

## (a) Public runner and how it loads ASR

`python -m codes.agent.infer --split train|public_test --asr-python <py> --output-dir <new> [--ids ... | --limit N] [--backend auto|ollama|transformers] [--ollama-model TAG] [--dev-submission] [--guard-mode off|audit|enforce] [--demonstrations <json>] [--seconds 28]`.
Flow: preflight backend -> build audio jobs -> ASR **subprocess** `codes.agent.asr_worker` for all samples (offline, `memory_cache=False`) -> `recognized_request` -> agent loop per sample on a fresh `ToolEnv` -> `write_results`.
Gaps for Phase A: `infer.py` passes no model folder or beams to the worker (the worker and `prepare_asr.py` already accept `--model-dir/--beams`), and it never calls `recognition.validate_worker`. `submission.jsonl` is written only for a production backend, or Ollama with `--dev-submission` (refused at 5B or more). Default `--backend auto` picks Ollama `gemma4:e4b` (8B) first, so a default public run writes only a preview.

## (b) Docker

No Dockerfile, `predict.*`, compose or notebook in the repo. The organizer guide is `docs/Docker_Guide_ZAC2026_LifeMate.pdf` (19 pages); I extracted its text and summarized it in `docker_requirements.md`. Key points: CUDA base <= 13.2 (RTX 5090, driver 595.58.03), `/data` read-only in, `/result/submission.jsonl` out **with a per-sample `time` in ms**, fully offline, jupyter notebook for timing, training code + README with download URLs, fixed seeds.
Local state: Docker client 29.4.3, **daemon not running** (Docker Desktop and its WSL distro are stopped). WSL Ubuntu-22.04 is installed and sees the GPU (`nvidia-smi -L` works there).

## (c) Benchmark text modes

`benchmark.py --text-mode gold|cached_asr|verified_asr`. `gold` builds each request from the human `audio_text` (request and history) via `build_train_diagnostic_request`; it needs no recognition run and works with any backend including Ollama. `verified_asr` needs `--recognition-run`. `benchmark_report` takes `--recognition-run` as optional, so a gold-mode run can be scored. The experimental `patched` mode for Phase B3 does not exist yet.

## (d) Recognition verification and the model manifest

`recognition.validate_worker(metadata, jobs_path)` checks model id, revision, language, seed, decoding (`num_beams`), batch policy, device/dtype, library settings, dependency versions and the sha256 of the six ASR library files. For a custom model, `_custom_model` also requires the recorded `custom_model = {dir, files_sha256, beams}` to equal a fresh hash of **every top-level file of the folder** (so adding a file to `small-run1/merged` would invalidate the 28.51 recognition run; hence the manifest for small-run1 lives outside the folder).
Fields the model manifest will hold: format version, per-file sha256 and bytes, parameter count (safetensors header), base model and revision, link to `run.json` (path + sha), recipe, seeds, package versions.

## (e) Scripts named in the task

All present: `training_code/asr_round2/split_guard.py`, `training_code/asr_finetune/{prepare_data,train_lora,eval_wer,error_breakdown}.py`, `run_small.ps1`, `training_code/asr_round2/run_phase1.ps1`.
`train_lora.py` always uses the hold-out as its evaluation set (`load_best_model_at_end`), so Phases D and G use the new `train_fixed.py` instead (fixed epochs, no evaluation set).

## (f) GPU and Ollama

RTX 3060: 514 MiB used, 11.6 GB free, 13% utilization (desktop). Ollama server reachable; **no model loaded**. Installed: `qwen3.5:4b` (3.1 GB), `gemma4:e4b` (8.9 GB), `gemma4:31b-cloud`, `nomic-embed-text`. Note: `ollama ps` starts the Ollama app as a side effect; `gpu_preflight.ps1` therefore uses the HTTP API.

## (g) Environments, disk, weights

| Environment | Python | torch | transformers | other |
|---|---|---|---|---|
| `.venv` | 3.12.3 | 2.7.1+cu128 | 4.57.1 | peft 0.21.2, accelerate 1.15.0, hub 0.36.2, numpy 2.5.4, scipy 1.18.1 |
| `.runtime/asr-venv` | 3.12.3 | 2.7.1+cu128 | 4.57.1 | hub 0.36.2 |
| `.runtime/agent-venv` | 3.12.3 | 2.7.1+cu128 | 5.22.1 | bitsandbytes 0.50.2, accelerate 1.15.0, hub 2.4.0 |

D: has 49.5 GB free. Pinned Qwen3.5-4B is **not downloaded** (needs about 8 GB). PhoWhisper-medium weights were deleted earlier (about 3 GB if Phase F2 runs).

## Findings that change or sharpen the plan

1. **Docker output needs a `time` field and per-sample end-to-end timing.** `infer.py` runs ASR for all samples first, then the agent, and `write_results` accepts exactly `id/tool_calls/state_hash`. Phase A's runner flags make the leaderboard file; the Docker entry (`predict.py`, notebook) is a separate piece that needs its own loop and writer. Listed as open work in Phase G.
2. **The split name will be `private_test`**, and `audio_inputs.SPLITS` knows only `train` and `public_test`.
3. **The RTX 5090 (Blackwell) cannot be tested here**; `bitsandbytes` NF4 on that GPU is unverified. Risk for the pinned production backend.
4. **Training reproducibility is required by the organizers**, and `train_lora.py` is seeded but not bit-deterministic. Phase G should set deterministic algorithms and retrain twice to compare.
5. **Disk is tight but sufficient**: pinned Qwen (8 GB) + Docker image (CUDA devel, torch, Qwen, ASR, about 20 GB) + the gzip export. Free up space before Phase G.
6. **Docker needs to be started by you** (Docker Desktop is stopped); GPU is visible in WSL.

## Files created in Phase S/0

`training_code/asr_round2/{validation_looks,paired_bootstrap}.py`, `gpu_preflight.ps1`, `run_round2.ps1`; `tests/test_asr_round2_setup.py`; `plans/asr/ASR_ROUND2_EXECUTION_PLAN.md` (+ a link in `plans/README.md`);
`reports/asr/round2/{decision_log,validation_looks.json (0 of 3),docker_requirements,phase-0}.md`. One existing round-2 file of mine was edited: `decode_manifest.py` now consumes a validation look when it decodes validation clips.

## git status (nothing committed)

New: `codes/asr_tools/asr_metrics.py`, `tests/test_asr_*.py` (4 files), `training_code/`, `plans/asr/{ASR_FINETUNE_GUIDE,ASR_ROUND2_PLAN,ASR_ROUND2_EXECUTION_PLAN}.md`. Modified: `plans/README.md` (link lines). Earlier uncommitted work from previous days is unchanged. `reports/` and `.runtime/` are git-ignored.

## Open questions for STOP 0

1. OK to start Phase A (model manifest, runner flags, tests, parity run)?
2. The pinned Qwen3.5-4B download (about 8 GB, online once) can start now in the background while Phase A code is written. Start it?
3. Docker Desktop will need to be started by you before the Phase A5 container test. Do you want that test, or only the DRAFT Dockerfile and notebook?
