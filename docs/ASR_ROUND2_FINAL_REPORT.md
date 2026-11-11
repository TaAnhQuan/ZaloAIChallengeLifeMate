# ASR round 2: final report (2026-11-09)

Written for: the team owner reviewing the autonomous run of `plans/asr/ASR_ROUND2_EXECUTION_PLAN.md` (Phases A to G).
Nothing was committed, pushed or uploaded. Supporting detail: `docs/asr_round2/` (tracked copies; originals in the git-ignored `reports/asr/round2/`; phase reports, `issues.md`, `decision_log.md`, `validation_looks.json`).

## 1. Bottom line

| Question | Answer |
|---|---|
| Release ASR model | **small-run1 (PhoWhisper-small + LoRA, beam 5) stays.** Validation WER 13.20% raw, local end-to-end score 28.51. |
| Is it in the release path? | Yes. `infer.py --asr-model-dir --asr-beams --asr-model-manifest` verifies the folder by per-file sha256 before use and cross-checks the worker. Parity with the earlier transcripts: 651/651 clips identical. |
| Retrained on pool + hold-out (final-run1)? | Validation WER 12.92% (better) but end-to-end 27.65 vs 28.51 (-0.86, 95% interval -4.15 to +2.27). Not accepted under the rule "a model that lowers the score is not accepted". Kept on disk with its manifest. |
| How much can ASR still add? | Gold text for request and history gives 35.59 (+7.08, 95% +2.68 to +11.48). Under the 8-point gate, so no further ASR modeling (Phases C and F skipped). Most of that gap is in history text and non-critical words, not numbers or names. |
| Agent-side numbers | Number/time argument recovery 77.6% to 89.8% on cross-fit (303 targets), 84.6% to 94.2% on validation (52); 0 false fixes on gold text. End to end with hints: **29.89 vs 28.51 (+1.38, 95% +0.05 to +3.12; 4 better, 1 worse).** A modest gain; the interval barely excludes zero. Flag `--number-hints`, off by default. |
| Names | Module recovers 95.5% vs 81.8% exact on validation (22 slots), but that uses candidate lists from `ToolEnv.get_state()` on train (offline upper bound). Not wired: the test-time candidate list would need extra tool calls, which count as submitted calls. |
| **Biggest open risk** | The pinned Qwen3.5-4B backend took 32.6 to 74.5 s per sample here (every sample hit the deadline), against a 28 s budget. The Linux container test that should settle this **could not run** (Docker Hub pull stalled). The Docker image is untested. |

## 2. What was built (all new files unless noted)

- Release path: `codes/agent/asr_model_manifest.py`; flags in `infer.py`/`prepare_asr.py` (edits, flag-guarded); `asr_server.py`, `docker_predict.py` (per-sample loop with `time` ms and fallback row); `ZAC_SDPA_POLICY` in `backend.py` (default unchanged).
- Evaluation tooling: `training_code/asr_round2/` (split guard by id and audio sha256, decode/score/compare, paired bootstrap, validation-look counter, gold-patch ablation, cross-fit folds, fixed-recipe trainer, determinism check, `run_round2.ps1` stages, GPU preflight); `codes/asr_tools/asr_metrics.py`.
- Text modules: `codes/vi_text/` (numbers, names, hints).
- Docker draft: `docker/` (Dockerfile.DRAFT, requirements, predict.sh/py, notebook), `training_code/README.md`.
- Tests: 465 pass, 5 skipped.

## 3. Results by phase

**A (release path).** Public test, Ollama `qwen3.5:4b`, `--dev-submission`: 634 rows, complete, organizer validator passed, sha256 `588995013b968e59c2d7bd733468f5f013734ec7dcf5b1505cc2620658f94b07` in `reports/round2-runs/A4a-public-ollama-dev/submission.jsonl`. ASR + agent median 6.0 s, max 19.3 s. This is a development submission (Ollama, not the pinned model); you upload it yourself. I did not compute any statistics on public-test audio.

**B (ceiling).** Repeating the 28.51 run reproduced it exactly, so differences are not run noise. Patched-transcript ablation (P0 control = canonical style only, 26.83): gold numbers/times +0.83 over P0, gold names +0.24, both +1.08, other words +2.65, all request text +3.57. Gold history adds the rest of the ceiling.

**D/E (cross-fit).** Three fold models (fixed 3-epoch recipe) gave 3,884 unseen-clip transcripts: normalized WER 14.03%, critical-token error 6.54%. Parser and name thresholds were tuned only on them.

**G (final).** See section 1. Determinism: 107/107 clips identical across two decodes; ASR time mean 2.24 s, max 5.28 s per sample. Parameters: 241,734,912 + 4,659,865,088 = 4.902B.

## 4. Decisions

1. small-run1 stays; final-run1 not adopted (rule applied literally; the difference is a statistical tie).
2. Skip Phases C and F (gate B1: ceiling gain under 8 points).
3. Number hints: recommended on; names: not wired.
4. Validation ASR decodes: 3 of 3 used (`validation_looks.json`); none remain. Agent variants used for adoption: 1 of 5 (number hints).
5. Manifest for small-run1 lives outside its folder to keep the 28.51 provenance valid.
6. Reran recognition freshly (look 2) instead of bypassing a provenance mismatch, because the hand-off sources had changed.

## 5. What does not work or is unverified

1. **Pinned backend speed** (above). Likely causes: no `flash-linear-attention`/`causal-conv1d` (24 linear-attention layers in slow PyTorch), math-only attention on Windows, CPU JSON-constrained decoding. Added `flash-linear-attention` to `docker/requirements-agent.txt` (version still unpinned) and `ZAC_SDPA_POLICY=auto` to the Dockerfile; neither is tested. If it still exceeds 28 s on the grader's RTX 5090, the release needs a decision (smaller agent, fewer attempts, shorter prompts, or a relaxed constrained-decoding path) before the 11-15 freeze.
2. **Docker**: the image was never built. The 2 GB CUDA 13.2 base layer stalled twice. Untested: build, `--network none` run, 20-sample equality with the host run, Blackwell GPU. Run `docker build -f docker/Dockerfile.DRAFT -t zac2026-dryrun:v1 .` on a better connection (image names must be lowercase). At most 2 uploads remain, so a dry run before upload 1 matters.
3. **Training reproducibility**: memory-efficient attention backward is non-deterministic; recipe and seeds are pinned, bits are not. Inference is deterministic.
4. **Number hints** were measured only with Ollama qwen3.5:4b, not the pinned backend. The gain is small.
5. **Name module** numbers are an offline upper bound.
6. **Runaway repetition**: one cross-fit clip decoded to 455% WER (train_1353). A decode length/repetition guard is recommended but not added.
7. Local scorer is approximate (`lifemate-local-approx-v1`); the organizer score will differ. The public submission is the calibration chance.
8. History text matters more than request text for the agent (B2 vs ALL), which ASR-side changes to request audio cannot fix.

## 6. Issue log

19 issues, each with cause and fix, are in `reports/asr/round2/issues.md`. Main ones: download stalls (curl resume), Windows low-commit memory errors (no torch next to GPU jobs), provenance mismatch (regenerated, not bypassed), flash-only attention crash on Windows (`ZAC_SDPA_POLICY=auto`), pinned backend speed, Docker pull stall, missing `ZAC_SDPA_POLICY` in the Dockerfile (fixed).

## 7. Suggested next steps (your call)

1. Upload the A4a dev submission to calibrate local vs organizer score.
2. Run the Docker build and the Linux speed test on a good connection; this decides whether the pinned backend is shippable.
3. Decide whether to enable `--number-hints` in `docker/predict.py`.
4. Optionally add the repetition guard before the freeze.

## 8. Working tree

Uncommitted: modified flag-guarded files in `codes/agent/`, tests; new `codes/vi_text/`, `docker/`, `training_code/`, `reports`, `plans/asr/ASR_ROUND2_EXECUTION_PLAN.md`, docs. Run `git status` before committing.

## 9. Shipping state (2026-11-10)

small-run1 is copied to `saved_models/asr/` with `model_manifest.json` (11 files, 241,734,912 parameters, weights sha256 `dde11b61...5c3f`, verified by `verify_model_dir`). Weights and the `hf/` Qwen snapshot are git-ignored.
