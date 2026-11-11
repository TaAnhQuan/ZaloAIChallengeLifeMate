# ASR round 2 (execution plan): release path, ASR ceiling, cross-fitting, agent-side numbers and names, gated retraining

## Context

`small-run1` (PhoWhisper-small + LoRA, beam 5) gives validation WER 13.20% and an end-to-end local score of **28.51**, but it is not yet in the
release path: `infer.py` always loads the pinned hub ASR, there is no model manifest, no Docker draft, and no real `submission.jsonl` with the tuned ASR.
This plan (a) puts the tuned model into the release path, (b) measures how much accuracy ASR can still add, (c) removes avoidable error sources with deterministic code
(number and name handling on the agent side), and (d) retrains only where a measurement justifies it. Gated phases, a STOP after each.
Today 2026-11-09; freeze 11-15; hard deadline 11-16 23:59 (UTC+7); at most 2 Docker uploads; leaderboard `submission.jsonl` uploads are done by the user, never by me.
Training labels stay exactly as written (no digit-to-word rewriting). Prompt-conditioned training is dropped.

Decided with the user: **agent LLM for Phase A = both**: an Ollama `qwen3.5:4b` `--dev-submission` run first (quick upload, calibrates the local scorer against the organizer score),
and the pinned Qwen3.5-4B production run (the Docker/release candidate).

## Facts checked in the repo (read-only)

| Item | Finding |
|---|---|
| Public runner | `codes/agent/infer.py`: `--split public_test --asr-python <py> --backend auto|ollama|transformers [--dev-submission] --output-dir <new>`. ASR runs as a subprocess `codes.agent.asr_worker` (library, offline); `infer.py` passes **no** model folder or beam flag to it and never calls `recognition.validate_worker`. `submission.jsonl` is written only for a production backend, or Ollama + `--dev-submission` (refused at 5B or more) |
| Already in place (this project, earlier today) | `asr_worker.py --model-dir/--beams`, `prepare_asr.py --asr-model-dir/--asr-beams`, `recognition._custom_model` (verifies the folder's per-file sha256), `audio_inputs.model_dir_files`; 3 tests |
| Default backend today | `--backend auto` prefers Ollama `gemma4:e4b` (8B, over the 5B limit) so a default public run writes only a preview. Pinned Qwen3.5-4B (`851bf6e8...`, ~8 GB) is **not on disk**; `.runtime/agent-venv` (transformers 5.22.1, bitsandbytes) exists |
| Benchmark text modes | `benchmark.py --text-mode gold|cached_asr|verified_asr`. `gold` builds requests from `audio_text` via `build_train_diagnostic_request` and works with any backend (so it works with Ollama). Provenance and report are tied to a recognition run for `verified_asr` |
| Validator | `data/public_test/zaic_tools` has `--validate`; per its README run from the data package folder: `cd data; $env:PYTHONPATH="public_test"; python -m zaic_tools --split public_test --root . --validate <file>` (not from inside `public_test\`) |
| Docker | No Dockerfile, `predict.*` or compose in the repo. Only the organizer guide `docs/Docker_Guide_ZAC2026_LifeMate.pdf`; **`Read` cannot render it here (poppler missing)**, so the text is extracted with `pypdf` installed into a throw-away `--target` folder (not the venv) |
| Splits helper | `codes/evaluation/splits.py::audio_components(records, jobs)` returns audio-connected groups (reuse for folds); `audio_inputs.make_audio_jobs` builds the jobs |
| Round-2 code already written | `codes/asr_tools/asr_metrics.py`; `training_code/asr_round2/{common,split_guard,shift_audio,decode_manifest,score_hyp,prompt_coverage,critical_breakdown,compare}.py`, `run_phase1.ps1`; shifted hold-out manifests in `.runtime/asr-finetune/round2/shifted/`; hold-out hypotheses for small-run1 (all 8 conditions) |
| Machine | RTX 3060, 11.5 GB free, no Ollama model loaded (note: `ollama ps` auto-starts the Ollama app), Python 3.12.3, torch 2.7.1+cu128, transformers 4.57.1 (ASR), peft 0.21.2 |

## How I read the rules where they conflict (veto any of these at approval)

1. **"Create new files only" vs adding flags to the runner.** Edits to existing files are limited to small flag-guarded additions: `codes/agent/infer.py` (A), `codes/agent/recognition.py` and `asr_worker.py` (extra manifest check, only when a custom model is used), `codes/agent/benchmark.py` (experimental `patched` text mode, B). Everything else is a new file. Production behavior without the new flags is unchanged and tested.
2. **Rule 1 (no selection with the hold-out) vs Phases C and F, which select on it.** I follow the phases: the hold-out (and its shifted copies) is the selection set for C and F1/F2; rule 1 means it is **not trained on before Phase G**. The cross-fitted folds (Phase D) are the clean development set for Phase E. Hold-out differences under 0.5 WER count as ties (its interval is about +/-2).
3. **Rule 2 cap of 5 agent variants vs Phase B's many runs.** The cap applies to variants that compete for adoption (C, F, G). Phase B runs are diagnostic ablations, not selections; I say so in the report.
4. **Rule 4 (offline evaluation may use state files) vs CLAUDE.md (never open `state.json`).** The offline name-candidate lists come from `ToolEnv(...).get_state()` through the organizer's tool package on the train split (allowed there for debugging), never by opening the files. The report states this.
5. **Model manifest location.** Writing `model_manifest.json` inside `small-run1/merged` would change the folder fingerprint recorded by the existing recognition run (the 28.51 provenance would fail). For small-run1 the manifest lives at `.runtime/asr-finetune/round2/model_manifests/small-run1.json`; the runner takes `--asr-model-manifest` (default: `<folder>/model_manifest.json`). New folders (Phase D, G) carry theirs inside.
6. **Validation-look counter** starts now at 0 of 3. Earlier looks (round 1 greedy, Phase 1 beam-5 decode, the `prepare_asr` end-to-end decode) are written into the file as "prior, not counted". A 4th decode is refused by `validation_looks.py`, called from `decode_manifest.py` and from the launcher before any `infer`/`prepare_asr` run on validation ids.
7. **Phase D uses a fixed 3 epochs, no early stopping** (the run1 recipe picked its epoch with the hold-out; the best epoch was the last one, 0.3042). Each fold trains on 2/3 of 1,210 samples, so its transcripts are slightly worse than the full model's; the report says so.

## Phase S: shared setup (about 30 min, after approval; before Phase 0 output)

New files: `training_code/asr_round2/validation_looks.py` (+ `reports/asr/round2/validation_looks.json`), `reports/asr/round2/decision_log.md`, `training_code/asr_round2/run_round2.ps1` (stages, background + log, calls `gpu_preflight`), `gpu_preflight.ps1`
(`nvidia-smi`, `ollama ps`, `ollama stop <loaded>`, abort if another process holds more than 1.5 GB of VRAM; Ollama jobs and training never overlap), `paired_bootstrap.py` (2,000 resamples, seed 0, from two `report/score/samples.jsonl` files).

## Phase 0: discovery (read-only) -> STOP 0

Report in `reports/asr/round2/phase-0.md`: (a) runner CLI and ASR load path (above), (b) Docker files (none) and the PDF text extracted with `pypdf --target` into the scratchpad and summarized into `docker_requirements.md`, plus `docker version` / GPU passthrough status,
(c) text modes (above), (d) `recognition.validate_worker` / `_custom_model` and the fields `model_manifest.json` must hold, (e) the nine scripts named in the task, (f) GPU/Ollama state, (g) `.venv`, `.runtime/agent-venv`, `.runtime/asr-venv` package versions, existence of `.runtime/agent-venv`, free disk (pinned Qwen needs about 8 GB), and a `git status`.

## Phase A: tuned model into the release path (mandatory, about 3 h plus the pinned download) -> STOP A

1. **Model manifest** (`training_code/asr_round2/make_model_manifest.py`, new): sha256 and byte size of every file, parameter count from the safetensors header (expect 241,734,912), base model and revision, link to `run.json` (path + sha), recipe, seeds, package versions. Output: path from rule-reading 5. Verify weights sha256 `dde11b61...5c3f`.
2. **Runner flags** (`infer.py`): `--asr-model-dir`, `--asr-beams`, `--asr-model-manifest`. New shared module `codes/agent/asr_model_manifest.py` (`verify_model_dir`: file set equal, every sha256, parameter count, base revision) used by `infer.py` and `prepare_asr.py`. With the flags: verify before the worker starts, pass `--model-dir/--beams` to `asr_worker`, add the manifest sha to the worker metadata, and after the ASR stage call `recognition.validate_worker(worker_manifest, jobs_path)`; any mismatch raises (fail closed) before any environment is created. Record `asr_custom_model` in `manifest.json`/`summary.json`. Without the flags nothing changes. Tests: extend `tests/test_agent_audio_inference.py` (fake worker, tampered file, wrong beams, missing manifest, default path unchanged) and new `tests/test_asr_model_manifest.py`.
3. **Parity (validation look 1 of 3):** `infer --split train --ids <the 200 val ids> --asr-model-dir ... --asr-beams 5 --backend ollama --ollama-model qwen3.5:4b` (a preview run, so it also exercises the agent stage). New `compare_recognition.py` compares its `asr/recognized.jsonl` with `reports/validation-asr-small-ft-beam5/asr/recognized.jsonl` clip by clip (identical vs different, diff list) and scores raw WER (expect 13.20%).
4. **Public test, two runs** (offline: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):
   - 4a. Ollama dev submission (about 70 min for 634 samples): `infer --split public_test --asr-model-dir ... --asr-beams 5 --backend ollama --ollama-model qwen3.5:4b --dev-submission`. Gives `submission.jsonl` marked `dev_submission`, for your first upload and the organizer-vs-local score calibration.
   - 4b. Production: download the pinned Qwen3.5-4B (one-time online, direct huggingface.co, `HF_HUB_DISABLE_XET=1`, verified with `backend_select.runtime_snapshot_status`) while 4a runs (network only), then `.runtime/agent-venv` + `--backend transformers` with the same ASR flags. This is the release candidate; its speed on the 3060 is unmeasured.
   - For both: `--validate` with the zaic_tools command above; per-sample time distribution (ASR, agent, sum: p50/p95/max) from `summary.json`; count of samples above 28 s.
5. **Docker:** follow the extracted guide; if the guide is not usable, a DRAFT `docker/Dockerfile.DRAFT` + `predict` entry draft (local model folder, no network, non-root, result written to `result/submission.jsonl`), plus an open-questions list. If Docker with GPU works: build, run 20 public samples with `--network none`, and require transcripts equal to the host run of 4b.
**STOP A:** I give you both `submission.jsonl` files with their checksums and do not upload anything.

## Phase B: how much can ASR still add (mandatory, about 4 h) -> STOP B

Same Ollama `qwen3.5:4b` settings and demonstrations as the 28.51 run, frozen 200 cases, `paired_bootstrap.py` against the 28.51 run. All runs unload other models first (`gpu_preflight`).

| Run | What |
|---|---|
| B1 noise floor | The 28.51 configuration again; report changed cases (score, termination) |
| B2 gold ceiling | `benchmark --text-mode gold` with the same settings and demonstrations |
| B3 patched | New `training_code/asr_round2/gold_patch.py` (+ tests): align each hypothesis to gold with the canonical-token alignment of `asr_metrics`, replace only the aligned tokens of one category with gold. Categories: P1 number/clock/money/weekday (`critical_mask`), P2 name/text-slot spans (`literal_slots` positions), P3 all other tokens, and P1+P2. Because patching works on canonical (spoken-form, lowercase, unpunctuated) text, a control **P0 = canonicalized, unpatched ASR** separates the style effect from the patch effect |
Scope of patching: request clips only (history stays raw ASR); the report says gold-ceiling minus patched rows include a history effect. The experimental mode is `benchmark.py --text-mode patched --patched-transcripts <jsonl> --experimental`, which is the only code path that reads such a file; `infer.py` never imports it, and a test asserts `infer` rejects it. Outputs: one table (run, score, state matches, strict successes, mean call F1, delta vs 28.51 with 95% interval); about 8 agent runs at 15 min.
**Gate B1:** gold minus 28.51 under 8 points -> ASR modeling is nearly exhausted: skip C and F, do D, E, G. Otherwise the largest of P1/P2/P3 decides what F targets. **STOP B.**

## Phase C: shifted-audio check of the augmented models (about 1.5 h; only if B1 says continue) -> folded into STOP B follow-up

`run_round2.ps1 -Stage C`: decode the hold-out and its 7 shifted copies (noise15, noise10, reverb, speed090, speed110, codec, mixed) with `small-aug` and `small-full-aug` (merged folders exist) at beam 5 using `decode_manifest.py`, score with `score_hyp.py`, table via `compare.py table` next to small-run1 (its hypotheses already exist).
Decision rule as specified (average over clean + 7 shifted better by at least 1.0 normalized WER and clean worse by at most 0.5). Because `mixed` re-uses clips of the other conditions, I also report the average over clean + the 6 independent conditions; the rule uses the 8-set average as written. No public-test audio.

## Phase D: cross-fitted ASR transcripts (core; about 2 h GPU, overnight) -> report, no separate STOP

New: `crossfit_folds.py` (3 folds over the 1,210 training samples: `audio_components` groups, stable hash of the group's smallest id, balance check on clips; writes `fold{k}_train.jsonl` and `fold{k}_heldout.jsonl` and `folds.json`),
`train_fixed.py` (shared by D, F1 and G: imports `Clips`, `Collator`, `snapshot_dir` from `training_code/asr_finetune/train_lora.py`; exact run1 recipe: LoRA r32/alpha64/dropout 0.05 on q,k,v,out,fc1,fc2, lr 5e-4 linear, warmup 100, 3 fixed epochs, batch 8 x accum 2, fp16, gradient checkpointing, seed 0, **no evaluation set**, checkpoint every epoch, `--resume`, `split_guard` first, `run_meta.json`, merge, `model_manifest.json` inside the new folder),
`run_crossfit.ps1` (per fold: train, decode its held-out fold with beam 5, `decode_manifest.py` resumable; background with logs).
Guard per fold: `SplitGuard().assert_clean(fold_train_rows)` plus `check_folds` (no sample id and no audio sha256 of fold k in its training manifest; validation, hold-out, reserved absent). Cost: 3 x about 21 min training + about 45 min decoding. 5-best is off by default (Phase 1 showed little value).
Outputs in `.runtime/asr-finetune/round2/crossfit/`: `crossfit_transcripts.jsonl` (clip id, sample id, kind, turn_index, fold, hypothesis, model manifest sha256; no gold text), `crossfit_hyp_scored.jsonl` (with gold, for scoring only) and `reports/asr/round2/crossfit_wer.md` (raw and normalized WER, critical-token error, name-slot and number-span recovery with bootstrap intervals via a new `--bootstrap` option of `score_hyp.py`, request vs history). 3,884-clip development set for Phase E.

## Phase E: agent-side numbers and names (core; about 1 day; pure Python, flag-guarded) -> STOP E

New package `codes/vi_text/` (self-contained; the agent never imports `codes/asr_tools`): `numbers_vi.py`, `names_vi.py`, `__init__.py`; tests `tests/test_vi_numbers.py`, `tests/test_vi_names.py` (at least 60 together). **No agent behavior changes before STOP E.**
- `numbers_vi.parse_numbers(text)` returns mentions with several candidates (value, kind, reading, confidence): digits, cardinals ("hai mươi sáu"), digit-by-digit ("hai sáu" 26, "chín lăm" 95, "bốn hai" 42), colloquial elision ("một trăm bảy mốt" 171), money ("nửa triệu", "một triệu rưỡi", "năm trăm nghìn"), times ("bảy rưỡi", "tám giờ kém mười lăm" = 7:45, "tám giờ mười lăm"), weekdays/"chủ nhật". `pick(candidates, lo, hi)` chooses by schema bounds (for example a 16-30 degree range). Parity tests against `asr_metrics.int_to_spoken` over 0-9999.
- `names_vi.match_entity(span, candidates)`: diacritic-insensitive keys, sound-confusion classes (ch/tr, s/x, d/gi/r, l/n, ng/ngh, tone loss, plus the final m/n/ng confusion needed for "tán/Tám" and "Lâm/Long"), syllable-wise alignment, kinship equivalences (mẹ/má/u/bầm, bố/ba/cha/tía, chú, cô, bác, dì, anh, chị). Returns ranked matches, `ambiguous`, and a recommendation (`use_top`, `ask`, `none`). Required cases: "chiếc tán" -> "chú Tám", "anh Lâm" -> "anh Long". Thresholds are tuned **only on the cross-fitted training transcripts**, never on validation.
- `training_code/asr_round2/argument_recoverability.py`: per speech-derived gold argument (number, time, name) on the cross-fitted request transcripts and then the validation request transcripts already decoded in Phase 1 (no new validation look): (a) parser ceiling from gold text, (b) from ASR text without the modules, (c) with the modules, and the **false-fix rate on gold text (must be at most 0.5%)**. Name candidate lists come from `ToolEnv.get_state()` on the train split (offline only; the report says so), with a second row using only gold `tool_results` (closer to what the agent will see).
- Where wiring would go (decided at STOP E, not implemented now): a candidates hint block in `codes/agent/prompts.py`, entity resolution against observed tool results in `codes/agent/guards.py`'s `ActionGuard.known`, and argument post-processing in `runner.py`, all behind one flag.
**Gate E:** propose wiring only if (c) beats (b) by at least 3 points on number/time or name recoverability. **STOP E.**

## Phase F: conditional training (at most one of F1 or F2) -> STOP F

- **F1 reverb/noise robustness**, only if C found no usable existing model (average gain under 1.0) or P1/P2 in B is large: `train_fixed.py --waveform-augment` (synthetic RIR with RT60 0.25-0.5 s from `shift_audio`, noise 10-20 dB, continuous speed 0.9-1.1, light SpecAugment) on the 1,210 samples, run1 recipe otherwise, new folder `small-run2`. Accept only if, on the hold-out clean and shifted sets, the shifted-set average is better by at least 3 WER points **and** clean normalized WER is within +0.5, by paired bootstrap on per-clip edits. No validation looks.
- **F2 medium LoRA pilot**, only if B1 says continue, the Phase A runner path works, and time allows: re-download PhoWhisper-medium (about 3 GB, pinned revision `55a7e3eb...`), LoRA rank 32-64, lr 2e-4, bf16 base, 1 epoch on about 30% of the clips, batch 4 x accum 8. Continue only if it beats small-run1 by at least 1.0 normalized WER on hold-out and shifted average, ASR time is measured at beam 5 (medium is slower), and the total stays under 5.9B (expected 5.42B).

## Phase G: final retrain and release verification (mandatory, about 4 h; start no later than 11-13) -> STOP G

1. `train_fixed.py` on the 1,210 samples plus the 100 hold-out samples (`--allow-holdout`, validation and 35 reserved excluded, guard first; recipe = run1 unless F produced a winner).
2. Merge, fp16 safetensors, `model_manifest.json` inside the new folder.
3. Tests: all existing plus new; failures reported separately from untouched code.
4. **Validation look 2 of 3**: beam 5, raw/normalized WER, critical-token error, slots, bootstrap intervals; compare with 13.20% and with small-run1.
5. End to end: Ollama `qwen3.5:4b`, 200 cases, vs 28.51 (paired bootstrap, interpreted against the Phase B1 noise floor). **A model that lowers the score is not accepted; small-run1 stays.**
6. Determinism: same 30 clips twice, diff transcripts; ASR mean/max time; parameter sum.
7. Wire the final model into the runner and the Docker draft (Phase A mechanism) and list what still does not work. **STOP G.**

## Schedule and GPU budget

| Day | Work | GPU |
|---|---|---|
| Nov 9 | S, 0, A (code, tests, parity, 4a), start the pinned download | about 2 h |
| Nov 10 | 4b, Docker draft, B1-B3, STOP B, C | about 6 h |
| Nov 11 | D overnight, E code | about 2 h |
| Nov 12 | E results, STOP E, F only if gated | 0-2 h |
| Nov 13 | G | about 4 h |
| Nov 14 | Docker dry run on the final model, regression | about 1 h |
| Nov 15 | Freeze; upload 1 as a dry run (by you) | - |
| Nov 16 | Buffer; upload 2 only for a fix; none in the last hour | - |

## Risks

- **Pinned backend speed and fit on a 3060** (NF4 4B plus the ASR subprocess) is unmeasured; if p95 exceeds 28 s the release path needs a decision before 11-13.
- **Docker with GPU on this Windows machine** may not work (WSL2 GPU passthrough); the draft would then be untested.
- **Hold-out noise** (interval about +/-2) limits C and F decisions; I use ties and paired bootstraps.
- **Ollama nondeterminism** is measured in B1; every later paired difference is read against it.
- **Fold models see 2/3 of the data**: cross-fitted errors are somewhat worse than the final model's.
- **Schedule**: STOPs answered slowly are the real bottleneck; G cannot start after 11-13.

## Verification

- `python -B -m unittest discover -s tests` after each phase (now 317 tests); new tests for the manifest check, runner flags, patching, folds, numbers and names.
- Guard: each training manifest passes `split_guard`; a crafted manifest with one validation id or a renamed copy of a validation wav fails.
- Parity (A3), `--validate` of both public submissions, the 20-sample Docker equality (if available), the 30-clip determinism diff (G).
- `validation_looks.json` shows at most 3; `git status` shown at every STOP, new files only apart from the flag-guarded edits listed above.
