# ASR fine-tuning round 2 (PhoWhisper-small): implementation plan

## Context

Round 1 produced `small-run1` (LoRA r32, 3 epochs, lr 5e-4): validation WER 14.03% greedy / 13.20% beams 5, and an
end-to-end local score of 28.51 (pretrained small 16.96). Round 2 targets the slots that decide the state hash
(numbers, times, money, names), not only overall WER, in gated phases with a stop for approval after each one.
Today 2026-11-09, freeze 2026-11-15, hard deadline 2026-11-16 23:59 (UTC+7), max 2 uploads.

**Who does what.** I write all code, tests, launchers and reports. You run every GPU job (training, decoding) from a
launcher script; each launcher starts the job in the background with a log file and prints the status command. I run
only CPU-side work (unit tests, split guard, scoring/aggregation of files you produced). Nothing is committed.

**Decision made with you:** sweep selection uses a **train-pool dev fold**, not validation or holdout. Validation and
holdout are read only for the Phase 3 gate (one candidate) and the Phase 7 comparison, so 28.51 vs the new score stays an
unbiased test (this resolves the conflict between hard rule 1 and Phase 3's "stop by validation WER").

## What exists and is reused (checked)

| Item | Where / value |
|---|---|
| Environment | one `.venv`: Python 3.12.3, torch 2.7.1+cu128, transformers 4.57.1, peft 0.21.2, accelerate 1.15.0. ASR worker uses the same transformers 4.57.1 |
| GPU | RTX 3060 12 GB (about 1.9 GB used by the desktop) |
| Round 1 code | `training_code/asr_finetune/{prepare_data,train_lora,eval_wer,error_breakdown,download_model}.py`, `run_small.ps1` (not edited; imported where useful: `Clips`, `Collator`, `augment_audio`, `snapshot_dir`) |
| Run folders (never touched) | `.runtime/asr-finetune/{small-run1,small-aug,small-full-aug,data}`; run1 3 epochs = 1,907 s (about 10.6 min/epoch on 3,884 clips); full-aug 5 epochs = 2,597 s |
| Manifests | `.runtime/asr-finetune/data/{train,holdout,validation}.jsonl`: 3,884 / 361 / 651 clips; rows `{id, kind, turn_index, audio (absolute), text}`; holdout = 100 pool samples, seed 0 |
| Splits | `splits/{train_ids,val_ids,development_ids}.json` = 1,310 / 200 / 35 ids (pool excludes validation and reserved dev). Dev ids reserve whole audio-connected groups (`codes/evaluation/splits.py`) |
| Gold fields | `data/train/train.jsonl`: `context{current_time,timezone,location,user_profile,installed_apps}`, `history[]` (user turns with `audio_text`; assistant turns with `text`, `tool_calls`, `tool_results`), `label{tool_calls,tool_results,final_state}` (never opened: `state.json`) |
| Metric base | `codes/asr_tools/metrics.py` (`normalize`, `_edits`); `error_breakdown.align` has the edit-distance backtrace |
| Param budget now | small-run1 merged = 241,734,912 parameters (safetensors header); + Qwen3.5-4B 4,659,865,088 = **4.902B** (< 6B). Medium 763,857,920 -> 5.42B |
| Audio tooling | scipy present; ffmpeg exists but I avoid it (use numpy/scipy so results are deterministic and have no external binary) |

## New files only (no existing file edited, except one doc link)

```
training_code/asr_round2/
  common.py            paths, hash cache, run_meta.json writer (versions, GPU, config, seed, wall time)
  split_guard.py       ID + audio-sha256 disjointness check; CLI and importable; called first by every training script
  build_v2.py          Phase 2 data builder
  train_v2.py          Phase 3 trainer (imports Clips/Collator from round 1)
  merge_adapter.py     adapter checkpoint -> standalone fp16 folder
  average_weights.py   checkpoint averaging and base<->tuned interpolation
  decode_manifest.py   per-clip hypotheses (1-best via the ASR library, n-best via model.generate), resumable
  shift_audio.py       seeded shifted copies (noise 15/10 dB, reverb, speed +-10%, mu-law 8 kHz) + a mixed set
  score_hyp.py         metrics tables, per-sample WER, worst IDs, baseline reproduction
  compare.py           aggregates candidates into one table for the phase report
  prompting.py         Phase 4 prompt builder, collator, standalone eval
  run_phase1.ps1 ... run_phase7.ps1   launchers: -Stage <name>, background + log under reports/asr/logs/
codes/asr_tools/asr_metrics.py        shared metrics module (importable from tests)
tests/test_asr_metrics.py             >= 50 tests
tests/test_asr_round2_guard.py        guard tests (overlap by ID and by hash, public_test path rejected)
tests/test_asr_round2_tools.py        shift determinism, fold assignment, label builder, weight interpolation
plans/asr/ASR_ROUND2_PLAN.md          this plan (CLAUDE.md rule); plus one link line in plans/README.md
reports/asr/phase-N.md                one page per phase
```

Outputs live in new folders under `.runtime/asr-finetune/round2/` (runs, shifted audio, hash cache, data). Existing
runs are never overwritten or deleted.

## Shared building blocks (built in Phase 0/1, used everywhere)

1. **`split_guard.py`.** Inputs: the training manifest(s). Forbidden sets: validation (`val_ids.json`), holdout
   (`holdout.jsonl`), reserved/development (`development_ids.json`, whole audio-connected groups), any path outside
   `data/train` (so public_test audio can never enter). Asserts zero overlap by sample ID **and** by sha256 of every audio
   file (hashes cached in `round2/audio_sha_cache.json` keyed by path+size+mtime). Raises `SystemExit` with the offending
   ids. `train_v2.py` calls it before building a trainer; a `--allow-holdout` flag exists only for Phase 7.
2. **`asr_metrics.py`.** NFC/lowercase/punctuation stripping (same as `metrics.normalize`); spoken-number
   normalizer in both directions (digits <-> Vietnamese words) over quantities, times, degrees, money and `k`/`nghìn`;
   comparison canonicalization so inconsistent gold stops counting as error (`mốt->một`, `tư->bốn`, `lăm->năm`,
   `lẻ->linh`, `ngàn->nghìn`). Metrics: raw WER, normalized WER, CER, critical-token error rate (number words, `rưỡi`,
   `kém`, `giờ`, `phút`, weekdays, `nghìn/ngàn/triệu/tỷ/đồng`) from the edit-distance alignment, slot recoverability.
   **Slot recoverability** is defined on two sources, because derived arguments (ISO times, ids such as `c_08`) never
   appear in the transcript: (a) string arguments of the gold tool calls that occur verbatim (normalized) in the gold
   request transcript (names, queries, message content): recoverable if the same token sequence occurs in the ASR text
   (exact, plus the scorer's token-F1 > 0.6 variant); (b) numeric/time spans extracted from the gold transcript: recoverable
   if the same canonical span occurs in the ASR text. History clips get token metrics only (no gold calls for them).
   Ambiguous digit tokens (3+ digits, letters+digits such as `VTV1`, `Sài Gòn 168`) are never guessed; they are left as
   written and listed.
3. **`decode_manifest.py`.** `--model`, `--manifest`, `--beams 5`, `--nbest N`, `--output hyp.jsonl`; batches like the live
   path (one batch per sample, `min(n_clips, 8)`); appends one row per clip as it goes, so a rerun resumes. 1-best goes
   through the ASR library with the same `_generate_kwargs` patch as `eval_wer.py` (parity with round 1); n-best uses
   `model.generate(num_beams=5, num_return_sequences=5)` directly, with a check that its top-1 matches the pipeline top-1.
4. **`shift_audio.py`.** Per clip and condition, a RNG seeded from (clip sha256, condition): white noise at 15 dB and
   10 dB SNR, reverb (seeded exponentially decaying noise impulse response, no external data), speed 0.9 and 1.1, phone
   codec (band-limit to 8 kHz sampling + mu-law quantization, scipy only). Writes new wavs and manifests; originals untouched.
   Also writes a **mixed** set (each clip gets one condition by seeded hash) used for per-candidate selection, to keep the
   cost of "shifted" evaluation equal to one pass.
5. **`run_meta.json`** in every run folder: package versions, GPU, full config, seed, wall time, git-free provenance hashes.

## Phases

**Phase 0 – discovery (read-only; mostly done above).** Report: script paths, versions, GPU and free VRAM, epoch times
(10.6 min/epoch for 3,884 clips; sweep on 80% about 8.5 min), how the guard works, plus the git status. I also write
`plans/asr/ASR_ROUND2_PLAN.md` and the `plans/README.md` link line. **STOP 0.**

**Phase 1 – diagnostics (no training).**
- Write `asr_metrics.py` with >= 50 tests, including `8 giờ kém 15`, `42 phố Huế`, `26 độ`, `500k`, `một triệu rưỡi`,
  `21 -> hai mươi mốt`, round trips for 0-9999 and times, and canonicalization pairs.
- You run: re-decode holdout and validation with `small-run1/merged`, beams 5, to per-clip files; reproduce 11.91% and
  13.20% once as the sanity check (a mismatch stops the phase). Then `shift_audio` builds the shifted holdout (per condition
  and mixed) and you decode it; then n-best (5 return sequences) on holdout and validation.
- I produce `reports/asr/phase1.md`: raw / normalized WER, CER, critical-token error, slot recoverability for each set;
  per-sample WER table with the worst ids (train_1687 and train_0787 expected); shifted-holdout degradation per condition;
  n-best oracle WER and oracle slot recoverability.
- **Extra check I am adding (cheap, decides Phase 4 early):** *prompt coverage upper bound*: for each request clip, the
  share of gold name/number slot tokens that appear anywhere in the allowed prompt sources (user profile, history
  assistant text, history tool results). Contacts live only in `state.json` (forbidden), so requests without history may
  have almost no usable names; if coverage is small, Phase 4 is likely not worth its cost.
- GPU: about 7 min per full validation decode, about 25 min for the six shifted conditions, about 15 min for n-best.
**STOP 1.**

**Phase 2 – label and data builder v2.**
- `build_v2.py` reads the existing train manifest (1,210 pool samples, 3,884 clips) plus the original records, and writes
  `train_asr_v2.jsonl`: `text_orig` (unchanged), `text` (one consistent spoken form from the normalizer), `kind`,
  `turn_index`, `seconds`, `fold`. **Folds**: 5 folds assigned by sha256 of the smallest id in each audio-connected group
  (a plain per-id hash would put clips that share audio into different folds). **Fold 0 is the dev fold** used for the
  sweep; folds 1-4 train it. Also writes `holdout_asr_v2.jsonl` (for Phase 7 only, guarded).
- Stats printed and saved: clips, hours, request vs history counts, per-fold sizes, count of changed labels, and a label
  audit file listing every digit-containing label with its spoken form and the ambiguous tokens left unchanged.
- **Catch found while planning:** `small-run1` was trained on all 1,210 samples, which includes the dev fold, so it cannot be
  scored on the dev fold. The sweep therefore adds **R0 = the run1 recipe with original labels trained on folds 1-4** as the
  fair comparator for the dev fold.
**STOP 2.**

**Phase 3 – recipe sweep (all on folds 1-4; dev = fold 0 and its mixed shifted copy).** `train_v2.py`: new flags
`--text-field text|text_orig`, `--exclude-fold 0`, `--oversample-request 2`, `--spec-augment` (config flags only, no
waveform augmentation), `--lr`, `--epochs`, `--max-minutes` (time-box), `--resume`; checkpoints every epoch; guard first;
seed 0; `run_meta.json`. Epoch choice is by dev eval loss per epoch, then by decoding the chosen epoch(s) on the dev fold.
- R0 original labels (comparator), R1 v2 labels (label control), R2 = R1 + request clips 2x, R3 = best of R1/R2 +
  SpecAugment, R4-R6 = lr 5e-6 / 1e-5 / 2e-5 on the best of R1-R3. Greedy choice order, not a full grid.
- `average_weights.py`: average the last checkpoints, and interpolate base and tuned weights at alpha 0.5 / 0.65 / 0.8 / 1.0.
- Each candidate: dev fold (normalized WER, critical-token error, slot recoverability) and mixed shifted dev, beams 5.
  Choose by dev first, then shifted average; differences under 0.5 WER count as noise, prefer the simpler candidate.
- **Gate (one read of validation):** the winner (trained on 80% of the pool, so conservative) must beat `small-run1` on
  validation by >= 0.5 normalized WER or 10% relative on critical-token error. Otherwise skip to Phase 7 with the run1 recipe.
- Cost estimate (to be measured on the first run): 7 trainings about 26 min each plus about 12 candidate evaluations at
  about 18 min = about 6.5 GPU hours. Each run capped by `--max-minutes`; ask before exceeding.
**STOP 3** with the comparison table.

**Phase 4 – prompt-conditioned prototype (only if the Phase 1 coverage check supports it).** `prompting.py`
(standalone, nothing in `prepare_asr.py`/`asr_worker.py` changes): builds prompts from allowed inputs only (profile name
and addresses, names from history turns and tool results, installed app/tool names if the catalog has Vietnamese display
names; to verify), fixed order, about 200 token cap, distractor names from other samples, prompt dropped on 30% of
examples. Format check in transformers 4.57.1 (`processor.get_prompt_ids`, `<|startofprev|>`): a test shows generation with
and without `prompt_ids`, and the collator masks every prompt token out of the loss. Evaluate no prompt, correct prompt and
wrong prompt on the dev fold; report name-slot errors separately. A batch shares one prompt in `generate`, and the worker
already batches one sample at a time, so per-sample prompts fit; the report states the exact interface change (context
passed through `audio_jobs.json`, `--asr-prompt` flag, provenance record) and that the worker's transformers 4.57.1 supports it.
Gate: correct prompt lowers critical-token error and does not hurt no-prompt or wrong-prompt by more than 0.3 WER.
**STOP 4.**

**Phase 5 (optional) – PhoWhisper-medium LoRA pilot.** Only if Phase 3/4 show headroom: rank 32-64, 1 epoch on about 30% of
the data; go on only if it beats small by >= 1 normalized WER on dev and shifted dev and the budgets hold. Report parameter
sums: small + LLM 4.902B vs medium + LLM about 5.42B. Needs medium weights re-downloaded (about 3 GB; they were deleted).
**STOP 5.**

**Phase 6 (optional) – cross-validated ASR transcripts.** Three fold models with the frozen recipe, decode each held-out
fold, store transcripts with provenance hashes for the agent's examples. Stop if it exceeds one GPU day (estimate: 3
trainings about 26 min + decoding 3,884 clips about 25 min = about 2.5 h). **STOP 6.**

**Phase 7 – final retrain and verification.**
1. Retrain the chosen recipe on the pool plus the 361 holdout clips (`--allow-holdout`; validation and reserved stay out).
2. Merge to a standalone folder; `model_manifest.json` with parameter count (safetensors header), sha256 of every file,
   config, seeds, versions.
3. Tests: the 14 recognition tests, the new metrics/guard/tools tests, then the full suite; failures reported separately from
   anything not touched.
4. You run the pipeline: `prepare_asr --asr-model-dir <final> --asr-beams 5` on the frozen 200 cases, then the Ollama
   `qwen3.5:4b` benchmark and report (same commands as the 28.51 run). I compare with a paired per-case bootstrap (95%
   interval). A final model that lowers the score is not accepted.
5. Determinism: same 30 clips twice, diff transcripts; ASR mean/max time (limit mean <= 3 s, max <= 8 s; current 2.2 / 7.3
   s, so max has little headroom); parameter-budget sum.
6. List exactly what Docker and the public `infer` runner need (not implemented): `infer.py` flags for model dir and beams,
   packaging the merged folder offline, `asr_worker` provenance, hash verification of the folder inside the image, and the
   missing Dockerfile/predict entry points.
**STOP 7**, final report.

## Risks and things you should know

- **Label style shift.** Converting digits to one spoken form changes what the agent sees (its five demonstrations use human
  gold text with mixed digits and words). Phase 7 measures this end to end; R0 vs R1 isolates the label effect on ASR.
- **Prompt conditioning may have little to work with**: contacts are not in the allowed inputs. Phase 1 measures the ceiling first.
- **Timing headroom**: ASR max is already 7.3 s against the 8 s working limit; nothing that slows decoding (more beams,
  n-best, ensembles) ships without your approval. N-best is diagnostic only.
- **Schedule**: 6 days to the freeze. Rough GPU plan: Phase 1 about 1 h, Phase 3 about 6.5 h, Phase 4 about 3 h, Phase 7
  about 1.5 h; stops answered quickly are the real bottleneck. Docker is still unbuilt and needs its own day before 11-16.
- Hard rule 4/6 hold: no edits to `recognition.py`, the ASR library or the scorer; no existing script edited (hence the new
  folder); tuned models load through `--asr-model-dir`. The only touched existing file is the one-line link in
  `plans/README.md` that CLAUDE.md requires.

## Verification

- `python -B -m unittest discover -s tests` (existing 221+ tests plus the new ones) after each phase's code lands.
- Guard: a crafted manifest containing one validation id, and another with a renamed copy of a validation wav, both fail.
- Baseline reproduction in Phase 1 (11.91% holdout, 13.20% validation within rounding) before any new number is trusted.
- Determinism check and paired bootstrap in Phase 7; `git status` shown at every stop (new files only).
