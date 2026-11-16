# Round 2 decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-09 | Phase A agent LLM = both: Ollama `qwen3.5:4b` with `--dev-submission` first, then the pinned Qwen3.5-4B production run | User choice. The Ollama file gives a quick upload and calibrates the local scorer against the organizer score; the pinned run is the Docker/release candidate. `infer.py` writes `submission.jsonl` only for a production backend or Ollama + `--dev-submission` |
| 2026-11-09 | Training labels stay exactly as written; prompt-conditioned training dropped | Task statement. Some speakers read digits one by one ("hai sáu độ"), and Phase 1 showed a low prompt-coverage ceiling (14.9% of name slots) |
| 2026-11-09 | "New files only" is read as "new files, plus small flag-guarded additions to `infer.py`, `recognition.py`, `asr_worker.py`, `benchmark.py`" | Phase A requires runner flags and Phase B an experimental text mode. Production behavior without the flags stays unchanged and is tested |
| 2026-11-09 | The hold-out (and its shifted copies) is the selection set for Phases C and F; it is not trained on before Phase G | Phases C and F say so explicitly; rule 1 forbids training on it. Differences under 0.5 WER are ties |
| 2026-11-09 | The 5-variant cap on agent runs applies to variants competing for adoption; Phase B runs are diagnostic ablations | Phase B needs about 8 runs by design and selects nothing |
| 2026-11-09 | Offline name-candidate lists come from `ToolEnv.get_state()` on the train split, never from opening `state.json` | CLAUDE.md forbids opening `state.json`; `get_state()` is the allowed debug route |
| 2026-11-09 | `model_manifest.json` for small-run1 lives outside the model folder (`.runtime/asr-finetune/round2/model_manifests/small-run1.json`) | A new file inside `merged/` changes the folder fingerprint recorded by the 28.51 recognition run |
| 2026-11-09 | Validation-look counter starts at 0 of 3; earlier validation decodes are recorded as "prior, not counted" | Rule 2 starts counting from this plan. Prior: round-1 greedy, Phase-1 beam-5, the `prepare_asr` end-to-end decode, baseline models |
| 2026-11-09 | Phase D trains each fold for a fixed 3 epochs with no evaluation set | The run1 recipe chose its epoch with the hold-out (best was the last epoch); the hold-out cannot be used here |
| 2026-11-09 | Fresh verified recognition run for validation (spends validation look 2 of 3) instead of reusing the run behind the 28.51 score | After Phase A I added flags to `prepare_asr.py` and the `private_test` split to `audio_inputs.py`; `recognition.load_recognition` therefore refuses the older run (hand-off source hashes differ; its docstring says source changes require a fresh run, not relabeling). Bypassing that check is forbidden (rule 5). The ASR model, beams and audio are unchanged, and the parity run showed 651/651 identical transcripts. The five hand-off files are not edited any more, so this run stays valid for Phase B |
| 2026-11-09 | Gate B1 applied: gold ceiling 35.59 minus 28.51 = +7.08 (< 8), so skip Phase C (augmented-model check) and Phase F (conditional retraining incl. the medium pilot); do D, E, G | Plan rule: under 8 points means the ASR is nearly exhausted. Interval of the gap: +2.68 to +11.48, so a perfect ASR could still be worth up to about 11 points, but the point estimate decides. The patched runs P0..ALL still finish to show which category holds the gain |
| 2026-11-09 | Add opt-in `ZAC_SDPA_POLICY=auto` to the Transformers backend; default unchanged | The Windows PyTorch build has no flash kernels, so the forced FLASH-only policy crashes; the same crash could hit the grader GPU. Auto keeps flash when available |

## 2026-11-09 23:20 - Phase G decision (final retrain)
- final-run1 (pool + hold-out, run1 recipe, 798 steps): validation WER all clips 12.92% raw / 12.34% normalized (small-run1: 13.20% raw). Validation looks used: 3 of 3 (no more validation ASR decodes allowed).
- End to end (Ollama qwen3.5:4b, 200 cases): 27.65 vs 28.51; paired diff -0.86 (95% -4.15 to +2.27), 12 better / 10 worse / 178 tied. B1 showed repeat runs are identical, so this is a real but statistically insignificant difference.
- Rule "a model that lowers the score is not accepted" applied literally: **small-run1 stays the release model**. final-run1 is kept on disk with its manifest as the alternative.
- Determinism (30 samples, 107 clips, run twice): 107/107 identical; ASR mean 2.24 s, max 5.28 s per sample.

## 2026-11-09 23:45 - Ehint (agent-side number hints, flag `--number-hints`)
- Ollama qwen3.5:4b, small-run1 ASR, 200 validation cases: 29.89 vs 28.51, diff +1.38 (95% +0.05 to +3.12), 4 better / 1 worse / 195 tied; state matches 88 vs 83, strict 39 vs 38.
- Hint thresholds were tuned only on cross-fitted train transcripts; this is one adopted-candidate variant (agent variants used for adoption: 1 of 5).
- Decision: recommend enabling number hints in the release path; effect is small and the interval barely excludes zero, so the report states it as a modest gain. Pinned Qwen not tested with hints (speed).

## 2026-11-14 11:52 - Validation look 4 (provenance re-run in WSL)
- Task T0 (plans/agent/OPEN_WORK_DIVISION.md) needs the release baseline on this machine in WSL. The recognition check (`recognition._custom_model`) records the ASR model folder as an absolute path, so the Windows-made run cannot be loaded on Linux; verification is not bypassed.
- Decision (user, 2026-11-14): decode the 200 validation cases once more in WSL with the same model (small-run1 via the verified `saved_models/asr`) and beam 5. It is a provenance re-run, not a selection: nothing is tuned on it, and its transcripts are compared with the earlier runs (expected identical). Recorded as look 4 in `validation_looks.json`.
