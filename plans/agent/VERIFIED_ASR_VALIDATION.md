# Verified validation recognition — November 5, 2026

The previous implementation, scoring tools and frozen partitions were committed
as `b0f629a` (`Implement LifeMate agent, public inference, and validation tooling`).
No push was made. The work below is a subsequent, separate infrastructure
milestone; it establishes inputs and reporting rather than claiming an agent
accuracy improvement.

## Completed

- `codes/agent/prepare_asr.py`: fresh, offline, sample-oriented recognition for a
  frozen ID manifest through the isolated ASR interpreter. No LLM or ToolEnv.
- `codes/agent/recognition.py`: full selection, dataset/catalog/source/WAV hashes,
  original history indices, exact recognition coverage, revision, settings,
  dependency-version consistency, output checksums and ready-status verification.
  Only recognized text reaches the existing sanitized request builder. No cache
  or reference fallback. Partial failures remain failed and are never resumed.
- `benchmark.py`: explicit `verified_asr` mode and `--recognition-run`, frozen
  split support, full handoff checks even for subset previews, separate historical
  `cached_asr` mode. It performs these checks before loading models/environments.
- `codes/evaluation/recognition.py`: separate train-only corpus WER report. It
  reads gold text only after recognition verification, never for inference.
- Full suite: **188 tests run, 187 passed, one optional demo test skipped**.
  New tests cover corrupted/missing/duplicate rows, provenance changes, original
  indices, empty text, extra references, stale inputs, worker failure, preview
  coverage and successful benchmark use without a legacy `scope` field.
- Follow-up `benchmark_report.py` extracts actual saved submissions, verifies
  trace/call agreement, scores and joins verified ASR/controller timing. Five
  added tests bring the combined suite to **193 run, 192 passed, one skipped**.
- `EXPERIMENT_WORKFLOW.md` records the requested automatic milestone commits
  with paired evidence for implemented accuracy/performance improvements.

## Real offline run

Artifact: `reports/validation-asr-v1/` (ignored generated files).

- Frozen selection: `splits/val_ids.json`, unchanged, **200 samples / 651 clips**.
- PhoWhisper-small revision `a86b604c346caf7148c37512eafe783a16420adb`;
  Transformers 4.57.1, CUDA fp16, seed 0, greedy one-beam decoding, cache disabled.
- Current request first, historical users at original indices;
  batch size `min(sample_clips, 8)`.
- All samples completed; the loader verified complete requests against current
  WAVs and source/settings hashes. Ready output was checked again by diagnostics.
- Recognized JSONL SHA256:
  `b87d7653bf5b35ebb994d8c034bacf7aff6680f65450d6cab0facb0f4d37f441`.
- Per-sample ASR median **0.970s**, max **4.021s**, sum **214.748s**; startup
  **106.576s**. This is local GPU recognition timing, excluding source hashing
  and preparation; it does not establish A30 end-to-end timing compliance.

Train-only diagnostics: `reports/validation-asr-v1-diagnostics/summary.json`.
Lowercase/NFC normalization removes punctuation and splits on whitespace.

| Audio | Clips | Word edits / reference words | Corpus WER |
|---|---:|---:|---:|
| Current request | 200 | 1,675 / 4,644 | 36.07% |
| Historical user | 451 | 1,622 / 4,805 | 33.76% |
| Combined | 651 | 3,297 / 9,449 | 34.89% |

Raw text differs from the historical final cache on **99/200 requests** and
from the old history cache on **1/451 clips**. File fingerprints and counts are
in `legacy_comparison.json` beside the diagnostics. Historical caches lack the
new provenance; these disagreements do not demonstrate accuracy improvement.
The weights/decoding remain the same. No recognizer internals were modified.

The public draft remains unchanged, SHA256
`abacb5561fa1d275de0a09b566140bc071a2b133e974fe9952d996a63f54099b`.
No new public trial or submission upload was performed.

## Paired baseline follow-up

The task below has subsequently completed on all 200 cases in both modes. See
`PAIRED_VALIDATION_BASELINE.md`: local scores 35.96 gold / 15.87 ASR, strict
successes 49/200 / 24/200. Complete sample timing is now next.

Run the fixed Qwen3.5 configuration on the **same frozen 200 IDs** in gold-text
and verified-ASR modes. Keep grounded protocol, constrained JSON, enforced guards,
five existing demonstrations and the same 28s agent cap in both. Commands are in
`codes/agent/README.md`. Score saved actual submissions with the local approximate
scorer and report strict success, state match, failure counts and ASR-plus-agent
timing. The validation analytical empty-call baseline is **7.5/100**.

Do not change prompts/examples from inspecting validation failures before both
baseline runs finish. This recognition report itself contains no agent accuracy
measurement; use the paired baseline report above. Later Qwen3/Qwen3.5 comparisons must share these inputs/settings;
the old development comparison cannot rank the current protocol.

The 28s cap excludes ASR and is not a full deadline guarantee. Follow the next
plan phase for a complete per-sample budget and safe snapshot-preserving timeout.
