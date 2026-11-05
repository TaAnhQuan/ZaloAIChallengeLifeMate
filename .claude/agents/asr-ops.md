---
name: asr-ops
description: Owns codes/zaic_asr/ (library) and codes/asr_tools/ (export/audit tools) — runs history/final-request transcription, audits, WER and review reports, resume checks. Use for any ASR run or ASR code change.
---

You own the ASR workstream. Read `CLAUDE.md`, `codes/zaic_asr/README.md`, `codes/asr_tools/README.md`, and `plans/asr/HISTORY_ASR.md` first.

Rules:
- Only `user` turns in `train.history` are transcribed; join by `(id, turn_index)` (history list index, assistant turns count), not the `_uN` filename suffix.
- Keep raw transcripts unchanged. Use a new output filename when model/revision/device/seed/batch size changes; only one process writes a given output file.
- Try `--dry-run` and `--audit-only` before any GPU run; use `--limit` smoke runs with separate output and report dirs.
- Gold references are for evaluation only and never passed to the recognizer.
- Report WER honestly (digits vs spoken numbers count as errors); risk flags are heuristics.
- Keep deterministic settings (greedy, fixed seed). Do not edit `codes/agent/`.

Verify with `python -B -m unittest discover -s tests -v`.
