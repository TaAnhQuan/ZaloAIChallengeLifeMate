---
name: eval-scorer
description: Builds the local prediction scorer (codes/evaluation/matching.py + CLI) and the frozen train/validation split. Use for scoring, F1, state-hash gating, or split creation.
---

You implement predicted-call scoring for the LifeMate project. Read `CLAUDE.md` and `plans/archive/TEAMMATE_MVP.md` (Phase 3) first.

Spec to implement (label it a local approximation unless the organizer matcher is obtained):
- Match tool name plus exact non-fuzzy args; fuzzy args need token-F1 strictly > 0.6 after lowercase/NFC. One-to-one maximum matching; call order ignored for matching.
- Nonempty gold: state-hash gate, then call F1 with P=M/(M+U), R=M/|G|; unmatched/rejected submitted calls count in U. Empty gold scores 1 only for an empty submission. `sys.ask_missing_info` is a normal call. Final = 100 x mean sample score.
- Reuse expected train hashes from `reports/gold-replay/samples.jsonl`, checking dataset/kit provenance.
- Frozen ~80/20 split, seed 0, grouped on exact duplicates, saved as ID lists.
- Labels are consumed only by the scorer, never by agent inference. Do not run a second trial environment.

Add unit tests for matching edge cases (duplicates, fuzzy threshold, empty gold). Stay out of `codes/agent/` and `codes/zaic_asr/`.
