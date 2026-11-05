# Training-history ASR workstream

## Ownership

This workstream owns `codes/zaic_asr/` (library) and `codes/asr_tools/` (export tools), history transcript artifacts under
`asr_output/`, ASR reports, and its tests. The other teammate can independently
own predicted-call scoring and the agent loop under `codes/evaluation/` and a
future `codes/agent/`. Coordinate shared GPU time and changes to this output
contract. Neither side should modify organizer files.

## Steps and decisions

1. Run `python -m codes.asr_tools.history --dry-run --report-dir reports/history-preflight`.
   Verify training-history count and audio coverage. The v3.2.0 kit expects
   3,491 clips. No model dependencies are needed for this step.
2. Run a 20-clip smoke test into separate files, using the README command.
   Decide device and batch size based on GPU memory. Baseline: PhoWhisper-small,
   Vietnamese language, greedy decoding, seed 0, batch size 8.
3. Run the complete history job. Reuse the exact configuration to resume; a
   changed model/revision/device/batch size needs a new output file. Cache model
   weights before running with `--offline`.
4. Inspect coverage and corpus WER. Review CSV candidates against gold text
   and audio. Categorize actual lost names, wrong amounts, wrong dates/times,
   negation/correction errors, formatting differences, and other mistakes.
   Automated flags are only a way to select review examples.
5. Hand off the transcript file, its metadata, summary, and manually reviewed
   findings. Preserve raw ASR output; downstream normalization is separate.

## Output contract

One JSONL row per user turn, keyed by `(id, turn_index)`; `kind` is `u` followed
by that same zero-based index in the complete history list. Paths are relative
to `data/` and do not encode the original machine's absolute paths.

Fields: `id`, `kind`, `turn_index`, `path`, `text`, `ref`, `audio_sha256`.
`ref` is training gold used only for scoring. Inference must consume `text`,
never `ref`. The ASR model is given only WAV paths, not labels or tool calls.

Metadata records the dataset checksum, model/revision, language, device, batch
size, seed, decoding, and installed package versions. The transcript file and
metadata must travel together for safe resume.

## Completion criteria

- Every expected history turn appears exactly once with a nonempty transcript.
- Existing final-request transcript artifacts remain unchanged.
- Corpus WER uses total edits divided by total reference words.
- A per-clip report and a bounded manual-review queue exist.
- Resume skips completed audio, detects changed audio/configuration, and does
  not load a model for coverage checks or report regeneration.
- Gold replay and unit tests still pass after repository reorganization.

No public/private-test labels are created by this training-only script.

## Completed baseline — November 2, 2026

- All 3,491 training-history clips transcribed; no missing/empty outputs.
- Corpus WER: 34.22%. Model revision and runtime versions recorded with output.
- 22 reference/transcript comparisons reviewed; 40 candidates queued.
- Checkpoint-only rerun verified all audio hashes without loading ASR.
- 28 unit tests passed; gold replay still passes all 1,545 training samples.
- Results: `reports/history-asr/quality_review.md` and `summary.json`.
- Transcript handoff: `asr_output/train_history.jsonl` and `train_history.meta.json`.

Agent-side loading uses only recognized text:

```python
import json
from pathlib import Path

history_text = {
    (row["id"], row["turn_index"]): row["text"]
    for row in map(json.loads, Path("asr_output/train_history.jsonl").read_text().splitlines())
}
```
