# Raw-audio inference runner — November 5, 2026

## Implementation

`codes.agent.infer` connects raw audio, sanitized requests, the local model,
one organizer tool environment per sample, and actual-call/state-hash export.
It supports `train` and `public_test`, with no reference-text fallback or gold
scoring in inference. The current defaults are Qwen3.5, grounded messages,
constrained JSON, a 28-second agent budget, guards off and demonstrations off.
The smoke commands below explicitly enable the previously tested guard/example
candidate. Model choice and prompt quality remain provisional.

The tested ASR environment uses Transformers 4.57.1; the agent uses 5.22.1.
An isolated ASR subprocess runs all selected samples, exits, and releases its
GPU memory before the parent loads the agent. This preserves existing ASR code
and pins. It is a staged offline batch runner, not an interactive service or a
Docker/harness release. Containerizing these environments remains future work.

`audio_inputs.py` builds manifests containing only IDs and WAV references/hashes,
preserving original history positions. Paths must remain beneath the split's
`audio/` directory; traversal, non-WAV paths and escaping symlinks are rejected.
The worker validates hashes before recognition and uses pinned PhoWhisper-small
revision `a86b604c346caf7148c37512eafe783a16420adb`, Vietnamese, seed 0,
greedy decoding and explicit device/batch size. No persistent transcript cache
is loaded. Existing ASR adapter code is reused without modification.

Only recognized strings enter `build_request`; supplied assistant observations
remain history. Audio coverage, original indices and hashes must match exactly.
Empty/missing recognition stops before sample environments are created. The
agent checks initial token budgets before execution and every generation remains
bounded by the existing context limit. The static training-example artifact is
optional, and public inference does not require training files or replay hashes.

Each invocation is a fresh trial with a new output directory. There is no resume
or automatic retry. Per-sample checkpoints retain actual logs, state hash,
controller trace, generation diagnostics and timing. A failed controller with a
trustworthy snapshot remains exportable and visibly failed; a missing snapshot
blocks final export. No history actions are replayed and failed executed calls
are not removed. Failures leave `failure.json` and any completed checkpoints.

All train runs and all filtered runs produce `preview.jsonl`. Only an unfiltered
full public run can produce `submission.jsonl`, after validating exact input-ID
coverage. Even `--limit 634` is a preview because it is explicitly filtered.
Complete export requires the production backend. Structure and coverage do not
establish accuracy or organizer acceptance.

## Commands

Use the cached models and GPU environment from `codes/agent/README.md`. Run from
the repository root. The ASR interpreter is explicit to preserve its environment.

```bash
# One train sample with user history, from raw WAVs.
.runtime/agent-venv/bin/python -B -m codes.agent.infer \
  --split train --ids train_0063 --asr-python .runtime/asr-venv/bin/python \
  --guard-mode enforce --demonstrations configs/agent_demonstrations_v1.json \
  --seconds 28 --output-dir reports/agent-audio-smoke/train-0063

# One public sample with user history; preview only.
.runtime/agent-venv/bin/python -B -m codes.agent.infer \
  --split public_test --ids public_0009 --asr-python .runtime/asr-venv/bin/python \
  --guard-mode enforce --demonstrations configs/agent_demonstrations_v1.json \
  --seconds 28 --output-dir reports/agent-audio-smoke/public-0009

# Full public batch, with exact coverage required for submission.jsonl.
.runtime/agent-venv/bin/python -B -m codes.agent.infer \
  --split public_test --asr-python .runtime/asr-venv/bin/python \
  --guard-mode enforce --demonstrations configs/agent_demonstrations_v1.json \
  --seconds 28 --output-dir reports/agent-public-draft-v1
```

Fresh output paths are mandatory. A full public batch is substantially longer
than the smoke tests. Removing `--demonstrations` retains the instructions-only
candidate. Do not evaluate training-example source IDs with the examples enabled.

## Artifacts and timing

- `manifest.json`: input/catalog/code hashes, selected IDs, audio source policy,
  ASR/agent configurations and versions, recognized-text hash and initial tokens.
- `audio_jobs.json`: exact selected audio paths, original indices and SHA-256s.
- `asr/manifest.json`, `asr/recognized.jsonl`, `asr_worker.log`: isolated ASR
  provenance, actual recognized strings, timings and initialization diagnostics.
- `checkpoint.jsonl`: each agent result and generation/timing/memory diagnostics.
- `preview.jsonl` / `submission.jsonl` and associated traces: actual exports.
- `summary.json`: coverage, failure/termination counts, processing and wall time.

ASR time includes WAV decoding/resampling and recognition. Agent time includes
the controller, generation, tool calls and session snapshot. Their sum excludes
startup, stage queueing, request preparation, hashing and final export. ASR and
agent stages run separately, so the sum is processing time, not interactive
request-to-response latency. Actual wall time including startup and final export
is also recorded. GPU memory is measured separately for the two processes.
The 28-second agent budget does not reserve time for ASR. Stalled GPU kernels
remain cooperatively timed, not hard-interrupted. No competition timing claim
follows from this smoke path.

## Validation and remaining work

All **105 repository tests pass**, including 12 new tests for audio path/hash
validation, original history indices, no-reference handoff, complete recognition,
split/selection checks, isolated worker output, full/filtered public export,
public inference without training files, ASR failure, and missing snapshots
being checkpointed without retries or a final artifact.

Two real Qwen3.5 smoke trials completed offline with enforced guards and the
fixed demonstrations, each using the current request and one historical WAV:

| Sample | ASR | Agent | Processing sum | Wall including startup | Actual calls |
|---|---:|---:|---:|---:|---:|
| `train_0063` | 2.69s | 12.46s | 15.16s | 347.78s | 1 |
| `public_0009` | 3.62s | 11.71s | 15.34s | 281.44s | 1 |

Both terminate with `finish`, have valid snapshots and export only a preview.
These are integration results, not task-success measurements. The train sample
has recognition errors and sends an incorrect SMS body, so its successful
pipeline execution must not be described as a correct task. Public-test accuracy
cannot be inferred from the existence of its tool call or final hash.

Peak allocated GPU memory is 0.62 GiB during ASR and 4.11/4.08 GiB during the
agent stages. The processes run sequentially, so these peaks are not summed.
ASR startup alone is approximately 117.48s train and 85.57s public; complete
agent initialization/warmup is 209.97s and 175.98s. The wall measurements include
these substantial cold-start costs. Cache/machine conditions differ by trial.
The known ASR chunking warning and agent reference-convolution fallback remain
visible in logs, as in the earlier tested environments.

Verification checked all four recognized clips against their selected WAV
hashes, original positions and job manifests; input/output coverage; checkpoint
and exported trace agreement; actual-call event agreement; model revisions and
the separate Transformers versions; unchanged current agent source hashes; and
all generated action/token budgets. No additional tool environments were
created for verification. Artifacts are under ignored
`reports/agent-audio-smoke/{train-0063,public-0009}` with a comparison summary.

An additional model-free preflight verified all **634 public inputs and 1,933
audio paths/hashes** without creating tool sessions. It establishes audio-file
coverage, not recognition coverage or a complete prediction artifact. Its report
is `reports/agent-audio-smoke/public-audio-preflight.json`.

## Next step and gates

The full public draft batch has now completed using the command above.
`reports/agent-public-draft-v1/submission.jsonl` contains all 634 IDs and passes
coverage, actual-call/checkpoint/trace, provenance and output-structure checks.
It retains 63 deadline-limited and 3 call-limit samples. See
`PUBLIC_DRAFT_RESULTS.md` for the checksum, diagnostics and timing results.

Then package the separate ASR/agent environments and cached pinned models for
offline execution. Confirm the official harness interface and startup handling,
reserve recognition time within the complete per-sample budget, and measure on
the target GPU before claiming timing compliance. This staged batch design is
not a tested interactive/harness adapter.

Official-style held-out accuracy, clean Docker, and submission timing validation
remain open. The ASR/evaluation teammate can
continue scoring and recognition analysis independently; existing ASR modules
and pins were unchanged. The earlier development accuracy/latency results remain
in `AGENT_DEMONSTRATION_RESULTS.md`.
