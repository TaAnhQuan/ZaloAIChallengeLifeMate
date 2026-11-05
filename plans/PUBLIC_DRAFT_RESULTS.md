# First complete public draft — November 5, 2026

The full raw-audio public run completed and produced
`reports/agent-public-draft-v1/submission.jsonl` with **634 unique input IDs**.
This is a structurally verified prediction draft, not a measured accuracy result
or a completed Docker/harness release. No code or model settings changed during
the run. Public-test labels and direct environment-state files were not used.

## Configuration and artifacts

Use the full-batch command in `AGENT_AUDIO_RESULTS.md`: Qwen3.5-4B at revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, NF4/BF16, greedy decoding,
grounded messages, constrained JSON, enforced observation guards and the five
fixed training demonstrations. Limits are 28 seconds for the agent, 8 calls,
12 attempts, 256 output tokens/action and 16,384 total context tokens.

The isolated PhoWhisper-small worker uses pinned revision
`a86b604c346caf7148c37512eafe783a16420adb`, FP16, Vietnamese and batch size 8.
ASR uses Transformers 4.57.1; the agent uses 5.22.1. Both stages use the local
RTX 5060 Laptop GPU sequentially with cached weights and networking disabled.
All **1,933 WAVs** were transcribed freshly: 634 current requests and 1,299
historical user clips. No transcript cache or reference-text fallback was used.

The run directory contains the submission, full traces, incremental checkpoints,
recognition output, audio jobs, manifests, summary and verification reports.
The final SHA-256 is:

```text
abacb5561fa1d275de0a09b566140bc071a2b133e974fe9952d996a63f54099b
```

`submission.jsonl` is 187,817 bytes. `submission.sha256` records the checksum;
`validation.json` records final checks and diagnostics. Generated artifacts remain
ignored by Git. The existing 105-test suite passed before this run; source hashes
still match the files used for inference.

Reproduce the verification from the repository root without loading models:

```bash
python3 reports/agent-public-draft-v1/verify.py
```

## Execution results

| Termination | Samples |
|---|---:|
| Finish | 538 |
| Clarification | 30 |
| Agent deadline | 63 |
| Eight-call limit | 3 |
| Total | 634 |

There are **1,142 executed calls**, with 148 samples making no calls. Controller
completion is 568/634; it does not establish task correctness. The 66 limited
samples retain their actual executed calls and final session hashes. There were
no missing snapshots, execution exceptions or token-cap failures, and no sample
was retried or reset within this trial.

Tool results include 29 business/operation failures, retained in the actual logs.
The guard blocks 54 unobserved-reference proposals and one stalled failed-write
retry. These are proposal counts, not numbers of corrected or successful tasks.

One duplicate-key parse error occurs in `public_0626`; the controller repairs it
and finishes that sample. Another 58 generations end with unfinished
JSON when the deadline interrupts decoding; the controller stops before parsing
or executing these outputs. Verification accounts for those interruptions and
checks that every **executed** action was valid JSON, schema-approved,
guard-approved and permitted by that sample's installed tools. It does not
require discarded interrupted generations to be valid actions.

## Timing and memory

| Measurement | Result |
|---|---:|
| ASR median / maximum | 0.85s / 2.59s |
| Agent median / maximum | 10.35s / 31.19s |
| ASR + agent median | 11.16s |
| ASR + agent p95 | 29.53s |
| ASR + agent maximum | 32.92s |
| ASR + agent <=30s | 614/634 |
| ASR + agent >30s | 20/634 |
| ASR stage including initialization | 719.13s |
| Agent initialization/warmup/preflight | 180.41s |
| Entire run including startup/export | 8,709.42s (2h 25m 9s) |
| Peak allocated ASR / agent memory | 0.97 / 4.43 GiB |

Processing sums exclude startup, stage queueing, hashing/request preparation and
final export. ASR and agent operate in separate batch stages; the sums are not
interactive request-to-response latency. The 28-second agent budget does not
reserve recognition time, and cooperative GPU cancellation can overrun. Twenty
cases already exceed 30 seconds even under this processing-only measure.
This run therefore does **not** establish competition timing compliance or A30
performance. Maximum observed generated-prompt input length is 9,438 tokens.

## Verification and next step

Verification established exact dataset-ID coverage and ordering; strict output
shape and finite JSON; checkpoint/submission/trace agreement; actual-call event
agreement; snapshot SHA-256 formatting; current code, model, example, dataset,
catalog, job and recognition provenance; original history indices and complete
recognition coverage; executed-action validation; token budgets; and consistency
of timing/status aggregates. It created no additional tool environments and did
not replay calls or compare against unavailable public labels.

The coverage/export gate is complete. Obtain the first organizer score from this
artifact, then prioritize measured errors with the evaluation teammate. Keep the
30 development IDs and five example-source IDs outside future held-out scoring.
Before an offline model release, package and test both environments, confirm the
official harness/startup contract, and enforce a complete ASR-plus-agent timing
budget. Accuracy, timing and Docker release gates remain open.
