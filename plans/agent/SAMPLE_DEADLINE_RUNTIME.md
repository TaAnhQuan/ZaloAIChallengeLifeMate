# Sample deadline runtime and repeatability — November 6, 2026

Implemented on `agent/sample-deadline`, based on merged `main` (`f4bec75`).
ASR weights, decoding and library internals remain unchanged. This is an
**experimental runtime foundation, not a promoted accuracy improvement**.

## Implemented

- `codes/agent/predict.py`: preload ASR and LLM in separate persistent Python
  environments, then process each raw-audio sample on one clock beginning before
  environment creation and WAV reads. Supports mounted private-test discovery.
- `sample_runtime.py`: reserve snapshot/export time and pass the remaining
  absolute deadline into the existing controller. Defaults: 30s total, 2s reserve,
  at most 8s for ASR from sample start, agent at most 28s within the remaining cap.
- `process_rpc.py` / `model_service.py`: framed JSON over inherited OS pipes;
  no network needed. ToolEnv exists only in the coordinator. Workers receive
  sanitized model messages or audio jobs, never dataset labels or the environment.
- Bounded model response waits. A timed-out response stays associated with its
  original request ID and is discarded before another request is sent. No action
  retry, ToolEnv reset, environment clone or history replay. Waiting for prior
  unfinished work is charged to the next sample's clock.
- Retain actual call logs/state hashes after failures, including completed writes
  before a model stall. Missing snapshots block final export. Worker GPU work may
  finish late; physical GPU cancellation is not implemented. Organizer calls,
  snapshots, filesystem IO and CPU serialization remain synchronous and can overrun.
- Timed exports have `id`, `tool_calls`, `state_hash`, integer `time` milliseconds.
  Separate three-field predictions and traces preserve scorer compatibility.
  The earlier batch `infer.py` path and public v1 artifact remain unchanged.
- Pure saved-result comparison and a development-only repeated-prompt probe.

The [current official Docker guide](https://dl-challenge.zalo.ai/2026/lifemate_argfzdgert/Docker_Guide_ZAC2026_LifeMate.pdf)
preloads models before the per-sample loop, starts timing before audio reads,
and exports `time` in milliseconds. The guide's outer JSONL write is after the
sample timer. This runtime includes snapshot/JSON preparation in its timer;
checkpoints and outer file writes remain outside it. Actual Docker invocation,
notebook timing equivalence, CUDA image requirements and A30 validation are open.

## Verification

**218 tests run: 217 passed, one optional demo skipped.** Added tests cover real
subprocess stalls, partial frames, stale response IDs, no queued retries, actual
write preservation, invalid JSON, ASR failures, missing snapshots, private-test
input isolation, timed export fields, timing gates and repeated-input grouping.

Synthetic stalled-model comparison, three trials, 150ms controller budget and
350ms simulated stall after one successful write:

| Measurement | Direct blocking backend | Isolated response wait |
|---|---:|---:|
| Mean wall time | 350.584ms | 150.671ms |
| Actual snapshot preserved | 3/3 | 3/3 |

Response wait fell **57.02%**, with identical executed calls/state hashes. The
late second write was never executed, including after a fresh request. This is
failure containment, not GPU acceleration, agent accuracy or A30 performance.
Ignored evidence: `reports/deadline-fault-injection-v1/results.json`.

## Live development comparison

Both arms use the same new persistent-worker pipeline, models, source hashes,
30 frozen development IDs, recognized text, grounded prompt, constrained JSON,
enforced guards and five demonstrations. `legacy` gives the agent its independent
28s cap after ASR; `sample` deducts preparation/ASR from the shared allocation.
Both ASR/LLM models remained resident successfully on the RTX 5060 Laptop GPU.

| Metric | Legacy allocation | Shared sample allocation |
|---|---:|---:|
| Local approximate score /100 | 12.67 | 10.00 |
| Strict success | 3/30 | 3/30 |
| Within 30s | 30/30 | 30/30 |
| Median full sample time | 11.373s | 11.514s |
| p95 | 24.737s | 22.692s |
| Maximum | 26.116s | 27.378s |

No case hit the allocation cutoff: each arm had 27 normal finishes and three
clarifications. Recognition matched exactly. Five cases had different executed
call logs; one changed from sample score 0.8 to zero, accounting for the aggregate
2.67-point drop. Some first decisions diverged before observing any tool result.
This difference cannot be attributed solely to deadline allocation. The lower
p95 is not evidence of a quality-preserving speedup; the candidate is **not
promoted**, and no accuracy increase is claimed.

This development set oversamples selected behaviors and is not a population
estimate. Its results are distinct from the frozen 200-case validation baseline.
All 60 actual exports were scored without constructing or replaying environments.
Both runs stayed under 30s, so their observed timing-gated diagnostic equals their
local quality score; it is not an organizer score.

## Repeated-prompt investigation

Two reserved development cases with different first decisions were probed using
identical saved-recognition messages. Each prompt was generated three times in
each of two fresh worker boots, with co-resident ASR/LLM, pinned revisions, seed
zero, greedy decoding and ample generation time. **No ToolEnv was created and no
probe output is a submission prediction.**

For both cases, all three outputs within one boot matched. Across boots each
case produced **two different semantic actions**, despite identical message
hashes. Differences included numeric/time arguments, not just whitespace. This
establishes cross-process variation in the current runtime; the cause is not
established. Kernel selection/autotuning and quantized-weight loading are
investigation candidates, not proven explanations.

Prior quality measurements remain valid records of their individual runs. Fixed
seeds and greedy decoding have not established exact cross-process reproduction.
Do not rank small prompt/model changes from one run while this remains unresolved.

## Evidence and next milestone

Committed metadata: `configs/agent_deadline_development_v1.json` records the
non-promotion decision, measured metrics, source/artifact hashes and probe counts.
Ignored artifacts:

- `reports/deadline-development-v1/{legacy,sample,comparison}/`.
- `reports/deadline-fault-injection-v1/`.
- `reports/deadline-repeat-probe-v1/`.

Commands are in `codes/agent/README.md` and `codes/evaluation/README.md`.
The immutable public draft retains checksum
`abacb5561fa1d275de0a09b566140bc071a2b133e974fe9952d996a63f54099b`.
No public rerun, portal upload or Docker release was performed.

Next: instrument actual tokenized-input/loaded-weight fingerprints and kernel
configuration, isolate the cross-process variation, and establish a stable or
repeated-run baseline before selecting a deadline configuration or claiming an
accuracy gain. Then evaluate the chosen configuration on all 200 frozen cases
and target hardware. Prompt/clarification improvements follow that reliable
measurement foundation. Keep ASR model improvement with the other team member.

Follow-up: [backend audit and fixed-profile intervention](BACKEND_REPEATABILITY.md)
verified identical loaded weights/inputs and removed the observed logit/action
variation on a focused two-boot probe. The historical results above remain
unchanged; broader integration and target-hardware validation are still required.
