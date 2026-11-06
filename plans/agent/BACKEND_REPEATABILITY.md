# Backend repeatability investigation — November 6, 2026

This follows the unpromoted [sample deadline experiment](SAMPLE_DEADLINE_RUNTIME.md).
The agent member owns this work; ASR training remains with the teammate.

## Audited control

Two fresh workers each generated the same two reserved development prompts three
times, with both ASR and LLM resident. Saved recognition was verified against WAV
hashes. No ToolEnv was created and outputs are not submission predictions.

Rendered prompts, complete tokenized inputs, model/generation settings and all
**1,667 loaded state entries** matched between boots. State hashing includes
packed NF4 weights and quantization scales/metadata. Its digest was
`9145df1bdecf1f529115e8cb073f3c7b13322481a393b2354ed55a88751f0212`.

Both prompts nevertheless had two distinct first-forward last-token logit
fingerprints. `train_1313` produced two semantic actions; `train_1621` happened
to keep one action in this audit, despite different logits. The preceding
unaudited probe had two actions for each prompt. These are separate measurements.

Four FLA kernel selections differed at otherwise identical tuning keys:

- L2 normalization: tile/warp choices.
- Chunk output: key/value tiles and warp count.
- Gated delta-rule KKT solve: warp count.
- Recompute W/U: pipeline stages.

The installed Triton 3.3.1 benchmarks candidates anew in each worker; FLA's
persistent cache is disabled. Fixed random seeds do not fix timing-selected
kernels. This establishes differing kernel choices; an intervention tests their
effect on output variation.

## Opt-in intervention

`backend_audit.py` records loaded tensor fingerprints, exact model inputs,
first-forward logits and kernel choices. Normal inference leaves detailed
instrumentation off. Hashing loaded state takes about five seconds at startup
here; audited generation timings include instrumentation overhead.

`kernel_profile.py` selects existing FLA/Triton candidate objects from an audited
first boot, preserving their hooks. Each profiled tuner receives one candidate,
so its choice no longer depends on a runtime benchmark. Input-dependent early
pruning still runs; unsupported geometry raises an error. A newly used,
unprofiled autotuner causes generation to fail before its action is returned.
No installed library is edited and no global decorator is replaced.

The six-kernel profile in `configs/kernel_profiles/qwen35-rtx5060-v1.json` uses
the first audited boot and first canonical key, without selection by task labels
or scores. It contains settings and fingerprints, with no transcripts,
predictions, sample IDs or application state. It is locked to loaded weights,
model revision/configuration, GPU and recorded library/math settings. Changing
hardware requires a separately verified profile. **This laptop profile is not
an A30 release configuration.**

Supply `--kernel-profile` explicitly with the worker, development probe or
`codes.agent.predict`. Default inference remains autotuned. An incompatible
profile fails startup instead of falling back to retuning.

## Focused intervention result

Across two fresh fixed-profile workers, each prompt produced **one identical
prefill logit fingerprint and one identical action across all six repetitions**.
All 12 generations passed, with identical weights, rendered prompts and tokens,
and no changed kernel choices. In the audited control, both prompts had two
logit variants; semantic action variants were two and one respectively. The
fixed-profile counts are one and one. This supports timing-selected FLA configs
as a cause of the observed variation on these prompts, rather than weight or
input differences. It does not prove every possible execution deterministic.

`configs/agent_backend_repeatability_v1.json` preserves the before/after analysis,
artifact/source hashes and limitations. This is a measured repeatability
improvement, with no agent accuracy improvement claim or default promotion.

## Evidence and validation gates

Ignored control artifacts: `reports/backend-audit-v1/` (summary, samples, analysis).
The fixed-profile probe uses `reports/backend-fixed-kernels-v1/`. Committed
experiment metadata records hashes and measured counts separately from the
inference profile. Full tests: **231 run, 230 passed, one optional demo skipped**.

After a successful focused probe, run all 30 development cases in fresh workers
to check geometry coverage, actions, quality and sample timing. Then establish
the fixed 200-case validation baseline and verify on the target A30. Two selected
prompts cannot establish universal determinism, accuracy or deadline compliance.
Keep public v1 immutable; do not rerun public inference to tune this profile.


## Full development integration

A separate fresh worker then processed all 30 frozen development cases from raw
WAVs, with unchanged ASR, actual ToolEnv calls, fixed kernels and the shared
sample clock. Detailed per-generation auditing was off. Recognition matched the
historical legacy run on every clip. No profile/geometry error occurred; observed
generation inputs reached 8,606 tokens.

| Measurement | Fixed-profile integration |
|---|---:|
| Local approximate score /100 | 12.67 |
| Strict successes | 3/30 |
| State matches | 9/30 |
| Within 30 seconds | 30/30 |
| Median complete sample time | 14.505s |
| p95 | 28.005s |
| Maximum | 28.007s |
| Model deadline cutoffs | 3 |

There were 24 normal finishes, three clarifications and three deadline cutoffs.
The coordinator retained actual snapshots/calls and discarded three late model
responses. These local observed timings are not an A30 guarantee or organizer
score. `configs/agent_fixed_development_v1.json` preserves hashes and metrics;
ignored predictions/traces/checkpoints and scorer output are under
`reports/backend-fixed-development-v1/`.

Historical development runs scored 12.67 (legacy allocation) and 10.00 (shared
allocation), but used non-repeatable worker boots. The new score therefore does
not demonstrate a controlled accuracy increase. The new run also had more model
cutoffs and higher median/p95 times. **Keep the profile opt-in; do not promote it
as a quality or speed improvement.** The public v1 SHA remains
`abacb5561fa1d275de0a09b566140bc071a2b133e974fe9952d996a63f54099b`.

Next, repeat the full development run after a fresh boot and compare actual
calls/state, separating model differences from variable deadline truncation.
Inspect generation latency and reduce cutoff exposure through measured agent
changes. Then establish the frozen 200-case baseline for the selected runtime
and verify a separate A30 profile/offline harness. ASR training remains with the
other team member. No public rerun, upload or branch push was performed.
