# Paired validation baseline — November 5, 2026

The fixed agent has now run on all **200 frozen validation cases** in both
gold-text and freshly verified ASR modes. This establishes the reference for
future design changes; it is not an implemented accuracy improvement.
Recognition and reporting infrastructure is committed as `1dbafdd`.

November 6 follow-up: a development repeated-prompt probe found semantic output
variation across fresh worker processes despite identical messages and fixed
seeds. Treat the measurements here as single-run references; exact reproduction
is not established. See `SAMPLE_DEADLINE_RUNTIME.md`. Historical values/artifacts
are unchanged.

## Configuration and verification

- Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, NF4 double
  quantization, BF16 compute, greedy/no-thinking, 16,384 context and 256 action
  tokens, constrained JSON, grounded protocol, enforced guards, five fixed
  demonstrations and a **28s agent-only cap**.
- Same `splits/val_ids.json`, dataset/catalog, model/decoder versions, source
  hashes, settings and RTX 5060 Laptop GPU in both runs. No design or examples
  changed between modes. The only intended difference is user input text.
- ASR uses the verified 200-case / 651-clip artifact recorded in
  `VERIFIED_ASR_VALIDATION.md`; no legacy cache or reference fallback.
- Each trial creates one organizer environment per sample. History is not
  replayed. Scoring consumes saved actual submissions and verifies executed-call
  agreement; it creates no environments and retains unsuccessful executed calls.
- Both runs completed 200 trustworthy exports. Actual snapshots, coverage,
  input/output hashes and paired settings were checked. All original agent source
  hashes still match the measured implementation.
- The existing public draft checksum is unchanged. No push, public rerun or
  portal upload was performed.

## Quality

These are **local approximate scores**, not organizer scores. Strict success
requires exact calls and matching state. Deadlines do not automatically zero a
trustworthy snapshot if its executed calls/state satisfy the metric.

| Metric | Gold text | Fresh ASR |
|---|---:|---:|
| Local score /100 | **35.96** | **15.87** |
| Strict successes | 49/200 (24.5%) | 24/200 (12.0%) |
| State matches | 102/200 (51.0%) | 59/200 (29.5%) |
| Analytical empty-call baseline /100 | 7.50 | 7.50 |
| Executed calls, including failures | 441 | 328 |
| Gold calls | 443 | 443 |
| Parse errors | 0 | 0 |
| Guard blocks | 15 | 12 |
| Business-failure results | 5 | 4 |
| Agent deadlines | 26 | 12 |
| Call-limit terminations | 0 | 1 |
| Normal finish / clarification | 166 / 8 | 177 / 10 |

Gold text exceeds ASR by **20.09 score points** and **25 strict successes**.
Paired per-case scores favor gold on 59 cases, ASR on seven and tie on 134.
Strict success occurs in both modes on 22 cases, gold only on 27 and ASR only
on two. These are observed differences on one model-selection set, not proof of
an improvement or a pure estimate of recognition error independent of the agent.

| Gold outcome group | Cases | Gold score /100 | ASR score /100 |
|---|---:|---:|---:|
| No call | 15 | 73.33 | 80.00 |
| Clarification | 26 | 9.62 | 8.97 |
| Single call | 38 | 50.44 | 28.07 |
| Multiple calls | 121 | 32.45 | 5.57 |

Recognition is a substantial source of lost performance, particularly on the
multi-call group. The gold-text result also leaves substantial agent errors;
ASR improvements alone cannot resolve them. Clarification handling is weak in
both modes. Diagnose generic behavior on reserved development cases before
changing the agent; do not turn validation failures into prompt examples or
sample-specific rules. The earlier 30-case development scores use different
cases/text and cannot establish an improvement over this baseline.

## Timing

| Timing | Gold: agent only | ASR: recognition + agent |
|---|---:|---:|
| Median | 14.064s | 11.014s |
| p95 | 29.428s | 30.133s |
| Maximum | 30.915s | 31.849s |
| Within 30 seconds | 196/200 | 190/200 |

Gold timing excludes recognition and cannot be compared directly with ASR total
processing time. Both exclude startup, preparation, queueing and export. This is
not a competition-harness or A30 compliance measurement. The 28s cooperative
agent cap still permits overruns; ten ASR cases exceed 30s even on this narrower
processing measure. Fewer deadlines in ASR mode do not demonstrate better quality.

## Artifacts and reproduction

Committed metadata: `configs/agent_validation_baseline_v1.json` records measured
metrics, paired counts, configuration, source hashes and artifact fingerprints.
Ignored raw artifacts are under `reports/validation-agent-v1/`:

- `qwen35-{gold,asr}/{manifest.json,samples.jsonl,traces.jsonl,summary.json}`.
- `{gold,asr}-report/predictions.jsonl`: unchanged actual submissions.
- `{gold,asr}-report/score/{summary.json,samples.jsonl}`: scored saved exports.
- `{gold,asr}-report/report.json`: verified provenance and per-case timing.

Inference commands are in `codes/agent/README.md`; scoring commands are in
`codes/evaluation/README.md`. Always choose fresh output directories for reruns.
The full suite passed **193 tests: 192 passed, one optional demo skip**.

## Next milestone

Implement a complete per-sample budget, beginning before audio preparation and
reserving time for export. Keep ToolEnv and its actual snapshots in a coordinator;
model timeout/cancellation must preserve all executed calls without reset/replay.
Use deterministic timeout tests and development cases first, then measure the
candidate against this fixed baseline for score and timing together. A lower cap
alone is not a hard timeout or an established safe default.

After a measured design gain, commit the change with before/after evidence under
`EXPERIMENT_WORKFLOW.md`. Keep recognizer internals with the ASR member. Later
model comparisons must use identical verified inputs and execution settings.
