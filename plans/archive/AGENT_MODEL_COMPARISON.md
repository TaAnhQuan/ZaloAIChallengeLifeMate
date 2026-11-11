# Measured Qwen3 versus Qwen3.5 — November 3, 2026

Subsequent Qwen3.5 conversation/decoding work is documented separately in
`AGENT_PROTOCOL_RESULTS.md` (November 4). The measurements below retain the
original protocol for reproducibility.

## Decision

**No clear accuracy winner in this first experiment.** Qwen3.5 has a small
gold-text advantage and better tail latency, but both models achieve only one
strict success with recognized speech. Neither current agent configuration meets
the MVP quality gate. Keep Qwen3.5 as a tentative development candidate for its
latency, while retaining Qwen3 as the comparison baseline. Improve the agent
protocol and grounding, then repeat evaluation before freezing the model.

These measurements supersede the pre-experiment recommendation in
`AGENT_MODEL_RESEARCH.md`; they do not establish a general model ranking.

## Experiment

- Same 30 training IDs from `configs/agent_benchmark_ids.json`, chosen once with
  seed 0 to cover no-call, clarification, single/multiple calls, and history.
  There are 120 completed model-case evaluations across two models and two modes.
- **Gold:** explicit train-only reference-text diagnostic, to isolate the agent.
  **ASR:** the same cases with existing recognized final/history text, never
  transcript `ref`. No audio recognition runs inside these measurements.
- No fine-tuning, demonstrations, or model-specific prompt changes. Both use
  the existing strict JSON action protocol and the same English system prompt.
  Tool observations are currently returned as structured user messages; this is
  an initial controller protocol, not a vendor-native tool-calling benchmark.
- Greedy decoding, thinking disabled, NF4 double quantization, BF16 compute,
  16,384-token context cap, 256 new tokens/action, 8 calls, 12 attempts, and a
  120-second development deadline. Both force flash SDPA and disable generation
  compilation. Qwen3.5 uses FLA 0.6.0 for linear attention; convolution still uses
  the PyTorch reference implementation.
- Hardware: RTX 5060 Laptop GPU, 8 GB VRAM; host RAM approximately 7.4 GiB.
  Software: Python 3.12, Torch 2.7.1+cu128, Transformers 5.22.1,
  bitsandbytes 0.50.2, accelerate 1.15.0. ASR dependencies remain unchanged.
- Models are loaded once per job and receive a neutral non-dataset warmup.
  Per-case time excludes loading, ASR, and report-file writing. Kernel compilation
  on new input shapes can still contribute to measured case latency.

Pinned revisions:

| Model | Revision |
|---|---|
| Qwen3-4B-Instruct-2507 | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

## Accuracy results

Strict success requires **exact tool names/arguments as a multiset AND the
correct final state hash**. Order is ignored for matching; execution remains
ordered. Strict call F1 gives partial credit for exact matched calls, without a
state gate. These are local diagnostics, not the organizer's fuzzy F1 score.

| Model | Text | Strict success | State hash match | Strict call F1 |
|---|---|---:|---:|---:|
| Qwen3 | Gold | 3/30 (10.0%) | 9/30 (30.0%) | 23.34% |
| Qwen3.5 | Gold | 4/30 (13.3%) | 10/30 (33.3%) | 25.70% |
| Qwen3 | ASR | 1/30 (3.3%) | 4/30 (13.3%) | 9.90% |
| Qwen3.5 | ASR | 1/30 (3.3%) | 7/30 (23.3%) | 5.24% |

The always-empty baseline gets **5/30 strict successes (16.7%)** on these IDs.
Both agents underperform it under this demanding all-or-nothing metric.
In gold mode, one case succeeds for both models, two only for Qwen3, and three
only for Qwen3.5. Their ASR successes are on different cases. A one-case gold
advantage and an ASR tie do not justify a confident accuracy ranking.

State matches can occur despite incorrect read calls or failed business actions.
Exact matching can penalize acceptable fuzzy text variants, but traces also show
substantive wrong tools, invented values, omissions, and repeated calls. Neither
metric should be described as general semantic accuracy.

## Latency and memory

| Model | Text | Median | p95 | Maximum | Cases <=28s | Peak allocated VRAM |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 | Gold | 10.12s | 65.70s | 122.68s | 26/30 | 4.34 GiB |
| Qwen3.5 | Gold | 10.08s | 27.33s | 28.96s | 29/30 | 4.27 GiB |
| Qwen3 | ASR | 9.91s | 49.70s | 56.53s | 28/30 | 4.43 GiB |
| Qwen3.5 | ASR | 4.84s | 17.56s | 17.66s | 30/30 | 4.24 GiB |

Strict successes that also complete within 28 seconds: Qwen3 Gold 3, Qwen3.5
Gold 4, and ASR 1 each. Finishing quickly is not itself correctness.

Qwen3.5 returns no calls for **15/30 ASR cases**, versus Qwen3's 5/30. Mean
executed calls are 0.77 versus 2.17. Its ASR speed therefore partly reflects
premature termination/fewer actions; this is agent-loop latency, not a controlled
decode-speed comparison. Long prompts are processed again on every step.

Allocated VRAM excludes allocator reserves and other GPU consumers. Simultaneous
ASR/LLM residency was not tested. Results do not establish end-to-end 30-second
compliance or A30 performance. The synchronous deadline may overrun during a
blocking prefill; Qwen3's 122.68-second case is recorded as a deadline failure.

## Execution checks and runtime fixes

- Each evaluated sample uses exactly one organizer environment per run. No
  historical actions are replayed and no app-state files are read by agent code.
- All 120 rows were checked against frozen IDs, actual trace call arguments,
  expected gold-replay hashes, and identical shared configuration/source hashes.
- No runtime exceptions remain in these final 120 evaluations. Controlled
  failures: Qwen3 Gold has one deadline; Qwen3 ASR two call limits; Qwen3.5 Gold
  one call limit. Qwen3.5 ASR has none. Completed status is not task success.
- A stalled Xet transfer was replaced with HTTP downloads. A compilation worker
  hit host-memory limits during an early run; generation compilation was disabled
  and flash SDPA forced consistently before the final paired runs.
- Qwen3.5 initially used reference linear attention because no C compiler was
  available. A checksum-verified official Zig 0.14.1 portable compiler enabled
  Triton/FLA. No system compiler or ASR environment was changed.
- Interrupted Qwen3 and Qwen3.5 reference attempts are preserved separately and
  excluded from every number above. The two final Qwen3.5 runs use the same FLA
  path and compiler/cache environment.

## Next agent work

1. Improve task grounding and conversation packing: distinguish the current
   request from historical actions, prevent invented identifiers/amounts, and
   evaluate native tool-result message formatting through a model adapter while
   preserving the strict internal action contract.
2. Add a concise instruction policy for lookups, missing information, optional
   arguments, completed work, and repeated writes. Change one factor per new
   experiment and rerun both candidates if comparing their accuracy.
3. Ask the evaluation teammate to score saved actual calls with the official-style
   fuzzy/state-gated matcher. Keep this benchmark's strict diagnostics separate.
4. Reserve these 30 IDs for development; exclude them from future held-out
   validation. Confirm quality on a larger frozen validation set before model
   freeze, fine-tuning decisions, or public submission.
5. Measure live ASR plus the agent and target-hardware timing after quality
   improves. Consider prompt/schema compaction and supported prefix caching;
   repeated large prefills currently contribute substantial latency.

## Reproduction and artifacts

Commands and local compiler setup: `codes/agent/README.md`.
Optional inference pins: `requirements/agent-benchmark-linux-cu128.txt`.
All generated detailed outputs are ignored by Git under
`reports/agent-comparison/{qwen3-gold,qwen3-asr,qwen35-gold,qwen35-asr}/`.
Each job contains `manifest.json`, `samples.jsonl`, `traces.jsonl`, and
`summary.json`. `reports/agent-comparison/comparison.json` contains verified
aggregates and paired outcomes. These artifacts must be shared separately or
regenerated; pulling source alone does not provide them or the model weights.
