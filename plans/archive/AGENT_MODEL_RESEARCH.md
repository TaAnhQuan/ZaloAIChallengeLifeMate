# Agent model research — November 3, 2026

This pre-experiment recommendation is superseded by measured results in
`AGENT_MODEL_COMPARISON.md`: neither current agent meets the quality gate;
Qwen3.5 is the tentative next candidate for latency, with no clear accuracy win.

## Recommendation

Start the MVP with **Qwen/Qwen3-4B-Instruct-2507**. Test 4-bit weights on the
8 GB development GPU; measure both BF16 and quantized inference on the target
A30 before choosing the release precision. This is an engineering recommendation,
not a claim that this model wins Vietnamese LifeMate accuracy or latency.

Use **Qwen/Qwen3.5-4B** as the next accuracy challenger if the baseline has
material reasoning/argument errors. Use **Qwen/Qwen3.5-2B** only as a smaller
candidate if measured latency or memory is a blocker. Do not download all three
before obtaining a real baseline.

## Evidence and tradeoffs

| Candidate | Relevant evidence | Project assessment |
|---|---|---|
| Qwen3-4B-Instruct-2507 | Non-thinking only; reported BFCL-v3 61.9; Apache 2.0 | First integration candidate: avoids reasoning-token overhead and works with the existing architecture support |
| Qwen3.5-4B | Reported BFCL-V4 50.3 and TAU2 79.9; thinking can be disabled; Apache 2.0 | Promising challenger; newer runtime and hybrid-kernel behavior need validation |
| Qwen3.5-2B | Smaller checkpoint; reported non-thinking IFEval 61.2 versus 83.4 for Qwen3-4B-2507 in the same card | Memory-oriented fallback, with possible accuracy loss; smaller does not prove lower end-to-end latency |
| LFM2.5-2.6B | Explicit Vietnamese support and agentic training; always thinks; Transformers >=5.0 | Interesting later candidate, but reasoning tokens and backend changes complicate the first baseline |
| Gemma 4 E2B | 5.1B parameters including embeddings despite its effective-size label | Exclude under the recorded LLM <5B limit; active/effective sizes do not establish eligibility |
| Llama-3.1-Nemotron-Nano-4B-v1.1 | English-focused intended use; documented non-English list does not include Vietnamese | Lower priority for this Vietnamese task; this is not proof it cannot handle Vietnamese |

Sources: official [Qwen3 card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
[Qwen3.5-4B card](https://huggingface.co/Qwen/Qwen3.5-4B),
[Qwen3.5-2B card](https://huggingface.co/Qwen/Qwen3.5-2B),
[Liquid card](https://huggingface.co/LiquidAI/LFM2.5-2.6B),
[Gemma card](https://huggingface.co/google/gemma-4-E2B-it), and
[NVIDIA card](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1).

BFCL-v3 and V4 scores are different benchmarks; do not rank the models by those
two numbers. Published agent scores do not establish Vietnamese performance, our
custom JSON protocol accuracy, quantized quality, or greedy/non-thinking quality.
No official apples-to-apples A30 latency result for this pipeline was established.

## Verified revisions and parameter accounting

Read official publisher metadata on November 3. Counts below are checkpoint
tensor counts, including vision components where present, not just advertised
text-backbone sizes. No model weights were downloaded in this research.

| Model | Full checkpoint parameters | Candidate pinned revision |
|---|---:|---|
| Qwen3-4B-Instruct-2507 | 4,022,468,096 | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Qwen3.5-4B | 4,659,865,088 | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Qwen3.5-2B | 2,274,069,824 | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

Metadata: [Qwen3](https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507),
[Qwen3.5-4B](https://huggingface.co/api/models/Qwen/Qwen3.5-4B),
[Qwen3.5-2B](https://huggingface.co/api/models/Qwen/Qwen3.5-2B).
Each revision's last-modified date precedes October 26, 2026. Preserve publisher
licence notices and record aggregate ASR/LLM parameter accounting in release
configuration. Eligibility uses the recorded competition rules, not model names;
recheck organizer announcements before release.

## Runtime and memory decisions

- Existing `pyproject.toml` pins Transformers 4.57.1. Direct inspection of the
  installed configuration mapping confirms `qwen3` support and no `qwen3_5` entry.
  Qwen3.5 needs a newer compatible backend, isolated from the working ASR runtime
  until integration is tested. Its [official usage guidance](https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_5)
  supports text-only causal inference; vision input is unnecessary here.
- Qwen3's BF16 weights alone require about **7.49 GiB**, calculated as parameter
  count times two bytes. That leaves insufficient space on the development GPU
  for ASR, KV cache, activations, and CUDA overhead. This is an estimate, not a
  measured VRAM allocation.
- Ideal 4-bit weight storage is about **1.87 GiB**, before quantization metadata,
  unquantized tensors, caches, and workspace. Actual residency must be measured.
  Try a supported bitsandbytes 4-bit setup with BF16 compute; verify Blackwell
  compatibility locally and Ampere compatibility on A30. The
  [Transformers quantization guide](https://huggingface.co/docs/transformers/v4.57.1/en/quantization/bitsandbytes)
  describes the integration. Quantization saves weight memory but is not a speed
  guarantee and can affect argument accuracy.
- Use greedy generation, one action at a time, and the model's chat template.
  Keep our strict JSON action protocol first; native tool templates can produce
  other delimiters and require a deliberate parser/controller integration.
- Start with an 8,192-token total context budget if all schemas/history fit;
  raise only within the recorded 16,384-token competition cap. Count with the
  actual tokenizer, reserve output space, and fail visibly on overflow.
  Start at 256 generated tokens/action, measuring truncated arguments.

## Next experiment and acceptance criteria

1. Implement the Qwen3 backend with the pinned revision above, cancellation,
   token accounting, and greedy decoding. Install optional agent dependencies
   separately before editing shared ASR pins.
2. Test 20–30 development cases selected from the training side of a frozen
   split: lookups/writes, clarification, no-call, multi-app, history, dates,
   money, and ambiguous names. Keep evaluation labels outside model messages.
3. Report JSON validity, repair count, actual state match, state-gated call
   score when the teammate scorer is ready, peak VRAM, input/output tokens,
   per-action latency, and end-to-end p50/p95/max. Count repairs and repeated
   prompt prefills: raw decode tokens/second alone is insufficient.
4. Add recognized audio on identical cases/configuration to measure ASR impact.
   Record startup separately; target a 28-second sample budget and verify the
   organizer timing definition and A30 performance before claiming compliance.
5. Only if quality is inadequate, compare Qwen3.5-4B with thinking disabled on
   the same cases and limits. Select using actual task score subject to memory
   and timeout constraints, not generic benchmark rank. Keep Qwen3 as the known
   working fallback while the newer backend is evaluated.

Current status: research recommendation recorded; no model backend, quantization,
hardware speed result, or task accuracy result has been produced by this step.
