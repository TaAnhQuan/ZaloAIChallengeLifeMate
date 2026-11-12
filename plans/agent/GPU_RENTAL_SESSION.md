# Rented RTX 3090 session: timing and bf16 vs NF4 — November 12, 2026

Decision D4 in [`OPEN_WORK_DIVISION.md`](OPEN_WORK_DIVISION.md) leaves bf16 vs NF4 to one session on a larger machine.
The scoring GPU is an A30 (portal) or RTX 5090 (Docker guide). An RTX 3090 (24 GB, ~936 GB/s, ~71 BF16 TFLOPS) is a
slightly slower stand-in for the A30 (24 GB, ~933 GB/s, ~165 TFLOPS): output-token speed should be about the same and
prompt processing slower. A sample that finishes in time on the 3090 should also finish on the A30.

On the laptop (RTX 5060 Laptop, NF4) the agent reads ~2,500 prompt tokens/s and writes ~12 tokens/s; 20 of the 200
validation cases stop at the 28 s budget (run `asr-smallrun1-argv2-clarify11-alloc-hints-contact-recovery-dates`,
local score 35.16).

## Questions

1. Timing on A30-class hardware at NF4: how many of the 200 cases still stop at the deadline?
2. bf16: score and timing on the same 200 cases. Ship bf16 only if it is at least as good on score and deadline stops.

## Steps

- [x] `--precision nf4|bf16` for the benchmark (`codes/agent/backend.py`; default nf4, test `tests/test_agent_precision.py`).
- [x] Laptop: commit, then `scripts/rental/pack.sh` → `.runtime/rental/zaloai-rental.tar` (~0.6 GB: code, training
  records and tool environments, audio of the 200 cases, gold replay report, small-run1 transcripts and the ASR model
  folder their manifest names). Qwen weights are not packed.
- [x] Rent a 3090 on Vast (driver ≥ 570 / CUDA ≥ 12.8, ≥ 60 GB disk, recent CPU: generation runs one sample at a time
  and part of each step is Python overhead). Upload the tar, then `bash setup.sh zaloai-rental.tar`.
- [x] Smoke test: `scripts/rental/run.sh bf16 --limit 3`. Without a kernel profile all 3 cases hit the deadline: Triton
  re-tunes the linear-attention kernels on new input shapes (a 4,154-token step with 1 output token took 11.9 s).
  Captured 3090 profiles at both precisions with `scripts/rental/capture_profile.py` (neutral warm-up, same rule as the
  laptop profile, same 6 kernels); with the bf16 profile the 3 cases took 14.4, 28.2 and 7.7 s.
- [ ] Timing on this rental turned out not to represent the A30 (see Findings), so both precisions run side by side
  with a 120 s budget to compare accuracy without deadline effects: `BUDGET=120 KERNEL_PROFILE=... run.sh bf16|nf4`.
- [ ] Copy `reports/rental/` back to the laptop. Destroy the instance (it holds competition data).
- [ ] Per-sample comparison against the laptop run; record results here and decide D4.
- [ ] If bf16 wins: add `precision` to `configs/release_agent_v1.json` and pass it through `docker_predict.py` /
  `predict.py`. A bf16 release needs ≥ 16 GB on the scoring GPU (fine on a whole A30 or a 5090).

Not covered: timing of ASR on the 3090 (the agent runs get a 28 s budget with transcripts already made; ASR took
~2.6 s per sample on the laptop), a 3090 kernel profile (it would not transfer to the A30), the Docker image.

## Findings

Same neutral decode probe on both machines (scratch script, ~2,000-token prompt):

| Machine | Python loop (single core) | Output tokens/s, unconstrained | Output tokens/s, JSON-constrained |
|---|---|---|---|
| Laptop RTX 5060, NF4 | 0.18 s | 55.1 | 8.4 |
| Rental RTX 3090 (Xeon E5-2695 v4, 2016), bf16 | 0.72 s | 12.9 | 7.2 |

- Output speed is CPU-bound, not GPU-bound. The rental's CPU is ~4x slower than the laptop's, so its timing says
  little about the A30; the grader's CPU matters as much as its GPU.
- The JSON-constrained decoder (`lm-format-enforcer`, `codes/agent/constraints.py`) cuts output speed 55 → 8.4 tokens/s
  on the laptop: ~100 ms of Python per token. Deadline samples write 110-200 tokens, i.e. 13-24 s of their budget.
  This is the main target for fix 5 in [`AGENT_FIXES.md`](AGENT_FIXES.md).
- Prompt reading on the 3090 is ~2x the laptop (7,907 tokens in 1.46 s at bf16).
- Release risk: a kernel profile is tied to one GPU. On the grader without a matching profile, Triton re-tunes kernels
  during the run, costing seconds per new input shape. Options: capture a profile at container start with a neutral
  warm-up (as `capture_profile.py` does), or warm up all shapes before the first sample.
- `transformers` reports that `causal_conv1d` is missing and a slower reference implementation runs instead.

## Results

| Run (200 validation cases, small-run1 ASR text) | Local score | Deadline stops | Median latency |
|---|---|---|---|
| Laptop RTX 5060, NF4, kernel profile | 35.16 | 20 | 12.9 s |
| RTX 3090, NF4, 3090 profile, 120 s budget | | | |
| RTX 3090, bf16, 3090 profile, 120 s budget | | | |
