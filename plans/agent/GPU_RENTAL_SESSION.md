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
- [ ] Laptop: commit, then `scripts/rental/pack.sh` → `.runtime/rental/zaloai-rental.tar` (~0.6 GB: code, training
  records and tool environments, audio of the 200 cases, gold replay report, small-run1 transcripts and the ASR model
  folder their manifest names). Qwen weights are not packed.
- [ ] Rent a 3090 on Vast (driver ≥ 570 / CUDA ≥ 12.8, ≥ 60 GB disk, recent CPU: generation runs one sample at a time
  and part of each step is Python overhead). Upload the tar, then `bash setup.sh zaloai-rental.tar`.
- [ ] Smoke test: `scripts/rental/run.sh bf16 --limit 3`.
- [ ] In tmux: `scripts/rental/run.sh bf16 && scripts/rental/run.sh nf4` (two full runs, each prints its score).
- [ ] Copy `reports/rental/` back to the laptop. Destroy the instance (it holds competition data).
- [ ] Per-sample comparison against the laptop run; record results here and decide D4.
- [ ] If bf16 wins: add `precision` to `configs/release_agent_v1.json` and pass it through `docker_predict.py` /
  `predict.py`. A bf16 release needs ≥ 16 GB on the scoring GPU (fine on a whole A30 or a 5090).

Not covered: timing of ASR on the 3090 (the agent runs get a 28 s budget with transcripts already made; ASR took
~2.6 s per sample on the laptop), a 3090 kernel profile (it would not transfer to the A30), the Docker image.

## Results

| Run (200 validation cases, small-run1 ASR text) | Local score | Deadline stops | Median latency |
|---|---|---|---|
| Laptop RTX 5060, NF4, kernel profile | 35.16 | 20 | 12.9 s |
| RTX 3090, NF4 | | | |
| RTX 3090, bf16 | | | |
