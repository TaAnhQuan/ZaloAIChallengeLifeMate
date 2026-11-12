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
- [x] Timing on this rental turned out not to represent the A30 (see Findings), so both precisions run side by side
  with a 120 s budget to compare accuracy without deadline effects: `BUDGET=120 KERNEL_PROFILE=... run.sh bf16|nf4`.
- [x] Copy `reports/rental/` back to the laptop (scored there: the rental lacks the data-kit version file the scorer
  checks). 3090 profiles copied to `configs/kernel_profiles/`. Destroy the instance (it holds competition data).
- [x] Per-sample comparison; results below. D4: **NF4**, by the rule set above (bf16 not at least as good).
- [ ] ~~If bf16 wins:~~ Not needed: add `precision` to `configs/release_agent_v1.json` and pass it through `docker_predict.py` /
  `predict.py`. A bf16 release needs ≥ 16 GB on the scoring GPU (fine on a whole A30 or a 5090).

Not covered: timing of ASR on the 3090 (the agent runs get a 28 s budget with transcripts already made; ASR took
~2.6 s per sample on the laptop), the Docker image. (3090 kernel profiles were captured for these runs; they do not transfer to the A30.)

## Findings

Single-core Python speed: laptop 0.18 s, rental (Xeon E5-2695 v4, 2016) 0.72 s on the same loop, ~4x slower.

Output-token cost on the laptop (NF4, 1,246-token neutral prompt, 56 tokens, after a warm-up generation):

| Logits processing | ms per output token |
|---|---|
| none | 65-69 |
| a do-nothing processor | 64 |
| JSON constraint, new `JsonActionProcessor` | 80 |
| JSON constraint, old `prefix_allowed_tokens_fn` path | ~95-105 |

- An earlier probe reported 55 tokens/s unconstrained; that was wrong (its first generation included one-time warm-up,
  inflating the baseline). Corrected above.
- Output speed is dominated by the model step itself: ~65 ms per token of Python and kernel-launch overhead (about
  250 bitsandbytes NF4 calls per token, the `causal_conv1d` reference fallback, compile disabled). It scales with
  single-core CPU speed, so the rental's timing says little about the A30, and the grader's CPU matters.
- The JSON constraint added ~30-40 ms per token through transformers' prefix-function path (it indexes the mask with a
  ~247k-entry Python list and passes the whole prompt every step). `codes/agent/constraints.py` `JsonActionProcessor`
  computes the identical mask in ~15 ms (token-for-token identical output on 4 neutral prompts; unit test checks equal
  scores against transformers' processor). Gain ~15-20% per output token.
- Bigger levers for output speed, not tried: bf16 (no NF4 dequantisation calls; compare per-step times of the two
  rental runs, same CPU), CUDA graphs / `torch.compile` with a static cache (disabled today for repeatability),
  installing `causal_conv1d`.
- Prompt reading on the 3090 is ~2x the laptop (7,907 tokens in 1.46 s at bf16).
- Release risk: a kernel profile is tied to one GPU. On the grader without a matching profile, Triton re-tunes kernels
  during the run, costing seconds per new input shape. Options: capture a profile at container start with a neutral
  warm-up (as `capture_profile.py` does), or warm up all shapes before the first sample.
- `transformers` reports that `causal_conv1d` is missing and a slower reference implementation runs instead.

## Results

| Run (200 validation cases, small-run1 ASR text) | Local score | Deadline stops | Median latency |
|---|---|---|---|
| Laptop RTX 5060, NF4, kernel profile | 35.16 | 20 | 12.9 s |
| RTX 3090, NF4, 3090 profile, 120 s budget | 35.72 | 0 (6 call-limit stops) | 16.6 s |
| RTX 3090, bf16, 3090 profile, 120 s budget | 33.73 | 0 (11 call-limit stops) | 17.5 s |

| Run | State matches | Fully correct | Prompt tokens/s | ms per output token |
|---|---|---|---|---|
| Laptop NF4, 28 s | 92 | 45 | 2,527 | 81 |
| 3090 NF4, 120 s | 95 | 45 | 3,850 | 169 |
| 3090 bf16, 120 s | 92 | 40 | 4,887 | 172 |

(Token rates from a least-squares fit of step time on prompt and output tokens over all steps of each run.)

- **Accuracy:** bf16 scores 1.99 below NF4 on the same machine. 34 samples differ, 16 better and 18 worse (sign test
  p = 0.86): no evidence that bf16 is more accurate. It also has fewer fully correct samples (40 vs 45) and more
  call-limit stops (11 vs 6).
- **Speed:** output-token cost is the same at both precisions (~170 ms on this CPU): it is CPU-bound, so bf16 removes
  no bottleneck. bf16 reads prompts ~27% faster.
- **Deadlines cost little:** with no effective deadline, NF4 on the 3090 scores 35.72 against 35.16 on the laptop
  with 28 s (different GPU numerics as well). Speed work is worth about half a point here, unless the grader's
  CPU is slow, in which case it decides how many samples finish at all.
- **Decision D4: NF4**, per the rule above. Memory stays small (fits a 6 GB A30 slice), and the release is unchanged.

## Release fix: kernel warm-up at load (Nov 12)

The release risk above, fixed without a saved profile. The grader's GPU is unknown until it runs, so the Docker
entrypoint now tunes and pins the kernels while loading:

- [x] `codes/agent/kernel_profile.py` `pin_from_warmup`: the two neutral prompts of `capture_profile.py` (336 and
  6,416 tokens, no task data), then each tuned FLA kernel is pinned by the same rule as the saved profiles (config of
  the first canonical key). A kernel that tunes later in the run is pinned then (`late_pinned`) instead of failing
  the step. No Triton kernels at all (FLA fell back to PyTorch) prints a warning but does not stop the run.
- [x] `TransformersBackend(kernel_warmup=True)`, `benchmark --kernel-warmup` (exclusive with `--kernel-profile`),
  `docker/predict.py` turns it on for the Transformers backend. Tests: `tests/test_kernel_warmup.py`.
- [x] `docker/Dockerfile.DRAFT` installs `gcc` and `python3-dev`. Triton compiles a launcher at run time; on the laptop
  without its compiler setting, FLA silently fell back to the slow PyTorch reference code.
- [x] Laptop: the warm-up takes 16.9 s at load and pins the same 6 kernels as the saved profile, but picks different
  tiles for 4 of them (tuning timing differs between boots and shapes), so outputs can differ slightly from the
  35.16 run.
- [x] 200 validation cases on the laptop with `--kernel-warmup` instead of the saved profile
  (`reports/policy-ab-v1/...-dates-fastjson-warmup`): **35.58** vs 35.16; 94 vs 92 state matches, 45 fully correct in
  both. 179/200 identical calls; 3 samples changed score (`train_1615` 0→0.50, `train_1658` 0→0.67, `train_0536`
  0.67→0.33), the rest of the differences are in samples that score the same. No kernel tuned late (`late_pinned`
  empty), no errors. Deadline stops 22 vs 21, median latency 13.2 vs 13.1 s, median step 4.06 vs 4.20 s: same speed
  within laptop noise. So the warm-up keeps the release at the measured level; the +0.42 is kernel-numerics noise,
  not a gain to count on.
- [ ] Not covered: the built image on an A30/5090 (needs that hardware).
