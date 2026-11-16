# Open work and task division

Revised **November 13, 2026** (replan below, after reaching 40.45) and **November 9** (after merging `main` `1ceab5b`
into `agent/sample-deadline`). The first version (November 6, TaAnhQuan) predates the deadline runtime, the kernel work
and the official Docker guide. Solution freeze: **November 16, 2026, 23:59 (UTC+7)**, at most two solution uploads. Tick
boxes as work is finished.

## Replan, November 13: agent-only sprint for two people

**Where we are.** Local score **40.45** on the 200 validation cases with small-run1 ASR text (35.16 on Nov 12, 33.75 on
Nov 11). The jump came from demonstrations chosen per request from a bank of the 1,310 training-pool trajectories
([`AGENT_FIXES.md`](AGENT_FIXES.md), fix 6). Expect about **+2.7, not +5.3, on the private test**: validation requests are
closer to the training pool than public-test requests are, and the gain is concentrated in close matches. The release
config [`configs/release_agent_v1.json`](../../configs/release_agent_v1.json) has the bank, argument policy v2,
clarification policy v1.1, number and date hints, contact canonical and recovery; NF4 (D4); kernels pinned by a
load-time warm-up on any GPU ([`GPU_RENTAL_SESSION.md`](GPU_RENTAL_SESSION.md)).

ASR is done (small-run1, WER 13.2%), so **both members work on the agent** until the quality freeze. Where the
59.5 lost points are now (`reports/policy-ab-v1/error-analysis-retrieval`):

| Cause | Points | Samples | What is behind it |
|---|---|---|---|
| Argument mismatch | 25.4 | 58 | wrong ID 17, free text 20 (`reminders.create.content` 5, `sms.send.content` 3), wrong value 17, date/time 12, missing key 12, extra key 11 |
| Missed clarification | 8.0 | 16 | mostly "which item?" when several listed items fit; a prompt rule changed nothing (fix 7) |
| Missing call | 7.6 | 18 | misread requests (wrong app or action) |
| Deadline | 5.0 | 10 | laptop speed; about 0.6 points on A30-class hardware |
| Unneeded clarification | 5.0 | 10 | 2 forced by clarification policy v1.1, 8 by the model |
| Extra write | 4.8 | 13 | |
| Other (acted out of scope, no action, extra read) | 3.8 | 10 | |

### Rules for working in parallel

- Every change is an opt-in flag or a new config file, off by default, with unit tests. Only minhnk7 edits
  `configs/release_agent_v1.json`, and only with a 200-case result recorded in `AGENT_FIXES.md`.
- **A/B on one machine.** Baseline = the release settings on your machine with your kernel profile; the candidate =
  the same plus its flag. Scores from different GPUs are never compared (different numerics).
  `KERNEL_PROFILE=... scripts/validation_run.sh <name> [flags]` runs the release settings plus the flags, then the
  score and the error analysis (~45 min on the laptop).
- **Noise.** A prompt edit alone moves the score about ±0.7 (fix 7). Accept a change only if the samples that changed
  are the ones it targets (check the traces), not on the total alone.
- Derive rules from the training pool (`splits/train_ids.json`), never from validation IDs; validation measures and
  picks which failure class to work on.
- Short branches off `main`, one PR per change with its result. minhnk7 merges agent PRs.

### Second machine for TaAnhQuan (if an NVIDIA GPU with at least 8 GB is available; Linux or WSL with a C compiler)

1. Agent environment as in [`scripts/rental/setup.sh`](../../scripts/rental/setup.sh): Python 3.12 venv at
   `.runtime/agent-venv` from `requirements/agent-benchmark-linux-cu128.txt`, Qwen3.5-4B at revision `851bf6e8`.
2. On that machine: gold replay (`python -B -m codes.evaluation.replay` → `reports/gold-replay`) and the validation ASR
   run with small-run1, beam 5 (`codes.agent.prepare_asr`, see `codes/agent/README.md`) →
   `reports/validation-asr-small-run1-beam5`. The benchmark checks the ASR model folder recorded in that run, so it
   must be made on the same machine.
3. Kernel profile once: `scripts/rental/capture_profile.py --precision nf4 --output configs/kernel_profiles/<gpu>-nf4-v1.json`.
   Not `--kernel-warmup` for A/B: the warm-up picks kernels per boot and adds noise between runs.
4. Baseline: `KERNEL_PROFILE=... scripts/validation_run.sh <gpu>-release-baseline`.

Without a GPU: do the training-pool analysis and the code with tests, and hand the flag to minhnk7 to run.

### Work split

minhnk7 (laptop RTX 5060; owns the release):

- [x] **R1. Release check end to end.** Build the image from `docker/Dockerfile.DRAFT`, run `predict.sh` on about 10
  validation cases mounted as `/data`: bank loads, warm-up pins 6 kernels, `time` on every row, output format, and the
  notebook output equals `predict.sh` output.
  - [x] Nov 13, without the image (Docker is not installed on the laptop): `docker/predict.py` run directly with its
    `ZAC_*` overrides on a `/data`-style folder of the first 10 validation cases (records and WAVs copied, tool package
    copied, environments linked). Release config and bank load, ASR server and LLM load in 211-272 s including the
    warm-up, 10/10 rows with the four fields, no errors, none over 30 s (max 28.7 s with ASR). Same deadline samples as
    the benchmark run; scores 1.75 vs 2.00 on these 10 (one sample differs: live ASR and warm-up kernels).
  - Found on the way: a failing sample logged only the exception type; it now logs the message. `resolve_audio` and
    `load_runtime` refuse symlinks that leave `/data` (fine for a real mount).
  - [x] Nov 16, the image (Docker + NVIDIA toolkit installed on the laptop with `scripts/install_docker_wsl.sh`):
    `zac2026-lifemate:v1` built from `docker/Dockerfile.DRAFT`; the same 10 cases checked with
    `scripts/docker_release_check.sh` under the organizer's conditions (`--network none`, `/data` read-only, fresh
    `/result`). `predict.sh`: model load 51.5 s including the warm-up, 10/10 rows with the four fields, max 29.0 s, no
    errors. Notebook run headless ("run all") → `jupyter_submission.jsonl`. **Both score 17.5 on the 10 cases**, the
    same as the Nov 13 host check, so the notebook's `time` field counts. 8 of 10 state hashes equal; the 2 that
    differ are deadline stops (timing). The notebook was slower per sample and one deadline stop ended at 30.8 s
    (scored 0 in both runs). Not changed: the 40.45 laptop run already had deadline stops over 30 s, deadline stops are
    worth 1.67 of 200 points (2 of 24 score), and the grader's RTX 5090 is several times faster than the laptop.
    `causal_conv1d` is absent in the image and in the measured environment alike (same speed as measured).
    Docker requirements now pin `flash-linear-attention`/`fla-core` 0.6.0 and `einops` 0.8.2 (the measured versions).
- [x] **R2. Settle the release entrypoint (D2 vs the Docker draft).** Nov 13: **the Docker path ships**
  (`docker/predict.py` → `codes/agent/docker_predict.py`, one persistent ASR server, agent in-process). It reads the
  release config and has the warm-up. The D2 path (`codes/agent/predict.py` → `sample_runtime.py`) passes neither the
  four measured flags (number/date hints, contact canonical/recovery) nor the release config, so it would ship a
  weaker agent than the one measured; it stays a development tool. The 5 s minimum agent time is gone: the agent gets
  what remains of 28 s after ASR, and with under 1 s left it is skipped and the sample gets the untouched-environment
  row (a sample over 30 s scores 0, so this is never worse). Test: `tests/test_docker_predict.py`.
- [x] **Q1. Retrieval settings.** Nov 13: **no change.** Weak matches were the open question (validation requests
  below 0.20 similarity lost 3.8 points each). On a 200-record training-pool fold left out of the bank (gold text),
  retrieval scores 53.20 vs 41.80 for the static 5 and wins in every similarity bucket, including < 0.15 (+3.0); any
  static fallback below a cutoff lowers the fold score. The validation loss was noise. Number of examples and
  budget stay 4 / ~6,000: longer prompts cost deadline stops on the laptop (mix run: 35 stops), and a shorter prompt
  is untested but not expected to help. Details: `AGENT_FIXES.md` fix 6. Showing the static 5 alongside did not help
  (39.17).
- [x] **F. Combined run and freeze.** Nov 16: no flag was accepted after the 40.45 run (Q1 no change; Q2/Q3 did not
  arrive before the Nov 14 freeze), so no combined run: `configs/release_agent_v1.json` is unchanged and the R1 image is
  the final image. Hand-off below.

TaAnhQuan (ASR finished; also owns D and E below):

- [ ] **T0. Second machine** (above) and its release baseline run, or skip and hand flags to minhnk7.
- [ ] **Q2. Argument conventions v3** (missing/extra keys, 23 errors). Policy v2 always drops
  `calendar.list_events.date_from/date_to` and `smart_home.get_status.room`, yet validation gold includes them in 3
  samples each: find in the training pool when gold keeps them (for example, the request names a date or a room) and
  keep them then. Same question for `contacts.search` without a query (4 extra-key errors) and
  `podcast_radio.search.query` values. Code: `codes/agent/argument_policy.py`; new config
  `configs/argument_policy_v3.json`, so v2 stays the baseline.
- [ ] **Q3. Free-text arguments** (20 errors): `reminders.create.content`, `sms.send.content`, `notes.create.content`,
  `tasks.add.title`. Compare training-pool gold wording with the request text: what gold keeps and drops ("nhắc
  tôi", times, names, politeness words). Then a rule applied to the argument (deterministic, preferred) or a prompt
  line (±0.7 noise). Fuzzy matching thresholds: `codes/evaluation/matching.py`.
- [ ] **E1. Public test v2** (D8 is TaAnhQuan's call): one upload from the 40.45 settings calibrates the local scorer
  against the portal before the final image (the public draft v1 was made with a much older agent).
- [ ] **T1. PhoWhisper-small parameter count** for the solution README (open row in section D).

Not planned: wrong IDs (17; e.g. gold transfers from the payment account 45 times and savings 25, depending on the
request, so no default rule), missed clarifications (model judgement; fix 7 showed a prompt rule does not move it),
missing calls, fine-tuning.

### Hand-off to TaAnhQuan for sign-off and upload (Nov 16)

**Final image:** `zac2026-lifemate:v1`, image ID `sha256:e50ce1557ebb0da503c18b9c6cb4cc5472cd35e07d1228176ee5b9b1e3d0f121`,
built on minhnk7's laptop from `main` at the commit that adds this section (code, configs, `docker/` and `training_code/`
identical to the repository; models in `saved_models/` verified against `saved_models/asr/model_manifest.json` and the
Qwen3.5-4B blob hashes at revision `851bf6e8`). Release settings = the 40.45 validation run.

**Export (organizer format):** `docker save zac2026-lifemate:v1 | gzip` → `zac2026_lifemate.tar.gz`, 19,641,620,286
bytes, **MD5 `72439f0553a291d2189c7cb19d47570c`**, on minhnk7's laptop in `~/zac-export/` (WSL; from Windows
`\\wsl.localhost\Ubuntu\home\yoshin\zac-export\`) and copied (MD5 verified) to `C:\Users\Yoshin\Downloads\ZaloAI\`. Check the MD5
of the uploaded file against this value. Rename to `zac2026_<TeamName>.tar.gz` if the portal wants the team name;
renaming does not change the MD5.

To do before **Nov 16, 23:59 (UTC+7)** (E, TaAnhQuan):

- [ ] Get the tarball from minhnk7 and upload it to Google Drive ("Anyone with the link"); paste the link and MD5 in the
  portal. At most 2 Docker submissions; only the last counts.
- [ ] Optional check on your machine: `docker load -i zac2026_lifemate.tar.gz`, then
  `scripts/docker_release_check.sh zac2026-lifemate:v1 <data-folder> <ids-file> [environment-folder]` (usage in the
  script). Expect 17.5 on the first 10 validation cases, equal for `predict.sh` and the notebook.
- [ ] Solution README: ASR PhoWhisper-small fine-tuned (241,734,912 parameters, beam 5), LLM Qwen3.5-4B (4,659,865,088
  parameters, NF4 weights with BF16 compute, revision `851bf6e8`, context ≤ 16,384), bounded tool-calling loop with
  JSON-constrained actions, per-request demonstrations retrieved from the training data (`AGENT_FIXES.md` fix 6),
  argument and clarification policies. Parameter counts are in `training_code/README.md` (T1 done).
- [ ] `training_code/README.md`: training data and fine-tuned model URLs fixed before the deadline (guide: they must not
  change afterwards).
- [ ] Sign-off: image MD5 recorded here, final upload confirmed.
- [ ] Still unanswered: which GPU the organizers score the image on (D1). The image runs on both.

### Schedule (replaces the Nov 9 schedule below)

| Date | minhnk7 | TaAnhQuan |
|---|---|---|
| Nov 13 (evening) | Push to `main`. R1: image build. Q1 offline candidates. | T0 setup and baseline run. Q2/Q3 training-pool analysis. |
| Nov 14 | Q1 runs, R2. **23:59: quality freeze**: last flag accepted. | Q2/Q3 runs (or hand to minhnk7), PRs. E1 upload. |
| Nov 15 | F: combined run, release config, final image, organizer-command regression. | Checksums, README parts (T1), review of the final image. |
| Nov 16 | Fixes only. | Sign-off and final upload before 23:59 (UTC+7). |
| Nov 20-23 | Private round: run the frozen image on our hardware, submit by Nov 23, 23:59. | Same. |

## Status today

- Working: raw audio → ASR → agent → `ToolEnv` → export; the frozen 200-case validation split; the local approximate scorer.
- **New on this branch** (`SAMPLE_DEADLINE_RUNTIME.md`, `BACKEND_REPEATABILITY.md`):
  - `codes/agent/predict.py`: ASR and LLM preloaded in two persistent worker processes. One clock per sample starts before
    `ToolEnv`/WAV reads, and rows carry an integer `time` in milliseconds. Bounded model waits mean a stalled model
    keeps the calls already executed and the state snapshot, with no reset or replay.
  - Cause of the fixed-seed non-determinism found. FLA/Triton kernels are re-benchmarked in every process and pick
    different configs. An opt-in fixed kernel profile removed the variation on a two-boot probe, and the full 30-case
    development run with it had no profile errors and 30/30 samples under 30 s.
- **The official Docker guide** (`docs/Docker_Guide_ZAC2026_LifeMate.pdf`) answers several questions from the first version:
  - It lists the organizers' server as **1× RTX 5090 32 GB**, 16-core Xeon Gold 6459C, 64 GB RAM, driver 595.58.03, with a
    base image of CUDA ≤ 13.2. **The portal Rule section says A30 instead; see "Portal rules" below and D1.**
  - The organizers run `bash /code/predict.sh`, which reads read-only `/data/<split>/` and writes `/result/submission.jsonl`.
    They also run `predict_notebook.ipynb`, which writes `/result/jupyter_submission.jsonl`.
  - Each row is `{"id","tool_calls","state_hash","time"}`, with `time` in integer ms. Timing runs from before `ToolEnv`
    creation to after `get_state_hash()`.
  - **The notebook's timing counts only if `jupyter_submission.jsonl` scores the same as `submission.jsonl`.** Repeatable
    output across process restarts is therefore a release requirement, not a nice-to-have.
  - The container has no network when scored. All weights must be in the image. JupyterLab must be installed. The image
    must also contain `training_code/README.md` and a solution README (models, parameter counts, context, agent loop, data).
  - Model load time and predict time must be printed to stdout.
- Quality on Nov 9: on 200 validation cases the local score was **35.96** with gold text and **15.87** with fresh ASR.
  The leaderboard is around 95.
- **Update Nov 11** (branch `agent/combined-asr`, details in
  [`archive/agent/ONE_DAY_FIXES.md`](../archive/agent/ONE_DAY_FIXES.md)): argument policy v2, clarification policy v1.1,
  the GPU memory fix and number hints, combined with TaAnhQuan's small-run1 ASR (WER 13.2%). Local score **43.79** on
  gold text and **33.75** on small-run1 ASR text (33.42 if samples over 30 s including ASR score 0). Three agent fixes
  in [`AGENT_FIXES.md`](AGENT_FIXES.md) (exact contact names, recovery after an empty contact search, date hints) raise
  the ASR-text score to **35.16**; all are on in `configs/release_agent_v1.json`.
- **Update Nov 12-13:** D4 decided (NF4) on a rented RTX 3090; kernels pinned by a load-time warm-up for any GPU;
  faster JSON constraint; per-request demonstrations raise the local score to **40.45**. See the replan above.
- The full pinned Qwen3.5-4B is already cached on the agent member's machine (`.runtime/huggingface`, 11 GB).
- The agent environment has torch 2.7.1+cu128 and Transformers 5.22.1, which run on Blackwell (sm_120) and are compatible
  with CUDA ≤ 13.2.

## Portal rules (read November 9 from challenge.zalo.ai/portal/lifemate)

Verbatim text is in [`docs/PORTAL_RULES_2026-11-09.md`](../../docs/PORTAL_RULES_2026-11-09.md).

- **Hardware conflict.** The Rule section (edited Nov 3) says "1 NVIDIA A30 GPU, a 16-core Intel Xeon Gold 6442Y CPU
  and 64 GB RAM". The Docker guide it links (file dated Nov 5, identical to our copy) says RTX 5090 + Xeon Gold 6459C.
  The organizers have not been asked yet; see D1.
- **Timeouts and failures:** "each sample must be processed within 30 seconds; samples that time out or fail to execute
  score 0."
- **Reproducibility:** "If a re-run differs from the submitted results, the organisers run the Docker image 5 times and
  use the average score." Variation costs expected score but does not disqualify.
- **Private round:** private test is released **Nov 20, 09:00**. Teams run their *frozen* solution themselves and submit
  by **Nov 23, 23:59 (UTC+7)**; the organizers re-run the Docker image to verify. We need hardware that can run the
  release image during Nov 20–23.
- **Docker submission:** by Nov 16, 23:59 (UTC+7), at most 2 submissions, and only the last is evaluated. Public test
  uploads are limited to 5 per day.
- **`ToolEnv` at inference:** only `validate`, `call`, `get_tool_calls` and `get_state_hash`. Checked November 9: the
  inference code in `codes/agent/` uses nothing else.
- **Models:** open-source and released before Oct 26, 2026. Qwen3.5-4B and PhoWhisper-small still need this check.
- **Tie-break:** call F1 without the state check, then lower average time per sample.
- **Leaderboard:** three categories: APIs, LLM ≥ 6B, and SLM < 6B (ours). The top public scores on Nov 9 are 100, 99.37
  and 99.22.

## Decisions (settled November 9)

Proposed by Claude, decided by minhnk7 on November 9. D8 and the Docker hand-off in D9 wait on TaAnhQuan.

| # | Decision | Recommendation | Why |
|---|---|---|---|
| D1 | Target hardware | **✅ Approved Nov 9 (revised):** design and measure for the **A30** (the stricter case for time), keep the image runnable on both A30 and RTX 5090 with no GPU-locked crash, and ask the organizers which GPU scores the Docker image. | The Rule section says A30, the Docker guide says 5090. The A30 has about half the 5090's memory bandwidth, so anything within 30 s on it is within 30 s on both. torch cu128 supports both. |
| D2 | Release entrypoint | **Changed Nov 13 (R2 in the replan): the Docker path `docker/predict.py` → `docker_predict.py` ships; it is the only one that runs the measured settings.** Nov 9 text: **✅ Approved Nov 9:** **`codes/agent/predict.py`** (warm workers, one clock per sample), wrapped by `/code/predict.sh` and the notebook. Batch `infer.py` stays diagnostic only. Open risks: no full 634-row run yet (do it as public v2); the prompt-processing step can't be interrupted and may overrun on the A30 (measure under D4). | It already implements the per-sample clock, `time` in ms, mounted-split discovery and timeout containment the guide asks for. |
| D3 | Release failure policy | **✅ Approved Nov 9:** a `--release` mode for `predict.sh` and the notebook. (1) Every ID gets a row; with no usable snapshot, write `{"id","tool_calls":[],"state_hash":"","time"}` and log it. (2) Restart a dead model worker before the next sample; never re-run a sample. (3) Work in a temporary folder and replace `/result/submission.jsonl` in one step, leaving other files in `/result` alone. (4) `predict.sh` fallback: if Python exits abnormally, rebuild the file from the checkpoint plus empty rows for unreached IDs. (5) Print model load time, total predict time and the failed-sample count to stdout; exit 0 whenever a complete file is written. Development runs without `--release` stay strict. Test the fallback by killing the main process mid-run. | Today `predict.py` raises on a missing snapshot and refuses a non-empty output directory. Either would leave the organizers with no `submission.jsonl`. |
| D4 | LLM precision on the target | **✅ Decided Nov 9 (by minhnk7):** all testing, debugging and optimization happens on **NF4** on the laptop. The bf16-vs-NF4 conclusion is made later, in one session on a separate, larger machine. To keep that possible: precision is a setting in `configs/mvp.json`, not hard-coded, and nothing may assume NF4. If that session doesn't happen before the final image is built, ship NF4. A bf16 release also needs a ≥ 24 GB GPU for the Nov 20–23 private round. **Nov 12, rented RTX 3090 ([`GPU_RENTAL_SESSION.md`](GPU_RENTAL_SESSION.md)): bf16 33.73 vs NF4 35.72 on the 200 cases, same output speed (CPU-bound) → ship NF4.** | NF4 was forced by the laptop's 8 GB VRAM. bf16 fits easily in 32 GB and is likely faster and closer to the reference model, but it cannot be measured locally. |
| D5 | Repeatability | **✅ Approved Nov 9:** kernel selection never crashes the release. Order: (1) use a captured profile matching this exact GPU and weights (laptop now, separate machine later); (2) otherwise pin each FLA autotuner by rule to the first candidate valid for the input shape, with no benchmarking; (3) if that candidate is invalid on this GPU, autotune that one kernel and log it. Development validation runs use the laptop profile by default. Before relying on (2), compare its speed with autotuning on the 30 development cases. Priority is below D7. Our laptop private-round results will still differ from the organizers' hardware, so expect their 5-run average. | Needed for the notebook/`predict.sh` score-match rule. The current profile is locked to the laptop RTX 5060 and fails on other GPUs. |
| D6 | Deadline budget | **✅ Approved Nov 9:** release uses **`--budget-mode sample`**: 30 s total, 2 s reserve, ASR ≤ 8 s, agent actions stop at 28 s. `legacy` stays diagnostic only. Add a check before each model turn: skip the turn if the time left is less than the predicted prompt-processing time plus a margin. Tune the numbers only from target timings (separate machine); on the laptop keep them fixed for D7 comparisons. Leave `max_calls 8 / max_attempts 12 / max_new_tokens 256` unless D7 error analysis shows they cut samples. | It's the only mode that keeps the full sample inside 30 s. The 12.67 → 10.00 development drop came from non-repeatable boots and wasn't shown to be caused by the budget. |
| D7 | Quality scope for the last week | **✅ Approved Nov 9 (revised):** (1) error analysis of the 200 validation cases with gold text (~1 day): wrong tool, argument format, missing step, ask vs act, state-hash near-misses. (2) **Fine-tuning: NO-GO for now (minhnk7, Nov 9, after the error analysis).** Originally: go/no-go by Nov 11: LoRA on Qwen3.5-4B using the gold call sequences of the 1,310 training-pool samples. Go if the errors are mostly systematic agent mistakes. It needs a rented GPU around Nov 11 unless it fits on the laptop, plus `training_code/`. Hard cutoff: drop it if it isn't beating the prompt-based agent on the 200 cases by **Nov 13**. (3) In parallel on the laptop: cheap single-factor prompt/guard fixes, each scored on all 200 cases with the fixed profile. (4) Code freeze **Nov 14**. Revisit if a portal score (D8) shows the local scorer is far off. | SLM leaderboard on Nov 9: rank 1 99.22, rank 10 95.00, rank 50 75.19, rank 100 64.70. Our local scores: 35.96 with gold text, 15.87 with fresh ASR. Small models clearly reach 95+, so the gap is mostly agent decisions; prompt tweaks alone won't close it. |
| D8 | Public score | **Deferred to TaAnhQuan (Nov 9, minhnk7).** Whether and when to upload public test results is the teammate's call. Proposal for them: upload public draft v1 (634 rows, SHA-256 `abacb556…`) to calibrate the local scorer, if not already done after the Nov 4 test run. Then upload v2 from `predict.py --release` once D3 exists, and after each D7 change. Public scores are for reference only; the final ranking uses private test. | No organizer score is recorded yet. v1 already exists, so uploading costs nothing. |
| D9 | Owners | **✅ Decided Nov 9 (by minhnk7):** **A, B, C:** minhnk7. **D, E:** TaAnhQuan (E includes all portal uploads, checksums, sign-off and the final Docker upload). Open suggestion: hand the Dockerfile, offline build and organizer-command test from A to TaAnhQuan. | C grew with D7; D is comparatively small. |
| D10 | Integration | **✅ Approved Nov 9:** push `agent/sample-deadline` and open a PR into `main`; minhnk7 notifies TaAnhQuan, who reviews and merges. | `main` doesn't have the runtime the release depends on. |

## Dependencies between workstreams

- **A needs D2–D5.** The entrypoint, failure policy, precision and kernel profile all change what goes into the image.
- **D4/D5 need target-GPU access.** Book it before measuring anything else that depends on speed or precision.
- **C is measured with the fixed kernel profile.** Otherwise run-to-run variation hides real differences between agent
  changes (`BACKEND_REPEATABILITY.md`).
- Edits under `codes/zaic_asr/` change the code hashes that `codes/agent/asr_worker.py` and `codes/agent/recognition.py`
  record, so earlier recognition runs stop matching. Coordinate ASR changes with whoever owns the agent runs.
- Rules in `CLAUDE.md` apply to every task: no gold text in prompts, no direct `state.json` access, fresh output
  directories, and validation IDs stay out of prompts, examples and tuning.

## A. Release and packaging (owner: minhnk7)

| Done | Task | Where |
|---|---|---|
| [x] | `time` field: name, unit (integer ms) and placement confirmed from the guide | `docs/Docker_Guide_ZAC2026_LifeMate.pdf` pp. 6, 16–18 |
| [x] | `time` on each row, with validation | `validate_timed_rows` in [codes/agent/predict.py](../../codes/agent/predict.py); clock in [codes/agent/sample_runtime.py](../../codes/agent/sample_runtime.py) |
| [ ] | Ask the organizers which GPU scores the Docker image (Rule section: A30; Docker guide: RTX 5090). Until answered, design for the A30 (D1) | portal Rule section; guide p. 4 |
| [x] | Entrypoint discovers the mounted split under `/data` | `predict.py` (`--split` optional) |
| [ ] | Release mode in `predict.py`: staging dir → `/result/submission.jsonl`, model load and predict times on stdout, per-sample errors never abort the run (D3) | [codes/agent/predict.py](../../codes/agent/predict.py) |
| [ ] | `predict.sh`, `start_jupyter.sh`, `predict_notebook.ipynb` (seed cell, model-load cell, test-case read cell, predict cell → `/result/jupyter_submission.jsonl`) | repo root, layout as in guide §5 |
| [ ] | `Dockerfile` on `nvidia/cuda:12.8.*`/`13.x ≤ 13.2` Ubuntu 22.04; both pinned envs (ASR Transformers 4.57.1, agent 5.22.1); both already use torch 2.7.1+cu128, so one shared torch install is possible; weights in the image; JupyterLab; **a C compiler (`gcc`) in the image**: Triton 3.3.1 builds its launcher at runtime (locally via the zig `CC` wrapper in `codes/agent/README.md`), and generation fails without one, even offline | [requirements.txt](../../requirements.txt), `.runtime` env specs |
| [ ] | `configs/mvp.json`: model/revision, precision, kernel-profile hash, ASR settings, budget, seed, guard mode, demonstrations hash; `predict.py` defaults read from it | values now in `MODELS` ([backend.py](../../codes/agent/backend.py)), `Limits` ([runner.py](../../codes/agent/runner.py)), [codes/zaic_asr/config.py](../../codes/zaic_asr/config.py), `predict.py` arguments |
| [ ] | Solution `README` and `training_code/README.md` (no training: state that and how the demonstrations were selected) | guide §6 |
| [ ] | Offline test with the exact organizer commands: `--network none`, read-only `/data`, fresh `/result`, notebook run, `jupyter_submission.jsonl` scores the same as `submission.jsonl` | new script + README note |

## B. Time budget (owner: minhnk7)

| Done | Task | Where |
|---|---|---|
| [x] | One clock from before audio preparation; ASR time deducted from the agent's budget | `SampleBudget`, `run_audio_sample` in [sample_runtime.py](../../codes/agent/sample_runtime.py) |
| [x] | Bounded model waits: a late response is discarded, with no queued retry. Physical GPU cancellation is not implemented; a late generation finishes in the background and its wait is charged to the next sample | [process_rpc.py](../../codes/agent/process_rpc.py), [model_service.py](../../codes/agent/model_service.py) |
| [x] | Executed calls and the state snapshot kept on timeout (no reset, no replay) | coordinator owns `ToolEnv`; tests in `tests/test_sample_runtime.py` |
| [ ] | Measure score and complete latency together on the 200 validation cases **on the target GPU** with the release config (D4–D6) | [codes/evaluation/benchmark_report.py](../../codes/evaluation/benchmark_report.py), [deadline_comparison.py](../../codes/evaluation/deadline_comparison.py) |
| [ ] | If p95 is near 30 s on the target: cap generation length per turn or lower the agent cap; measure, don't guess | `Limits` in [runner.py](../../codes/agent/runner.py) |

Reference: on the laptop with NF4 and the fixed profile, 30 development cases had a median of 14.5 s, p95 of 28.0 s, and 3
model cutoffs. On the public draft (old batch path), 20 of 634 rows exceeded 30 s.

## C. Quality and reproducibility of the agent (owner: minhnk7)

| Done | Task | Where |
|---|---|---|
| [x] | Cause of changed call logs under fixed seeds: timing-selected FLA/Triton kernels, not weights or inputs | `BACKEND_REPEATABILITY.md`, [backend_audit.py](../../codes/agent/backend_audit.py) |
| [x] | Opt-in fixed kernel profile; two-boot probe identical; 30-case integration clean | [kernel_profile.py](../../codes/agent/kernel_profile.py), `configs/kernel_profiles/qwen35-rtx5060-v1.json` |
| [ ] | Repeat the 30-case fixed-profile run after a fresh boot and diff calls/state. This separates model differences from changes in where the deadline cuts a generation | [repeat_probe.py](../../codes/evaluation/repeat_probe.py), `reports/backend-fixed-development-v1/` |
| [x] | Re-establish the 200-case baseline (gold + fresh ASR) with the fixed profile, replacing `agent_validation_baseline_v1` as the reference. Done: gold 35.61 (Nov 9, `reports/policy-ab-v1/gold-baseline`); ASR re-measured with the final configuration (`reports/policy-ab-v1/asr-*`) | [configs/agent_validation_baseline_v1.json](../../configs/agent_validation_baseline_v1.json) |
| [x] | Error analysis of all 200 validation cases, gold text and fresh ASR (done Nov 9: [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md)). Originally scoped to the 121 multi-call validation cases with gold text, separating agent faults from ASR faults (wrong tool, missing call, clarify vs act, ID namespaces, business failures) | `score/samples.jsonl` and `traces.jsonl` under the validation reports; ids in [splits/val_ids.json](../../splits/val_ids.json) |
| [x] | At most two single-factor fixes for the top failure classes (D7), each scored on all 200 cases. Done Nov 10–11: argument policy v1/v2, clarification policy v1/v1.1, GPU memory fix, number hints (35.61 → 43.79 gold); see `archive/agent/ONE_DAY_FIXES.md`. Further fixes: [`AGENT_FIXES.md`](AGENT_FIXES.md) | [prompts.py](../../codes/agent/prompts.py), [guards.py](../../codes/agent/guards.py), [constraints.py](../../codes/agent/constraints.py), [demonstrations.py](../../codes/agent/demonstrations.py) |
| [x] | Capture and verify a target-GPU kernel profile at the chosen precision (D4, D5). Replaced Nov 12 by a load-time warm-up that tunes and pins the kernels on whatever GPU the image runs on (200 cases: same score and speed as the saved laptop profile) | [kernel_profile.py](../../codes/agent/kernel_profile.py) `pin_from_warmup`, [`GPU_RENTAL_SESSION.md`](GPU_RENTAL_SESSION.md) |

## D. ASR (owner: TaAnhQuan)

| Done | Task | Where |
|---|---|---|
| [x] | Done on `asr/recompute-WER` (small-run1 fresh decode: WER 13.22%). Originally: recompute WER for the regenerated `reports/validation-asr-v1` and re-pair the baseline (its recognised-text hash `38992df3…` differs from the recorded `b87d7653…`) | [codes/evaluation/recognition.py](../../codes/evaluation/recognition.py), [codes/agent/prepare_asr.py](../../codes/agent/prepare_asr.py), [codes/agent/recognition.py](../../codes/agent/recognition.py), [configs/agent_validation_baseline_v1.json](../../configs/agent_validation_baseline_v1.json) |
| [x] | Done: small-run1 (LoRA on PhoWhisper-small), validation WER 13.2%. Originally: try to lower WER (about 35% on current and history audio); one change at a time, new output filename per setting. **Hand over by Nov 13** so the agent side can re-measure before the Nov 14 freeze | [codes/zaic_asr/model.py](../../codes/zaic_asr/model.py), [config.py](../../codes/zaic_asr/config.py); reports from [codes/asr_tools/](../../codes/asr_tools/) |
| [ ] | Record the exact PhoWhisper-small parameter count (the report uses about 0.24B) | `ASR.settings()` in [codes/zaic_asr/model.py](../../codes/zaic_asr/model.py) and `configs/mvp.json` |
| [ ] | Expose the resolved HF revision in `ASR.settings()` so the agent worker stops reading the private `_pipe` | `POST_ASR_UPDATE_PLAN.md`, "Boundary and follow-ups" |
| [x] | ASR switched to `vinai/PhoWhisper-medium` (763,857,920 parameters, revision `55a7e3eb…`, Nov 7); old small-model caches deleted | [codes/zaic_asr/config.py](../../codes/zaic_asr/config.py) |
| [ ] | Re-run validation ASR, WER and the agent baseline with the medium model (new output folders) and compare with the small-model numbers | commands in the architecture report section 7 |
| [x] | ASR release model is **small-run1** (PhoWhisper-small + LoRA, beam 5), validation WER 13.2%; hub default stays PhoWhisper-medium. Weights: private HF repo `ZaloAIChallengeTeam/lifemate-phowhisper-small-lora-merged` @ `d54d58d1`, verified against `saved_models/asr/model_manifest.json` | [docs/ASR_ROUND2_FINAL_REPORT.md](../../docs/ASR_ROUND2_FINAL_REPORT.md) |

## E. Submission and sign-off (owner: TaAnhQuan)

| Done | Task |
|---|---|
| [x] | Full pinned Qwen3.5-4B downloaded on the agent member's machine (`.runtime/huggingface`, 11 GB) |
| [ ] | Upload public draft v1 (`reports/agent-public-draft-v1/submission.jsonl`, SHA-256 `abacb556…`) and record the returned score (D8) |
| [ ] | Public v2 from the release image on Nov 14; upload and record the score |
| [ ] | Record image MD5 and output checksums; team sign-off |
| [ ] | Regression run and freeze by November 15; final upload by November 16, 23:59 (UTC+7) |

## Proposed schedule (Nov 9; superseded by the Nov 13 schedule above)

| Date | Work |
|---|---|
| Nov 9–10 | Settle D1–D10. Release mode in `predict.py`, `predict.sh`, notebook, Dockerfile draft, `configs/mvp.json`. Upload v1. Repeat the 30-case fixed-profile run. |
| Nov 10–12 | Fixed-profile 200-case baseline on NF4 (laptop). Error analysis. |
| Later (separate machine, D4) | bf16 vs NF4 on the 200 cases, target kernel profile, two-boot repeatability, timing, Docker run. The precision conclusion goes into `configs/mvp.json` before the final image is built. |
| Nov 12–13 | Two single-factor quality changes on 200 cases. ASR handover (D). |
| Nov 14 | Code/config freeze; build the release image; public v2. |
| Nov 15 | Offline Docker regression with the organizer commands; notebook/`predict.sh` score match; checksums; sign-off. |
| Nov 16 | Upload before 23:59 (UTC+7). |

## Notes on the first version

- It linked `docs/ARCHITECTURE_REPORT.md` and `codes/agent/ollama_backend.py`, and the root README documents
  `infer.py --backend ollama --dev-submission`. None of these are in the repository on `main` or on this branch. They
  may be uncommitted on TaAnhQuan's machine; commit them or remove the references.
