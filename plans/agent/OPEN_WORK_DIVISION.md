# Open work and task division

Written November 6, 2026, from the findings in `docs/ARCHITECTURE_REPORT.md`. Solution freeze: **November 16, 2026, 23:59
(UTC+7)**, at most two solution uploads. Tick boxes as work is finished. Owners are left blank for the team to fill in.

Status today: the pipeline (raw audio, ASR, agent, `ToolEnv`, `submission.jsonl`), the frozen 200-case validation split and the
local scorer all work. Not done: Docker package, hard time budget, a real public score, and quality (local score about 16/100
with fresh ASR against a leaderboard around 95).

## Dependencies between workstreams

- **A (Docker) needs the `time` field and `mvp.json`.** Settle the `time` field format first, because it changes the output.
- **C (non-determinism) should run before comparing any agent or ASR change.** Otherwise run-to-run noise hides real differences.
- Edits under `codes/zaic_asr/` change the code hashes that `codes/agent/asr_worker.py` and `codes/agent/recognition.py` record,
  so earlier recognition runs stop matching. Coordinate ASR changes with whoever owns the agent runs.
- Rules in `CLAUDE.md` apply to every task: no gold text in prompts, no direct `state.json` access, fresh output directories,
  and validation IDs stay out of prompts, examples and tuning.

## A. Release and packaging (owner: ______)

| Done | Task | Where |
|---|---|---|
| [ ] | Confirm the `time` field name, unit (ms) and placement in the Docker guide | [docs/Docker_Guide_ZAC2026_LifeMate.pdf](../../docs/Docker_Guide_ZAC2026_LifeMate.pdf) |
| [ ] | Add `time` to each row and to its validation | row built at [codes/agent/runner.py](../../codes/agent/runner.py) (around line 144); `validate_rows`, `write_results` in [codes/agent/submission.py](../../codes/agent/submission.py) |
| [ ] | `Dockerfile`, `predict.sh`, `predict.py`, notebook, `training_code/README`: **new files, none exist** | repo root; spec is the Docker guide |
| [ ] | Entrypoint reads the mounted split (read-only `/data`) and writes `result/submission.jsonl` | calls [codes/agent/infer.py](../../codes/agent/infer.py) (`main`); split package loaded by [codes/agent/runtime.py](../../codes/agent/runtime.py) |
| [ ] | Bake both pinned environments (ASR Transformers 4.57.1, agent 5.22.1) and the model weights; no first-run downloads | [requirements.txt](../../requirements.txt) |
| [ ] | Run non-root, network off, clean environment, exact organizer invocation | new script plus README note |
| [ ] | Ask the organizers whether the target is the A30 or the RTX 5090, then measure on it | not code |
| [ ] | Create `configs/mvp.json` with model/revision, ASR settings, limits, seed, guard mode and demonstrations hash | values now live in `MODELS` ([codes/agent/backend.py](../../codes/agent/backend.py)), `Limits` ([codes/agent/runner.py](../../codes/agent/runner.py)), [codes/zaic_asr/config.py](../../codes/zaic_asr/config.py) and `infer.py` arguments |

## B. Time budget (owner: ______)

| Done | Task | Where |
|---|---|---|
| [ ] | Start one clock before audio preparation and subtract ASR time from the agent's remaining budget (today the 28 s cap covers the agent only) | `Limits.seconds` and `run_sample` in [codes/agent/runner.py](../../codes/agent/runner.py); `execute_requests` in [codes/agent/infer.py](../../codes/agent/infer.py) |
| [ ] | Make the deadline a hard stop during generation | `generate(..., deadline)` in [codes/agent/backend.py](../../codes/agent/backend.py) and [codes/agent/ollama_backend.py](../../codes/agent/ollama_backend.py) |
| [ ] | Keep executed calls and the state snapshot when a sample times out (no reset, no replay) | runner and `ToolEnv` ownership |
| [ ] | Measure score and complete latency together on the 200 validation cases | [codes/evaluation/benchmark_report.py](../../codes/evaluation/benchmark_report.py) |

Reference: 20 of 634 public-draft rows exceeded 30 s in processing time alone (`plans/PUBLIC_DRAFT_RESULTS.md`).

## C. Quality and reproducibility of the agent (owner: ______)

| Done | Task | Where |
|---|---|---|
| [ ] | Find the cause of changed call logs under fixed seeds (6 of 30 gold, 3 of 30 ASR cases) | deterministic settings and attention kernels in [codes/agent/backend.py](../../codes/agent/backend.py); repeat a run and diff `traces.jsonl` |
| [ ] | Error analysis of the 121 multi-call validation cases with gold text, separating agent faults from ASR faults | `score/samples.jsonl` and `traces.jsonl` under the validation reports; ids in [splits/val_ids.json](../../splits/val_ids.json) |
| [ ] | Fix the most common failure classes (wrong tool, missing call, clarify vs act) in single-factor experiments | [codes/agent/prompts.py](../../codes/agent/prompts.py), [codes/agent/guards.py](../../codes/agent/guards.py), [codes/agent/constraints.py](../../codes/agent/constraints.py), [codes/agent/demonstrations.py](../../codes/agent/demonstrations.py) |
| [ ] | Compare each change against the fixed baseline (gold 35.96, fresh ASR 15.87) under `EXPERIMENT_WORKFLOW.md` | [codes/evaluation/matching.py](../../codes/evaluation/matching.py), [configs/agent_validation_baseline_v1.json](../../configs/agent_validation_baseline_v1.json) |

## D. ASR (owner: ______)

| Done | Task | Where |
|---|---|---|
| [ ] | Recompute WER for the regenerated `reports/validation-asr-v1` and re-pair the baseline (its recognised-text hash `38992df3…` differs from the recorded `b87d7653…`) | [codes/evaluation/recognition.py](../../codes/evaluation/recognition.py), [codes/agent/prepare_asr.py](../../codes/agent/prepare_asr.py), [codes/agent/recognition.py](../../codes/agent/recognition.py), [configs/agent_validation_baseline_v1.json](../../configs/agent_validation_baseline_v1.json) |
| [ ] | Try to lower WER (currently about 35% on current and history audio); one change at a time, new output filename per setting | [codes/zaic_asr/model.py](../../codes/zaic_asr/model.py), [config.py](../../codes/zaic_asr/config.py); reports from [codes/asr_tools/](../../codes/asr_tools/) |
| [x] | ASR switched to `vinai/PhoWhisper-medium` (763,857,920 parameters, revision `55a7e3eb…`, Nov 7); old small-model caches deleted | [codes/zaic_asr/config.py](../../codes/zaic_asr/config.py) |
| [ ] | Re-run validation ASR, WER and the agent baseline with the medium model (new output folders) and compare with the small-model numbers | commands in the architecture report section 7 |

## E. Submission and sign-off (owner: ______)

| Done | Task |
|---|---|
| [ ] | Upload a complete draft (`reports/agent-public-draft-v1/submission.jsonl` or newer) and record the returned score, to calibrate the local scorer (limit: 5 uploads a day) |
| [ ] | Download the full pinned Qwen3.5-4B (about 8 GB) so release-eligible runs can be reproduced on this machine |
| [ ] | Record output checksums and team sign-off |
| [ ] | Regression run and freeze by November 15; final upload by November 16, 23:59 (UTC+7) |
