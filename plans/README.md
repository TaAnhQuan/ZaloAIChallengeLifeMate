# Plans and findings

Plans are grouped by area. Save new plans as `plans/<area>/<TOPIC>.md` and link them here. Move a plan to `archive/`
once it is finished or superseded, and update links to it.

## Current

- **Plan to the Nov 16 freeze:** [`agent/OPEN_WORK_DIVISION.md`](agent/OPEN_WORK_DIVISION.md): the Nov 13 replan
  (agent work split between both members, rules for parallel A/B runs, schedule), release decisions D1–D10 and the
  workstream checklists.
- **Agent fixes to the Nov 14 freeze:** [`agent/AGENT_FIXES.md`](agent/AGENT_FIXES.md): contact query canonicalisation
  and recovery, release-path settings, date hints, faster JSON constraint, per-request demonstrations (40.45),
  rejected ask-when-ambiguous rule; results table.
- **Rented RTX 3090 session:** [`agent/GPU_RENTAL_SESSION.md`](agent/GPU_RENTAL_SESSION.md): A30-class
  timing and bf16 vs NF4 (decision D4) on the 200 validation cases; scripts in `scripts/rental/`.
- **WSL GPU baseline (T0):** [`agent/WSL_GPU_BASELINE_PLAN.md`](agent/WSL_GPU_BASELINE_PLAN.md): Linux (WSL) environment
  on the RTX 3060, fresh small-run1 validation recognition, kernel profile and the release-settings baseline run
  that Q2/Q3 A/B runs are compared with.
- **Q2 argument conventions v3:** [`agent/Q2_ARGUMENT_CONVENTIONS.md`](agent/Q2_ARGUMENT_CONVENTIONS.md): which optional keys gold keeps
  and when (request-conditional keep/drop rules from the training pool), `configs/argument_policy_v3.json`, A/B result.
- **Q3 free-text arguments:** [`agent/Q3_FREE_TEXT.md`](agent/Q3_FREE_TEXT.md): what the pool says about gold free text,
  the 17 baseline mismatches by kind, rules tried (command-stem strip kept as an opt-in flag, span snapping rejected).
- **Q4 ID selection:** [`agent/Q4_ID_SELECTION.md`](agent/Q4_ID_SELECTION.md): why wrong IDs are the largest argument error, the ranker hint, lookup policy
- **S1 prefix cache:** [`agent/S1_PREFIX_CACHE.md`](agent/S1_PREFIX_CACHE.md): reuse the prompt's KV cache across agent turns to cut the 43 deadline stops (opt-in `--prefix-cache`)
- **Q5 ask when unresolved:** [`agent/Q5_ASK_WHEN_UNRESOLVED.md`](agent/Q5_ASK_WHEN_UNRESOLVED.md): plan only, per-request referent test plus pool gate for the 16 missed clarifications
- **Q6 exclusion check:** [`agent/Q6_EXCLUSION_CHECK.md`](agent/Q6_EXCLUSION_CHECK.md): conditional/exception requests (bills over a limit, lights vs AC, negated fan) cause most extra writes; deterministic check, audit then block
  and consistency check (opt-in flags), pool evidence and the A/B result.
- [`agent/ERROR_ANALYSIS.md`](agent/ERROR_ANALYSIS.md): Nov 9 error analysis of the 200-case baseline: where the
  points go, label conventions, missed clarifications, ASR no-action, latency; fine-tuning go/no-go evidence.
- [`agent/EXPERIMENT_WORKFLOW.md`](agent/EXPERIMENT_WORKFLOW.md): compare fixed baselines and commit implemented
  improvements with measured evidence.
- [`agent/LOCAL_MODEL_SELECTION.md`](agent/LOCAL_MODEL_SELECTION.md) (ASR member): local-first LLM backend selection
  and fail-fast runtime check.
- `PROJECT_LAYOUT.md`: the repository layout, who owns what, and what is still missing.

ASR workstream (`asr/`, TaAnhQuan):

- `asr/HISTORY_ASR.md`: ASR workstream, ownership, output contract, and checks.
- [`asr/ASR_FINETUNE_GUIDE.md`](asr/ASR_FINETUNE_GUIDE.md): step-by-step LoRA fine-tuning of PhoWhisper on the
  training pool (scripts in `training_code/asr_finetune/`); LLM is not trained.
- [`asr/ASR_ROUND2_PLAN.md`](asr/ASR_ROUND2_PLAN.md): round 2 (PhoWhisper-small): critical-slot metrics, label v2, recipe
  sweep on a train-pool dev fold, prompt-conditioning prototype, final retrain; gated phases, reports in `reports/asr/`.
  Superseded in part by the execution plan below (label v2 and prompting dropped).
- [`asr/ASR_ROUND2_EXECUTION_PLAN.md`](asr/ASR_ROUND2_EXECUTION_PLAN.md): round 2 execution: tuned model into the release
  path, ASR ceiling (gold and patched transcripts), cross-fitted transcripts, agent-side number and name parsing,
  gated retraining, final verification; reports in `docs/asr_round2/` (final: `docs/ASR_ROUND2_FINAL_REPORT.md`).
- The upstream index mentions `ASR_TASK1_PUBLIC_HISTORY.md`, `ASR_TASK2_PROVENANCE.md`, `ASR_LIBRARY_PLAN.md` and
  `ASR_HANDOFF_AGENT.md`; those files are not included in commit `1810885`. The available library contract is in
  `codes/zaic_asr/README.md` and `docs/wiki/ASR-Module.md`.

## Archive (finished or superseded)

Agent plans and result records, newest first (`archive/agent/`):

- [`ONE_DAY_FIXES.md`](archive/agent/ONE_DAY_FIXES.md): Nov 10–11 harness fixes (argument policy v2, GPU memory fix,
  clarification v1.1, number hints) and the combined small-run1 measurement (33.75 on ASR text).
- [`SAMPLE_DEADLINE_RUNTIME.md`](archive/agent/SAMPLE_DEADLINE_RUNTIME.md): warm-worker sample budget, timeout
  containment and cross-process output variation.
- [`BACKEND_REPEATABILITY.md`](archive/agent/BACKEND_REPEATABILITY.md): cause of the cross-process variation
  (timing-selected FLA/Triton kernels) and the fixed kernel profile.
- [`PAIRED_VALIDATION_BASELINE.md`](archive/agent/PAIRED_VALIDATION_BASELINE.md): 200-case gold/fresh-ASR baseline.
- [`VERIFIED_ASR_VALIDATION.md`](archive/agent/VERIFIED_ASR_VALIDATION.md): verified fresh recognition for 200 cases /
  651 clips, WER and adapter checks.
- [`SCORING_AND_VALIDATION.md`](archive/agent/SCORING_AND_VALIDATION.md): local approximate scorer and the frozen
  200-case validation split.
- [`POST_ASR_UPDATE_PLAN.md`](archive/agent/POST_ASR_UPDATE_PLAN.md): agent sequence after ASR update `1810885`;
  superseded by `OPEN_WORK_DIVISION.md`.

Earlier agent work, Nov 2–5 (`archive/`):

- [`PUBLIC_DRAFT_RESULTS.md`](archive/PUBLIC_DRAFT_RESULTS.md): complete 634-row public draft, checksum and timing.
- [`AGENT_AUDIO_RESULTS.md`](archive/AGENT_AUDIO_RESULTS.md): raw-WAV ASR/agent runner and timing semantics.
- [`AGENT_DEMONSTRATION_RESULTS.md`](archive/AGENT_DEMONSTRATION_RESULTS.md): training-only examples in the prompt.
- [`AGENT_GUARD_RESULTS.md`](archive/AGENT_GUARD_RESULTS.md): observation guards and failed-write retry controls.
- [`AGENT_PROTOCOL_RESULTS.md`](archive/AGENT_PROTOCOL_RESULTS.md): grounded conversation and constrained JSON.
- [`AGENT_MODEL_COMPARISON.md`](archive/AGENT_MODEL_COMPARISON.md) and
  [`AGENT_MODEL_RESEARCH.md`](archive/AGENT_MODEL_RESEARCH.md): Qwen3 vs Qwen3.5 research and measurements.
- [`AGENT_IMPLEMENTATION.md`](archive/AGENT_IMPLEMENTATION.md): agent implementation phases.
- [`TEAMMATE_MVP.md`](archive/TEAMMATE_MVP.md): the original Nov 2 MVP plan; its "Phase 3" defines the scoring formula.

Exploration (Oct 29):

- `archive/EXPLORATION_PLAN.md`: exploration checklist.
- `archive/FINDINGS_DRAFT.md`: early findings; newer results are in notebook section 20.

Archived documents may mention notebook names, paths and next steps that are out of date. The current notebook is
`notebooks/data_explore_with_asr_result.ipynb`; code is under `codes/`. Use the root README for current commands.
Historical scoring assumptions should be checked against the official competition page rather than treated as rules.
