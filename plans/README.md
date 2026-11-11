# Plans and findings

Plans are grouped by area. Save new plans as `plans/<area>/<TOPIC>.md` and link them here.

- **Current plan to the Nov 16 freeze:** [`agent/OPEN_WORK_DIVISION.md`](agent/OPEN_WORK_DIVISION.md) — status,
  release decisions awaiting approval (D1–D10), five workstreams with owners and checklists, and the schedule.
- [`agent/ONE_DAY_FIXES.md`](agent/ONE_DAY_FIXES.md): Nov 10 plan for today's harness fixes (argument policy v2,
  long-prompt kernel profile, clarification v1.1, final ASR measurement) and why 70–80 isn't reachable today.
- [`agent/ERROR_ANALYSIS.md`](agent/ERROR_ANALYSIS.md): Nov 9 error analysis of the 200-case baseline — where the
  points go, label conventions, missed clarifications, ASR no-action, prompt latency; fine-tuning go/no-go evidence.
- [`agent/SAMPLE_DEADLINE_RUNTIME.md`](agent/SAMPLE_DEADLINE_RUNTIME.md): experimental
  warm-worker sample budget, measured timeout containment, development regression
  and confirmed cross-process output variation; next agent investigation.
- [`agent/BACKEND_REPEATABILITY.md`](agent/BACKEND_REPEATABILITY.md): cause of the
  cross-process variation (timing-selected FLA/Triton kernels) and the opt-in fixed
  kernel profile, with the 30-case integration result.
- [`agent/EXPERIMENT_WORKFLOW.md`](agent/EXPERIMENT_WORKFLOW.md): compare fixed
  baselines and commit implemented improvements with measured evidence.

- **Current agent sequence:** [`agent/POST_ASR_UPDATE_PLAN.md`](agent/POST_ASR_UPDATE_PLAN.md)
  — integrated ASR update, compatibility checks, ownership, validation/scoring,
  complete timing budget and release decisions.
- [`agent/SCORING_AND_VALIDATION.md`](agent/SCORING_AND_VALIDATION.md): implemented
  local approximate scorer, frozen 200-case validation, verification and scores
  from historical saved development predictions.
- [`agent/VERIFIED_ASR_VALIDATION.md`](agent/VERIFIED_ASR_VALIDATION.md): verified
  fresh recognition for 200 cases / 651 clips, WER, adapter checks and the next
  paired agent baseline.
- [`agent/PAIRED_VALIDATION_BASELINE.md`](agent/PAIRED_VALIDATION_BASELINE.md):
  completed 200-case gold/fresh-ASR runs, measured quality/timing and the reference
  for future design improvements.
- `PROJECT_LAYOUT.md`: the repository layout, who owns what, and what is still missing.
- `PUBLIC_DRAFT_RESULTS.md`: complete 634-row public draft, checksum, actual-call
  verification, failures, timing and remaining accuracy/release gates.
- `AGENT_AUDIO_RESULTS.md`: raw-WAV ASR/agent runner, isolated environments,
  preview/full-public export commands, timing semantics and smoke validation.
- `AGENT_DEMONSTRATION_RESULTS.md`: November 5 training-only example sources,
  prompt integration, leakage checks and paired development experiment.
- `AGENT_GUARD_RESULTS.md`: reference provenance, failed-write retry controls,
  full-train gold compatibility audit, and guarded model evaluation.
- `AGENT_PROTOCOL_RESULTS.md`: November 4 conversation/JSON-decoding changes,
  verified development results, output reliability, and remaining grounding work.
- `AGENT_MODEL_COMPARISON.md`: measured Qwen3/Qwen3.5 results on 30 shared train
  cases in gold/ASR modes; current evidence and next agent work.
- `AGENT_MODEL_RESEARCH.md`: sourced model comparison, recommended first model,
  candidate revisions, memory considerations, and benchmark acceptance criteria.
- `AGENT_IMPLEMENTATION.md`: next coding steps for agent contracts, execution,
  local-model integration, validation, and audio; includes decisions and gates.
- `TEAMMATE_MVP.md`: agent teammate's phased plan for a first public submission
  and reproducible offline Docker draft; start here for MVP implementation.

ASR workstream (`asr/`):

- `asr/HISTORY_ASR.md`: ASR workstream, ownership, output contract, and checks.
- [`asr/ASR_FINETUNE_GUIDE.md`](asr/ASR_FINETUNE_GUIDE.md): step-by-step LoRA fine-tuning of PhoWhisper on the
  training pool (scripts in `training_code/asr_finetune/`); LLM is not trained.
- [`asr/ASR_ROUND2_PLAN.md`](asr/ASR_ROUND2_PLAN.md): round 2 (PhoWhisper-small): critical-slot metrics, label v2, recipe
  sweep on a train-pool dev fold, prompt-conditioning prototype, final retrain; gated phases, reports in `reports/asr/`.
  Superseded in part by the execution plan below (label v2 and prompting dropped).
- [`asr/ASR_ROUND2_EXECUTION_PLAN.md`](asr/ASR_ROUND2_EXECUTION_PLAN.md): round 2 execution: tuned model into the release
  path, ASR ceiling (gold and patched transcripts), cross-fitted transcripts, agent-side number and name parsing,
  gated retraining, final verification; reports in `docs/asr_round2/` (final: `docs/ASR_ROUND2_FINAL_REPORT.md`).
- The upstream index mentions `ASR_TASK1_PUBLIC_HISTORY.md`,
  `ASR_TASK2_PROVENANCE.md`, `ASR_LIBRARY_PLAN.md` and `ASR_HANDOFF_AGENT.md`;
  those files are not included in commit `1810885`. The available library
  contract is in `codes/zaic_asr/README.md` and `docs/wiki/ASR-Module.md`.

Historical (`archive/`):

- `archive/EXPLORATION_PLAN.md`: exploration checklist dated October 29.
- `archive/FINDINGS_DRAFT.md`: early findings; newer results are in notebook section 20.

The historical documents mention notebook names and paths used before the
reorganization. The current notebook is
`notebooks/data_explore_with_asr_result.ipynb`; code is under `codes/`.
Use the root README for current commands. Historical scoring assumptions should
be checked against the official competition page rather than treated as rules.
