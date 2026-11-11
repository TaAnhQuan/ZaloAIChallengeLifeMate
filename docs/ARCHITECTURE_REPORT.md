# LifeMate ASR + Agent system: architecture and evaluation report

Report date: November 6, 2026. Repository: `ZaloAIChallenge` (Zalo AI Challenge 2026, LifeMate track).
Audience: an external expert reviewing the architecture, what has been built against the original plan,
and what has been measured so far.

Every number below is taken from the project's own result files (`plans/*.md`, `reports/**/summary.json`,
`configs/agent_validation_baseline_v1.json`) or from runs made in the most recent working session.
The original plan is reproduced in full in **Appendix A**. Where a figure is local and approximate, it is
labelled as such.

---

## 1. Executive summary

**The task.** Input per sample: audio, context, conversation history (with audio), and the installed tool schemas.
Output: one JSON line `{"id", "tool_calls", "state_hash"}`. Score = state-hash gate × tool-call F1 (fuzzy arguments,
token-F1 > 0.6). Constraints: LLM < 5B, total < 6B parameters, context ≤ 16,384, offline, ≤ 30 s per sample,
fixed seeds, pinned revisions.

**What exists.** A complete, working end-to-end pipeline (raw WAV → ASR → LLM agent → organizer `ToolEnv` →
`submission.jsonl`), a frozen validation split with a local approximate scorer, a verified 634-row public draft,
and a thread-safe ASR library. All of Phases 0–5 of the original plan are implemented in some form.

**What is not done.** Phase 6 (Docker package) has not been started. No organizer score for the public draft is
recorded locally. The timing budget is not yet enforced as a hard limit, and nothing has been measured on the target
GPU (NVIDIA A30); all runs used an 8 GB RTX 5060 Laptop GPU. `configs/mvp.json` was never created.

**How well it works.** On the frozen 200-case validation split, the pinned agent (Qwen3.5-4B) reaches a local
approximate score of **35.96 / 100 with gold text** and **15.87 / 100 with fresh ASR text**; the analytical empty-call
baseline is 7.50. The latest local-model validation runs score **16.27** (Ollama `qwen3.5:9b`) and **16.96**
(Ollama `qwen3.5:4b`), in line with the pinned result (section 5.6). For reference, the leaderboard column the team is aiming at shows scores around 95–97. So the
system is structurally complete but its quality is far from competitive. Recognition costs about 20 points and the
agent itself loses most of the rest, especially on multi-call requests (121 of the 200 cases).

---

## 2. The original plan in brief

The plan (`plans/archive/TEAMMATE_MVP.md`, written November 2, reproduced in Appendix A) sets two milestones: a validated
`submission.jsonl` for all 634 public inputs (target Nov 6) and an offline Docker package (Nov 7). Its principles:
build a measurable path first, defer fine-tuning/retrieval/ensembles, use `env.validate` before `env.call`, never let
the model supply `tool_calls` or `state_hash`, keep gold text out of prompts, and keep ASR and agent in separate
modules. Seven phases:

| Phase | Goal |
|---|---|
| 0 | Freeze interfaces, choose one local model, `configs/mvp.json`, get Docker instructions |
| 1 | Execution/export contract with scripted-backend fixtures |
| 2 | Connect the local LLM; solve a small train suite |
| 3 | Frozen train/validation split + local prediction scorer |
| 4 | Live audio integration and the end-to-end 30 s budget |
| 5 | First public submission draft (634 rows) |
| 6 | Offline Docker package and reproduction |

---

## 3. Architecture as built

### 3.1 Data flow

```mermaid
flowchart LR
    D[data/public_test<br/>WAV + context + history + tool schemas] --> P[Preflight<br/>backend choice, weights check]
    P --> A[ASR stage<br/>subprocess, PhoWhisper-small]
    A --> R[Request builder<br/>transcripts + context + schemas + 5 demos]
    R --> C[Controller loop<br/>generate, parse, guard]
    L[LLM backend<br/>Qwen3.5-4B pinned / Ollama dev] <--> C
    C --> E[Organizer ToolEnv<br/>validate, then call]
    E --> C
    E --> S[submission.py<br/>tool_calls + state_hash from env]
    S --> O[submission.jsonl]
    V[Frozen val split<br/>200 train cases] --> B[benchmark.py]
    B --> M[matching.py / score.py<br/>local approximate scorer]
```

The system is a **staged offline batch runner**: the ASR stage runs for all samples in a subprocess, exits (freeing
GPU memory), then the agent stage loads and runs sample by sample. It is not an interactive per-request service.

### 3.2 Components

| Area | Module | Role |
|---|---|---|
| ASR library | `codes/zaic_asr/` | `ASR` class: pinned PhoWhisper-small (`a86b604c…`), greedy, fp16, thread-safe model load and inference lock, content-keyed cache, `warmup()`, `settings()`, explicit `configure_determinism(seed)`. Paths in, text out |
| ASR tools | `codes/asr_tools/` | History/final transcript export with atomic checkpoints and resume, WER and risk-flag reports. Never imported by the library |
| Agent runner | `codes/agent/infer.py` | Raw-audio public/train runner: preflight, ASR subprocess, agent stage, export, manifest and summary |
| ASR bridge | `asr_worker.py`, `prepare_asr.py`, `recognition.py`, `audio_inputs.py` | Runs the library in the ASR venv (Transformers 4.57.1); verifies WAV hashes, history indices and provenance before any agent run |
| Request | `inputs.py`, `prompts.py`, `demonstrations.py` | Sanitised request (no labels, gold text or hashes); grounded system prompt; five fixed training demonstrations |
| LLM | `backend.py`, `ollama_backend.py`, `backend_select.py` | Transformers backend (Qwen3.5-4B, pinned revision, NF4/BF16, constrained JSON). Ollama backend for development only. Selection: local Ollama first, else pinned runtime snapshot, else fail fast |
| Controller | `runner.py`, `runtime.py` | Bounded loop: generate → parse → guard → `env.validate` → `env.call`; 28 s agent cap, 8 executed calls, 12 attempts, 256 tokens/action, 16,384 context |
| Action format | `actions.py`, `constraints.py` | JSON action schema, enforced during decoding with lm-format-enforcer |
| Guards | `guards.py`, `audit_guards.py` | Optional checks: unobserved-reference proposals and stalled failed-write retries are rejected with feedback before execution |
| Export | `submission.py` | Writes `{"id","tool_calls","state_hash"}` from the environment's own log; validates exact ID coverage; preview vs complete |
| Evaluation | `codes/evaluation/{splits,matching,score,benchmark_report,recognition,replay}.py` | Frozen split, one-to-one matcher and scorer, report joining scores with timing, train-only WER, gold replay |
| Demo | `codes/demos/asr_agent/` | LangChain + local Ollama demo exercising the ASR library. Not the solution |

### 3.3 Key design decisions

1. **Two isolated Python environments.** ASR is pinned to Transformers 4.57.1; the agent needs Transformers 5.22.1.
   They are never merged; the agent launches the ASR worker as a subprocess.
2. **The model never supplies the output.** `tool_calls` and `state_hash` come only from
   `env.get_tool_calls()` / `env.get_state_hash()`. Rejected and failed calls are kept in the log.
3. **Constrained JSON decoding.** Format failures dropped from 14 of 60 evaluations to 0 on the same cases.
4. **Release vs development backends.** Only the pinned Transformers backend is `is_production`. A local Ollama
   backend is development-only; the runner refuses a complete export from it unless the explicit
   `--dev-submission` flag is used, which is marked in `summary.json`/`manifest.json` and refused for models of 5B
   parameters or more.
5. **Frozen, leak-checked validation.** 1,310 training-pool, 200 validation and 35 reserved IDs, audio-hash-grouped,
   seed 0. Validation IDs are never used in prompts, examples or tuning.
6. **Provenance everywhere.** Dataset/catalog/source/WAV hashes, model revisions, dependency versions and settings
   are recorded in manifests; runs use fresh output directories and are not resumed or merged.
7. **Batch policy fixed.** Batch 8 reproduces stored transcripts exactly; smaller batches change about 3% of clips,
   so the live rule is one batch per sample with `min(n_clips, 8)`.

### 3.4 Models and parameter accounting

| Model | Role | Parameters | Revision |
|---|---|---:|---|
| `vinai/PhoWhisper-medium` (switched from small on Nov 7) | ASR | 763,857,920 (measured) | `55a7e3eb6c906de891f8f06a107754427dd3be79` |
| `Qwen/Qwen3.5-4B` | LLM (release) | 4,659,865,088 (checkpoint count) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

Total is about 5.42B, under the 6B limit; the LLM is under 5B. **All scores and timings in this report were measured
with PhoWhisper-small (`a86b604c…`, about 0.24B parameters); none has been re-measured with the medium model yet.** Gemma-class `gemma4:e4b` reports 8.0B in Ollama and is therefore not eligible.

---

## 4. Plan versus what was built

### 4.1 Phase by phase

| Phase | Plan | Status | Evidence / gap |
|---|---|---|---|
| 0 | Freeze interfaces, one model, `configs/mvp.json`, Docker instructions | **Mostly done** | Qwen3.5-4B pinned after a Qwen3 comparison; request sanitisation tested; Docker guide PDF obtained (`docs/`). **`configs/mvp.json` not created** (settings live in code and manifests) |
| 1 | Execution/export contract with fixtures | **Done** | One `ToolEnv` per sample, restricted validate/call interface, traces, rejected calls retained, history never replayed |
| 2 | Local LLM, small train suite | **Done, quality gate open** | Real model completes read/write, clarification, no-call and history cases; mock/non-production backend is rejected by the release path. Accuracy on the 30-case suite stayed low (5–6/30 strict with gold text) |
| 3 | Frozen split and scorer | **Done (approximate)** | 1,310 / 200 / 35 split; scorer implements state gate, one-to-one matching, strict fuzzy threshold. Gold self-check scores 100/100 on all 1,545 train cases (3,541 calls). No organizer matcher was available, so equivalence is not proven |
| 4 | Live audio and 30 s budget | **Partly done** | Raw-audio path works with fresh ASR and verified provenance. **The budget is not enforced as a hard limit**: 28 s is a cooperative agent-only cap that does not include ASR time |
| 5 | First public draft, 634 rows | **Done structurally** | `agent-public-draft-v1`: 634 unique IDs, verified; SHA-256 `abacb556…099b`. **No portal acceptance or returned score is recorded locally** |
| 6 | Offline Docker package | **Not started** | No `Dockerfile`, `predict.sh`, `predict.py` or notebook; `/data` layout, `result/submission.jsonl` contract and non-root/network-off run untested |

### 4.2 Release checklist from the plan

| Item | Status |
|---|---|
| Actual local-model inference; no mock backend, oracle fields or answer tables | Met |
| Model/licence/parameter/context constraints recorded | Mostly met (PhoWhisper size approximate) |
| Selected-split package, one environment per sample, actual logs/hashes | Met |
| No direct app-environment reads or history replay | Met |
| Fixed validation IDs, honest score/timing/error report, tests green | Met (approximate scorer) |
| Complete public IDs, validated output, failed calls retained | Met (draft v1) |
| Audio/history handled locally; no training-reference dependency | Met |
| Offline Docker reproduced on a clean environment; target-hardware test | **Not met** |
| Checksums and teammate sign-off | Partly met (checksums yes; sign-off not recorded) |

### 4.3 Work added beyond the plan

- **ASR as a library.** Split into `zaic_asr` (library) and `asr_tools` (data/export), with a content-keyed cache,
  determinism API and a wiki guide (`docs/wiki/ASR-Module.md`).
- **Local model selection.** Ollama-first backend choice in both `benchmark.py` and `infer.py`, a completeness check
  of the Hugging Face snapshot that fails in under a second before ASR runs, a single switch to prefer
  `gemma4:e4b`, and an opt-in `--dev-submission` export.
- **Experiments not in the plan:** Qwen3 vs Qwen3.5, protocol/JSON-constraint study, observation guards,
  training-only demonstrations.
- **Tooling:** combined `requirements.txt`, UTF-8 fixes for Windows, a LangChain demo, an interactive pipeline page
  (`docs/pipeline.html`).

---

## 5. Test and experiment log

### 5.1 Automated tests and gold checks

| Check | Result |
|---|---|
| Unit tests (`python -m unittest discover -s tests`) | **221 run, all pass, 5 skipped** (optional/environment-dependent) |
| Gold replay through organizer tools | 1,545 / 1,545 samples, 3,541 calls |
| Scorer gold self-check | 100 / 100 on 1,545 cases (identity check, not agent accuracy) |
| Guard compatibility audit on gold | 1,278 reference occurrences; 0 successful gold calls blocked, 1 failed gold call blocked |
| ASR history transcription | 3,491 / 3,491 clips, corpus WER 34.22% |
| Verified validation ASR | 200 samples / 651 clips; current-request WER 36.07%, history WER 33.76%, combined 34.89% |

### 5.2 Development experiments (30 train cases, then 200 validation cases)

Strict success = exact call multiset **and** correct final state. The always-empty baseline is 5/30 on the
30-case suite and 7.50/100 on the validation split.

| Experiment | Setup | Result |
|---|---|---|
| Qwen3 vs Qwen3.5 (Nov 3) | 30 cases, gold and cached ASR | Strict success: Qwen3 3/30 gold, 1/30 ASR; Qwen3.5 4/30 gold, 1/30 ASR. No clear winner; Qwen3.5 faster at the tail (p95 27 s vs 66 s gold) |
| Protocol + JSON constraint (Nov 4) | Qwen3.5, grounded prompt | Format/truncation issues 14/60 → 0/60; strict success 5/30 gold, 1/30 ASR |
| Observation guards (Nov 4) | Same, `enforce` mode | No accuracy gain (5/30, 1/30); 3 proposals blocked. Kept optional |
| Demonstrations (Nov 5) | Five fixed train examples | Gold 5 → 6/30, ASR 1 → 3/30 strict; median latency +44% |
| Validation ASR baseline (Nov 5) | 200 frozen cases, pinned Qwen3.5-4B | See 5.3 |
| Public draft v1 (Nov 5) | 634 public rows, raw WAV | Structurally verified; see 5.4 |
| Local-model runs (Nov 6) | Ollama `gemma4:e4b` and `qwen3.5:4b`, public and validation | See 5.5 |

### 5.3 Paired 200-case validation baseline (pinned Qwen3.5-4B, RTX 5060 Laptop)

| Metric | Gold text | Fresh ASR |
|---|---:|---:|
| Local score / 100 | 35.96 | 15.87 |
| Strict successes | 49/200 | 24/200 |
| State matches | 102/200 | 59/200 |
| Empty-call baseline / 100 | 7.50 | 7.50 |
| Agent deadlines | 26 | 12 |
| Within 30 s | 196/200 (agent only) | 190/200 (ASR + agent) |
| p95 / max seconds | 29.4 / 30.9 | 30.1 / 31.8 |

By outcome group (gold → ASR score): no call 73.3 → 80.0; clarification 9.6 → 9.0; single call 50.4 → 28.1;
multiple calls 32.5 → **5.6**. Gold text beats ASR in 59 paired cases, ASR wins in 7, 134 tie.

Reading: recognition accounts for about 20 points, mostly on multi-call requests; the agent also loses a lot even
with perfect text, and clarification handling is weak in both modes. These are local approximate scores on a
model-selection set, not organizer scores.

### 5.4 Public draft v1 (634 rows, pinned Qwen3.5-4B)

Terminations: 538 finish, 30 clarification, 63 agent deadline, 3 call limit. 1,142 executed calls, 148 samples made
no call. ASR median/max 0.85 / 2.59 s; agent median/max 10.35 / 31.19 s; ASR + agent p95 29.53 s, **20 samples above
30 s**. Whole run 2 h 25 m. Peak memory 0.97 GiB (ASR) / 4.43 GiB (agent). Maximum prompt 9,438 tokens.

### 5.5 Runs from the latest session (local Ollama models, not release-eligible)

| Run | Backend | Result |
|---|---|---|
| `agent-public-v3` | Ollama `gemma4:e4b` (8.0B, **above the 5B limit**) | 634-row **preview** only. 257 samples ended on the call limit and 2 on execution errors; wall 3,999 s. Shows this model loops on tool calls |
| `agent-public-dev` | Ollama `qwen3.5:4b` (4.2B, Q4_K_M), `--dev-submission` | 634-row `submission.jsonl`, marked `production_backend: false`, `dev_submission: true`. 403 finish, 214 clarification, 15 call limit, 2 attempt limit; median 4.3 s, max 12.2 s, all within 30 s; wall 3,011 s. Clarification rate (34%) is much higher than draft v1 (5%) |
| `validation-agent-dev` | Ollama `qwen3.5:4b`, fresh ASR (`verified_asr`) | **Local score 16.96 / 100**; 64/200 state matches, 23/200 strict; 413 predicted vs 443 gold calls, 114 matched; no call 46.7, single 28.2, multi 9.9, clarification 16.1 |

The Ollama `qwen3.5:4b` result (16.96) is close to the pinned-Transformers result (15.87), which suggests the local
runtime is a reasonable development proxy, but the two are not the same model or quantisation and are not formally
comparable.

### 5.6 Latest 200-case validation scores, side by side

All rows use the same frozen `splits/val_ids.json` (200 cases), the same fresh-ASR input mode (`verified_asr`),
the grounded protocol, constrained JSON, enforced guards and the five demonstrations. Scores are from the local
approximate scorer (`lifemate-local-approx-v1`), output of `codes.evaluation.benchmark_report`. The empty-call
baseline is 7.50 for every row.

| Run | Model / backend | Local score /100 | State matches | Strict successes | Predicted / matched / gold calls | Median / max seconds (ASR+agent) |
|---|---|---:|---:|---:|---|---|
| Baseline, gold text (Nov 5) | Qwen3.5-4B pinned, Transformers | 35.96 | 102/200 | 49/200 | 441 / – / 443 | agent only: 14.06 / 30.92 |
| Baseline, fresh ASR (Nov 5) | Qwen3.5-4B pinned, Transformers | 15.87 | 59/200 | 24/200 | 328 / – / 443 | 11.01 / 31.85 |
| `reports/my-run/report-ollama` | `qwen3.5:9b` (9.7B), Ollama | **16.27** | 60/200 | 24/200 | 407 / 124 / 443 | 7.19 / 27.83 |
| `reports/validation-agent-dev/report` | `qwen3.5:4b` (4.2B, Q4_K_M), Ollama | **16.96** | 64/200 | 23/200 | 413 / 114 / 443 | 5.43 / 14.24 |

By gold-outcome group (local score /100):

| Group (cases) | Pinned, gold | Pinned, ASR | Ollama 9B, ASR | Ollama 4B, ASR |
|---|---:|---:|---:|---:|
| No call (15) | 73.33 | 80.00 | 73.33 | 46.67 |
| Clarification (26) | 9.62 | 8.97 | 8.85 | 16.10 |
| Single call (38) | 50.44 | 28.07 | 26.32 | 28.25 |
| Multiple calls (121) | 32.45 | 5.57 | 7.63 | 9.92 |

Terminations: Ollama 9B 184 finish / 11 clarification / 4 call limit / 1 execution error; Ollama 4B 158 / 38 / 3 / 1
(pinned fresh-ASR baseline: 177 finish / 10 clarification / 1 call limit).

What the numbers say:

- **Both local runs land on the pinned baseline (15.87), at 16.27 and 16.96.** The differences are 0.4 and 1.1
  points on 200 cases, which is within what one run-to-run change can produce (the project's own repeat runs show
  call logs changing on several cases even with fixed seeds). They should not be read as a model ranking.
- **Model size does not help here.** The 9.7B model scores no better than the 4.2B model, which supports the earlier
  finding that the main losses come from recognition and the agent protocol, not model capacity.
- **Different failure profiles at the same score.** The 4B Ollama model asks for clarification far more often
  (38 vs 11 cases) and loses on no-call cases (46.7 vs 73.3), but does better on clarification and multi-call cases.
  Matched calls are 114 (4B) vs 124 (9B) out of 443 gold calls, so roughly three quarters of gold calls are not
  matched in either run.
- **Latency is lower than the pinned run** (ASR + agent median 5–7 s vs 11 s) because Ollama's quantised runtime is faster on this
  machine; the 9B run stays below 30 s on all 200 cases. This says nothing about the target GPU.
- **None of these is a release score.** Both Ollama runs have `production_backend: false`, and the 9B model is above
  the 5B LLM limit. The relevant release figure remains the pinned Transformers 15.87.
- **Still no organizer score.** Against a leaderboard around 95, every local figure above is roughly 16–17 points.
  The local scorer is an approximation, so how far this transfers to the real public score is unknown until a public
  submission is scored.

One data point to check: `reports/validation-asr-v1` was regenerated on November 6 (its recognised-text SHA-256 is
`38992df3…`, while the baseline record lists `b87d7653…`). The two runs therefore may not have used byte-identical
ASR text. WER for the regenerated file has not been recomputed, so the scores above are not strictly paired with the
November 5 baseline.

---

## 6. Assessment

### 6.1 Strengths

- Clear separation of concerns, and an interface that keeps model output away from `tool_calls`/`state_hash`.
- Strong data-integrity discipline: no gold leakage into prompts, hash-grouped frozen split, provenance on every run,
  no history replay, fresh output directories.
- Honest reporting: every result file states what it does not prove (approximate scorer, no A30 timing).
- A release-versus-development boundary that is enforced in code, with tests.
- Good reproducibility foundations: pinned revisions, fixed seeds, greedy decoding, isolated environments.

### 6.2 Weaknesses and risks

1. **Accuracy.** 15.87–16.96 local points with ASR text against leaderboard scores of roughly 95+. Multi-call
   requests (60% of validation) score under 10. This is the largest gap.
2. **Recognition quality.** Corpus WER is about 35% on both current and history audio with PhoWhisper-small;
   no ASR change has been tried (the plan deferred it).
3. **No organizer feedback.** The scorer is a local approximation, and no public score is on record, so the real gap
   is unknown.
4. **Timing.** The 28 s cap covers the agent only and can be overrun; 20 of 634 public samples (3.2%) exceed 30 s in
   processing time alone, which breaks the stated per-sample limit. Nothing has been measured on an A30.
   The `time` field required by the Docker guide has not been implemented.
5. **Docker missing.** The reproducibility milestone (Phase 6) is not started, and the plan's target hardware
   (A30, from the portal rules) differs from the RTX 5090 32 GB the Docker guide describes. Development used an
   8 GB RTX 5060 Laptop GPU, so neither target has been measured. The organizers should be asked which applies.
6. **Non-determinism.** Two runs with fixed seeds and greedy decoding produced different call logs on 6 of 30 gold
   and 3 of 30 ASR cases. The cause (kernel, batching or cache effects) is not isolated.
7. **Two-environment complexity.** Packaging two pinned Python stacks plus an ASR subprocess in one image is
   non-trivial and untested.
8. **Clarification behaviour.** Over-asking (Ollama run: 34% clarifications) or under-asking both cost points;
   clarification cases score about 9–16.

### 6.3 Recommended next steps (priority order)

1. Obtain a real public score for draft v1 (or any complete draft) to calibrate the local scorer.
2. Build the Docker/entrypoint from the organizer guide, including the `time` field, even before accuracy work.
3. Enforce a complete per-sample time budget (start the clock before audio preparation, hard timeout with preserved
   snapshots) and measure on the target GPU.
4. Run error analysis on the 121 multi-call validation cases with gold text to separate agent faults from ASR faults.
5. Only then consider model/ASR changes, in single-factor experiments, per the plan's "after first draft" section.

---

## 7. Reproducing the main results

```powershell
# Tests
.\.venv\Scripts\python.exe -B -m unittest discover -s tests

# Validation baseline (fresh output directories each time)
.\.runtime\agent-venv\Scripts\python.exe -B -m codes.agent.prepare_asr --split train --ids-file splits\val_ids.json `
  --asr-python .\.runtime\asr-venv\Scripts\python.exe --output-dir reports\validation-asr-v1
.\.runtime\agent-venv\Scripts\python.exe -u -B -m codes.agent.benchmark --model qwen3.5 --backend transformers `
  --suite splits\val_ids.json --protocol grounded --constrain-json --guard-mode enforce `
  --demonstrations configs\agent_demonstrations_v1.json --text-mode verified_asr `
  --recognition-run reports\validation-asr-v1 --seconds 28 --output-dir reports\validation-agent-v1\qwen35-asr
.\.runtime\agent-venv\Scripts\python.exe -B -m codes.evaluation.benchmark_report --run-dir reports\validation-agent-v1\qwen35-asr `
  --ids-file splits\val_ids.json --recognition-run reports\validation-asr-v1 --output-dir reports\validation-agent-v1\asr-report

# Release candidate (needs the full pinned Qwen3.5-4B in .runtime\huggingface)
.\.runtime\agent-venv\Scripts\python.exe -u -B -m codes.agent.infer --split public_test --backend transformers `
  --model qwen3.5 --asr-python .\.runtime\asr-venv\Scripts\python.exe --output-dir reports\agent-public-v4
```

Note: the pinned Qwen3.5-4B weights are currently **not** on the development machine, so release-eligible runs
cannot be reproduced there until they are downloaded (about 8 GB).

---

## Appendix A — Original plan (verbatim): `plans/archive/TEAMMATE_MVP.md`

# Teammate implementation plan: first submittable LifeMate MVP

Written November 2, 2026. Owner: the teammate implementing the agent and scoring.
Baseline commit: `cc7fcd8`. Dates below are proposed targets in Vietnam time.

## Outcome and scope

Deliver a real local-model agent that takes audio, context, history, and installed
tool schemas; executes tools; and produces a valid result for every input sample.

There are two milestones:

1. **First public draft:** a validated `submission.jsonl` covering all 634 current
   public-test inputs, generated by the actual agent. Target: November 6.
2. **Reproducible solution draft:** an offline Docker package that generates the
   result from mounted audio/data with pinned models and configuration. Target:
   November 7. This becomes the foundation for the final solution submission.

Build a complete, measurable path before improving model quality. Fine-tuning,
retrieval, elaborate routers, alternative ASR models, and ensembles are deferred.
An all-empty mock output is useful for testing file mechanics, but does not count
as the working agent MVP. The notebook's 0.487 tool-name proxy is not an MVP score
threshold: it omits arguments and the state gate.

## What already exists

| Asset | Status / how to reuse it |
|---|---|
| `data/` | Organizer kit v3.2.0; 1,545 train and 634 public-test records |
| `codes/evaluation/replay.py` | All 1,545 gold replays pass, covering 3,541 calls |
| `reports/gold-replay/samples.jsonl` | Expected state hashes for train; usable by the training-only scorer |
| `codes/zaic_asr/` | Local PhoWhisper-small adapter and history preparation |
| `asr_output/train_final.jsonl` | Existing recognized final-request text for development |
| `asr_output/train_history.jsonl` + `.meta.json` | All 3,491 train user-history clips; 34.22% corpus WER |
| `reports/history-asr/quality_review.md` | Recognition risks and 22 reviewed comparisons |
| `tests/` | 28 passing unit tests |

Data, generated history transcripts/reports, and model weights are ignored by
Git. Obtain these files from the ASR teammate or regenerate them; pulling the
source commit alone does not supply them. Existing final-request exports lack
the richer history metadata: use them for diagnostics, not as an assumed
bitwise-reproducible replacement for the release ASR path.

Useful existing commands, from the repository root:

```bash
python3 -B -m unittest discover -s tests -v
python3 -B -m codes.evaluation.replay
python3 -B -m codes.asr_tools.history --audit-only
```

## Responsibilities

| Owner | Main files and deliverables |
|---|---|
| Agent teammate | New `codes/agent/`, predicted-call scoring under `codes/evaluation/`, validation splits, agent/submission tests, Docker entrypoint |
| ASR teammate | Existing `codes/zaic_asr/`, transcript artifacts, ASR reports, help connecting audio to the agent |
| Both | Agree on interfaces, dependency/config changes, GPU allocation, and release review |

Keep ASR and agent changes in separate modules. Make a small commit at each
phase gate. Coordinate changes to shared configuration and dependencies.

## Competition constraints that shape the implementation

Verified against the official portal on November 2, 2026:

| Constraint | Required behavior |
|---|---|
| Models | Total parameters <6B; LLM <5B; context <=16,384 tokens. Quantization does not reduce parameter count. |
| Resources | Eligible public data/models predate October 26, 2026; check licences. External teacher services are development-only. |
| Execution | Offline inference, <=30 seconds/sample; target NVIDIA A30, 16-core CPU, 64 GB RAM. |
| State | App data only through organizer tools; never open/copy/parse environment files. One `ToolEnv` per sample; submit every executed call. |
| Test data | Do not create public/private-test labels for training or tuning. |
| Repeatability | Fixed seeds and deterministic decoding; pin model revisions and runtime. |

Source: [LifeMate portal, Rule tab](https://challenge.zalo.ai/portal/lifemate).
Obtain the separately referenced Docker instructions in Phase 0; do not invent
the organizer's entrypoint or exact mounted-directory layout.

## Phase 0 — Freeze the interfaces and choose one local model

Target: November 2. This is the first implementation task.

- [ ] Confirm the existing tests/replay and obtain the generated ASR artifacts.
- [ ] Create `configs/mvp.json`: model ID/revision, ASR revision, backend,
  precision, seed, input/output token budgets, generation-attempt limit, tool-call
  limit, and per-sample deadline.
- [ ] Select one eligible instruction model and verify Vietnamese understanding,
  structured JSON output, logical parameter count, licence, and release date.
  Start with a 2–4B candidate that fits beside ASR; use the current Transformers
  stack unless a measured compatibility/memory issue requires another backend.
- [ ] Record both the developer GPU fit and target A30 requirements. If using
  quantization, prove that its kernels work on the actual GPU before proceeding.
- [ ] Agree on the sanitized request view: `id`, recognized request text,
  context, recognized user-history text, assistant history, and installed schemas.
- [ ] Keep `label`, `audio_text`, transcript `ref`, expected hashes, and debug
  state snapshots outside the inference interface. Gold text may be enabled only
  in an explicit train-only diagnostic mode, which rejects other splits.
- [ ] Obtain the organizer's Docker instructions and record required invocation,
  `/data` layout, output location, and timing definition.

**Decision:** model and precision. Default to one small local model and a simple
in-process backend, not a hosted API or a multi-model search.

**Gate:** a pinned configuration and a model smoke test exist; the request
builder's tests prove that training-only fields cannot reach model messages.

## Phase 1 — Build the execution and export contract using fixtures

Target: November 2–3. Use a scripted backend in tests before involving an LLM.

- [ ] Load records/catalog for exactly one selected split per process. Import
  that split's supplied `zaic_tools`; do not reuse the train package for public
  or private test.
- [ ] Create one `ToolEnv` for a sample and pass a restricted interface exposing
  only `validate` and `call` to the agent. The controller exports the actual call
  log and final hash; the model never supplies either field.
- [ ] Select schemas from `context.installed_apps`, plus `sys.ask_missing_info`.
  Discover tools dynamically from the selected catalog, including unseen apps.
- [ ] Preserve assistant history and pair every historical user transcript with
  its original zero-based history index. History actions are already applied.
- [ ] Write output from `env.get_tool_calls()` and `env.get_state_hash()`:

  ```json
  {"id": "<input id>", "tool_calls": [], "state_hash": "<actual environment hash>"}
  ```

- [ ] Add a separate trace with generated actions, schema-repair attempts,
  actual tool results, termination reason, configuration, and timing. Never
  discard an executed failed call from the submitted log.
- [ ] Cover no-call, read→write, partial action→ask, history-based follow-up,
  rejected call, and business-level `done:false` behavior with fixtures.

**Decision:** use the organizer's `env.validate` before execution rather than
implementing a second schema validator. Validation-only feedback is not an
executed call; a rejected `env.call` is still part of the submission.

**Gate:** fixtures produce correct logs/hashes and valid JSONL. No history replay,
state-file access, environment reset, or placeholder hash occurs.

## Phase 2 — Connect the local LLM and solve a small train suite

Target: November 3. Deliver the first useful vertical slice.

- [ ] Load the model once; use its supported chat template and greedy decoding.
  Request only the next action, for example:

  ```json
  {"action": "call", "name": "contacts.search", "arguments": {"query": "Minh"}}
  ```

  or `{"action":"finish"}`. Use native structured calls if the chosen model
  supports them reliably; retain the same internal action representation.
- [ ] Parse and validate each action. Return validation feedback for bounded
  repair, execute accepted calls, append the actual result, and generate again.
- [ ] Prompt for lookups before selecting identifiers, conditional decisions
  based on results, unsupported requests, and missing information. Allow clear
  independent actions before clarification; finish after `sys.ask_missing_info`.
- [ ] Include current time/timezone/location for value resolution. Weak category
  correlations are not a reason to remove them from the acting agent.
- [ ] Enforce context length with the actual tokenizer, reserving output tokens.
  If history/results exceed the budget, compact redundant messages with an
  explicit tested policy; do not cut JSON strings or identifier lists blindly.
- [ ] Start with bounded defaults such as 8 executed calls, 12 total generation
  attempts, and 256 new tokens per action. These are initial settings, not rules;
  tune only on training validation after observing truncation and timing.
- [ ] Use 20–30 representative labeled train cases for development. Keep labels
  in the test/evaluation harness, never inside the request sent to the model.

**Decision:** all installed schemas versus tool retrieval. Include installed
schemas first; add retrieval only if context or latency measurements require it.

**Gate:** an actual local model completes examples of read/write, clarification,
no-call, and history-dependent behavior. A mock backend must be rejected by the
release command. The agent does not always return an empty list.

## Phase 3 — Establish a frozen development split and prediction score

Target: November 3–4. Keep this focused; do not block the agent on obscure
matching edge cases when the organizer's executable matcher is unavailable.

- [ ] Save fixed train/validation ID lists, initially about 80/20 with seed 0.
  Stratify by outcome where feasible; group exact duplicates. Inspect obvious
  paraphrase leakage and document remaining limits. Do not use validation
  examples in prompts/retrieval/fine-tuning examples.
- [ ] Implement `codes/evaluation/matching.py` and a scoring CLI, preferring the
  organizer matcher if obtainable. Otherwise label the implementation as a local
  approximation of the published specification and document unresolved details.
- [ ] Match tool names and exact non-fuzzy arguments; fuzzy arguments require
  token-F1 **strictly >0.6** after lowercase/NFC. Use one-to-one maximum matching
  so a call cannot be counted twice. Call order is ignored for matching, but
  execution order still determines the state.
- [ ] For nonempty gold, apply the state-hash gate and call F1:
  `P=M/(M+U)`, `R=M/|G|`, with unmatched/rejected submitted calls included in `U`.
  Empty gold scores 1 only for an empty submission. `sys.ask_missing_info` is a
  normal scored call. Final score is 100 times the mean sample score.
- [ ] Reuse expected train hashes from gold-replay reports, checking their
  dataset checksum/kit provenance. The scorer consumes labels separately from
  agent inference; do not run a second trial environment inside an agent attempt.
- [ ] Report state match, state-gated score, call F1, errors/timeouts, and timing
  by outcome. Compare with an always-empty baseline on the same validation IDs.
- [ ] Test duplicate calls, strict fuzzy threshold, Unicode, argument mismatch,
  empty answers, clarification, state mismatch, and a graph where greedy call
  matching misses the maximum number of matches. Resolve argument-key/type/list
  and tokenization details against organizer examples rather than silently
  importing the WER normalizer as the official fuzzy matcher.

Source: [LifeMate portal, Evaluation tab](https://challenge.zalo.ai/portal/lifemate).

**Decision:** use the official executable scorer if available; otherwise report
local-score uncertainty. Do not present the existing tool-name proxy as official.

**Gate:** one repeatable command evaluates saved predictions on fixed IDs, and
the gold self-check attains the expected full score under the implemented rules.

## Phase 4 — Connect live audio and enforce the end-to-end budget

Target: November 4–5. ASR teammate supports this integration.

- [ ] Use the existing `ASR` class for final-request and historical user audio.
  Map recognized history back by `(id, turn_index)`; preserve assistant turns.
  The training-only history-preparation CLI is not the private-test entrypoint.
- [ ] Support explicit development text modes: gold (train diagnostics only),
  cached ASR, and live ASR. The release path must work with no transcript exports,
  train records, reference text, or precomputed answers available.
- [ ] Reuse recognized text only when its audio identity and model/decoding
  provenance match. Do not bake sample-ID→prediction tables into the solution.
- [ ] Preload ASR/LLM once. Count current/history ASR, generation, tool execution,
  and controller overhead in per-sample timing. Record startup separately and
  confirm how the official harness treats it.
- [ ] Use a sample deadline below 30 seconds with serialization margin, e.g.
  28 seconds initially. Generation must have tested cancellation/deadline checks;
  checking the clock only after a blocking generation returns is insufficient.
- [ ] Stop safely at the deadline and retain the last actual calls/hash. Record
  a timeout as a failed sample, not a success. Never reset state or invent a hash;
  a worker failure with no trusted snapshot must fail the release validation.
- [ ] Compare gold versus ASR text on identical validation cases/configuration;
  for a history-specific comparison, hold final-request text fixed. Track name,
  amount, date/time, and correction failures without rewriting raw ASR output.

**Decision:** device placement/precision and context budget. Choose from measured
memory/latency; quantized LLM plus existing ASR is acceptable only after a real
compatibility check. Do not add another ASR model before this gate.

**Gate:** raw-audio inference runs offline, handles an empty cache, stays within
the sample budget on the target hardware or has a clearly documented unverified
target-hardware limitation, and exposes errors rather than hiding them in averages.

## Phase 5 — Generate the first public submission draft

Target: November 6. This is the first submittable milestone.

- [ ] Run the frozen configuration on every public-test input through the real
  agent. Import the public-test tool package in a fresh process. Use the same
  audio/backend path intended for Docker reproduction.
- [ ] Write limited/debug runs as `preview.jsonl`. Only a complete run may be
  named `submission.jsonl`; derive the expected IDs/count from the input file,
  not a numeric ID range or a hardcoded count. Current public test has 634 rows.
- [ ] Validate UTF-8 JSONL, exact ID coverage, uniqueness, required fields,
  call shapes, matching-kit hash format, and absence of NaN/placeholder values.
  A serialized row must equal its execution trace's actual call log and hash.
- [ ] Use organizer validation where available. Inspect failed actual calls
  without removing them. Check representative traces and an independent replay
  check in a separate verification run; do not mutate an agent session to test
  alternatives.
- [ ] Capture source revision, configuration checksum, model revisions,
  dependencies, validation scores, runtime distribution, errors, and output
  checksum in a run manifest. Resume only fully completed records from that
  same run/configuration; never merge the best sample outcomes across runs.
- [ ] Team member reviews the file and uploads the first public draft manually.
  Record portal acceptance and returned score. Keep manual labeling and tuning
  on train/validation; do not construct public-test gold labels.

**Gate:** a 634-row draft passes validation and is accepted by the portal.
Structural acceptance is not a high-quality-score claim; record whether the
agent beats the local empty baseline and improve after obtaining a real baseline.

## Phase 6 — Package and reproduce the solution offline

Target: November 7. Start the Docker skeleton earlier; finish this gate here.

- [ ] Follow the separate Docker instructions obtained in Phase 0. Bake pinned
  weights/tokenizers and runtime dependencies into the image; no first-run
  downloads, hosted services, or access to the developer's model cache.
- [ ] Import the organizer's package from the mounted split rather than baking
  a train-only runtime. Handle the exact `/data` layout: a mounted split directory
  may differ from the local root containing `train/` and `public_test/`. If an
  input-directory alias is needed for `ToolEnv`, point at the mount without
  copying or directly reading environment files.
- [ ] Keep input data read-only, use writable work/output locations, and produce
  the required `result/submission.jsonl`. Test fresh-cache, non-root, network-off
  execution with the exact organizer invocation and compatible GPU runtime.
- [ ] Reproduce results on the same fixed validation/public inputs and report
  any nondeterminism. Verify all sample times, including the maximum, rather
  than relying only on average/p95. Test target A30 behavior before claiming
  hardware compliance; the developer's laptop is not a substitute for this test.
- [ ] Include required source, inference/training instructions or a clear
  pretrained-only training note, dependency/model/data provenance, and checksums.
- [ ] Verify the package on a teammate's clean environment and preserve a known
  working image/configuration before pursuing optional improvements.

**Gate:** offline Docker generates a complete validated result from mounted
audio/data without local transcript files or any external network dependency.
The team now has a reproducible solution draft, not only a leaderboard file.

## Suggested code and command interface

These paths/commands are proposed implementation targets, not existing tools:

```text
codes/agent/{__init__,inputs,backend,runner,submission}.py
codes/evaluation/{matching,score,splits}.py
configs/mvp.json
splits/{train_ids,val_ids}.json
tests/{test_agent,test_matching,test_submission}.py
Dockerfile
```

Combine modules if that keeps the first implementation smaller. Preserve the
existing ASR/replay commands. A minimal new CLI should support:

```bash
# Train diagnostics/evaluation; score command must enforce the fixed val IDs.
python -m codes.agent.runner --data-root data --split train --ids splits/val_ids.json --config configs/mvp.json --text-mode cached_asr --output-dir reports/mvp-val
python -m codes.evaluation.score --data-root data --ids splits/val_ids.json --predictions reports/mvp-val/predictions.jsonl

# Preview cannot be uploaded as a complete submission.
python -m codes.agent.runner --data-root data --split public_test --config configs/mvp.json --text-mode live_asr --limit 10 --output-dir reports/public-preview

# Full release path, using cached weights offline and current split tools.
python -m codes.agent.runner --data-root data --split public_test --config configs/mvp.json --text-mode live_asr --offline --output-dir result
python -m codes.agent.submission --data-root data --split public_test --validate result/submission.jsonl
```

Resolve cache input locations through configuration. Traces/evaluation reports
stay outside the upload file. Docker's exact command depends on its official
instructions; the above local root layout is not an assumed `/data` contract.

## Release checklist

- [ ] Actual local-model inference; no mock backend, oracle fields, or answer tables.
- [ ] Model/release/licence/parameter/context constraints recorded and satisfied.
- [ ] Selected-split package, one environment/sample, actual logs/hashes exported.
- [ ] No direct app-environment reads or history action replay.
- [ ] Fixed validation IDs, honest score/timing/error report, existing tests green.
- [ ] Complete public IDs with validated output; failed calls retained.
- [ ] All audio/history handled locally; no dependency on training references.
- [ ] Offline Docker reproduced on a clean environment; target-hardware test recorded.
- [ ] Model/config/source/output checksums and teammate sign-off recorded.

## After the first draft and official dates

Only after the public draft and offline package exist: prioritize failures by
state-gated score impact, then consider value parsing, compact history, retrieval,
unseen-app validation, or fine-tuning. Make one measured change at a time.
Use November 8–13 for improvements and November 14–15 for freeze/regression.

Official guidance: public submissions are limited to 5/day. The complete solution
is due **November 16, 2026, 23:59 UTC+7**; at most two solution uploads, last one
evaluated. Private test releases **November 20, 09:00 UTC+7**, with results due
**November 23, 23:59 UTC+7**. Run the frozen solution on private test.

Source: [LifeMate portal, Submission Guidance and Rule tabs](https://challenge.zalo.ai/portal/lifemate).
Recheck organizer announcements before freezing or uploading.


---

## Appendix B — Source documents

| Topic | File |
|---|---|
| Original plan | `plans/archive/TEAMMATE_MVP.md` |
| Current sequence after the ASR update | `plans/archive/agent/POST_ASR_UPDATE_PLAN.md` |
| Layout and ownership | `plans/PROJECT_LAYOUT.md` |
| Model research and comparison | `plans/archive/AGENT_MODEL_RESEARCH.md`, `plans/archive/AGENT_MODEL_COMPARISON.md` |
| Protocol, guards, demonstrations | `plans/archive/AGENT_PROTOCOL_RESULTS.md`, `plans/archive/AGENT_GUARD_RESULTS.md`, `plans/archive/AGENT_DEMONSTRATION_RESULTS.md` |
| Raw-audio runner and public draft | `plans/archive/AGENT_AUDIO_RESULTS.md`, `plans/archive/PUBLIC_DRAFT_RESULTS.md` |
| Validation, scorer, baseline | `plans/archive/agent/SCORING_AND_VALIDATION.md`, `plans/archive/agent/VERIFIED_ASR_VALIDATION.md`, `plans/archive/agent/PAIRED_VALIDATION_BASELINE.md` |
| Local model selection | `plans/agent/LOCAL_MODEL_SELECTION.md` |
| ASR module guide | `docs/wiki/ASR-Module.md` |
| Pipeline diagram page | `docs/pipeline.html` |
