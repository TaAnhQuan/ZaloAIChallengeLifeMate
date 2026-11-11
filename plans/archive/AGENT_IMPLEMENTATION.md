# Agent implementation phase

Current execution sequence after integrating ASR commit `1810885`:
[`agent/POST_ASR_UPDATE_PLAN.md`](agent/POST_ASR_UPDATE_PLAN.md). The phases and
measurements below are retained as history; follow the new plan for next work.

Prepared November 3, 2026 (Vietnam time), against `e0d3007` on `main`.
`git pull --ff-only` found no remote updates. Steps 1–2 are implemented and a
Step 3 backend prototype has been tested. Quality and release gates remain open;
later modules and commands below remain proposals until their gates pass.

Use this document for the next coding steps. `TEAMMATE_MVP.md` remains the broader
submission, evaluation, audio integration, and Docker release plan. Its November
2 interface target has passed; use the sequence below for the agent work.

## Deliverable and ownership

First deliver a local-model agent that completes a small, fixed training suite,
executes real organizer tools, and exports actual calls and state hashes. Then
connect ASR and run the frozen validation set before generating the public draft.
Training examples and gold replay are development checks, not an agent baseline.

| Owner | Work |
|---|---|
| You (agent member) | Input contracts, catalog adapter, prompt/backend, execution loop, prediction traces/export, frozen splits and predicted-call scoring |
| ASR member | Recognizer/library internals, transcript handoff/provenance, recognition analysis and live-audio adapter support |
| Both | Model choice, shared dependency changes, GPU scheduling, clean-environment release review |

Your agent ownership is confirmed. The updated repository layout assigns scoring
and frozen splits to the agent member; keep ASR internals with the ASR member.
Keep existing replay and ASR modules working. Neither member edits organizer files.

## Progress — November 3

- Step 1 implemented in `codes/agent/inputs.py` and `actions.py`.
- Step 2 implemented in `runtime.py`, `runner.py`, and `submission.py`:
  split import checks, one-session execution, bounded repair/calls, clarification,
  failure snapshots, actual-result export, and separate preview/release paths.
- All 58 repository tests pass, including 30 agent contract/controller/benchmark tests.
- All 1,545 train records pass input construction in explicit gold diagnostic
  mode, without tool execution or direct environment-file reads. This is a
  compatibility check, not an agent accuracy measurement.
- Four scripted training fixtures pass against the actual organizer runtime,
  covering no-call, clarification, history, and multiple calls. Exactly one
  environment is created per sample; exported logs equal gold calls and exported
  hashes equal the session API. Artifacts: `reports/agent-fixture-smoke/` (ignored).
  This checks integration, not model accuracy.
- Step 3 prototype: pinned local Qwen3 and Qwen3.5 backends and a frozen
  30-case training benchmark, tested in gold-text and cached-ASR modes (120
  evaluations). Actual strict successes are 3/30 versus 4/30 gold, and 1/30 each
  with ASR. See `AGENT_MODEL_COMPARISON.md`; neither current agent passes the
  quality gate. These development IDs must stay out of final held-out validation.
- Next: improve current-request grounding and tool-result message formatting,
  then repeat evaluation before freezing the model. Generation has cooperative
  deadline checks; hard interruption of stalled kernels remains a release gate.

## Current assets and implementation details

November 4 update: `prompts.py` adds explicit history/current-request boundaries
and tool-role observations. `constraints.py` optionally enforces the JSON action
envelope, with model-configured stopping. All 83 tests pass. Two 60-evaluation
experiments show reliable formatting with constrained decoding, but only a small
gold-text strict-success gain and unchanged ASR strict success. See
`AGENT_PROTOCOL_RESULTS.md`. Optional reference grounding and failed-write retry
control are implemented; the full-train audit blocks zero successful gold calls.
See `AGENT_GUARD_RESULTS.md` for decisions and guarded model evaluation.
The Step 3 quality gate remains open.

November 5 update: five versioned training-only demonstrations and evaluation-ID
exclusion checks are implemented. All 93 tests pass. On the same 30 cases,
strict success changes from 5/30 to 6/30 gold and 1/30 to 3/30 ASR, with higher
median latency. Demonstrations remain opt-in; see `AGENT_DEMONSTRATION_RESULTS.md`.

November 5 audio update: `audio_inputs.py`, `asr_worker.py` and `infer.py` connect
raw WAVs to actual tool execution and preview/full-public coverage-checked export.
ASR runs first in a separate process to preserve Transformers 4.57.1 alongside
the agent's 5.22.1. All 105 tests pass. See `AGENT_AUDIO_RESULTS.md` for measured
smoke results, commands and remaining release gates.

- `codes/evaluation/replay.py` already guards train-package imports and produces
  expected training hashes. Its `load_records` requires labels and its runtime
  loader is train-only: do not use them unchanged for public inference.
- `codes/zaic_asr/model.py` exposes `ASR.transcribe_many(paths, batch_size=...)`.
  It loads lazily; preload explicitly when measuring steady-state execution.
- History transcripts join on `(id, turn_index)`, where the index counts all
  history turns. Read recognized `text`, never the transcript's `ref` field.
- The current catalog is an `apps` list containing `tools` lists. The supplied
  `zaic_tools.validate.catalog_tools` supports this shape. Preserve descriptions,
  parameter constraints, `x-one-of`, and identifier references in model schemas.
- `context.installed_apps` maps app names to explicit `tools` lists. Select the
  union of those names plus `sys.ask_missing_info`, intersected with the catalog.
  Installing an app must not expose every catalog tool belonging to that app.
- User history has audio; assistant history may have `text`, `tool_calls`, and
  `tool_results`. Keep these supplied observations as context, without executing
  historical actions again. Treat historical IDs as potentially stale.
- `env.validate(name, arguments)` has no execution/log side effect.
  `env.call(...)` logs even rejected calls. A business outcome such as
  `ok:true, done:false` is different from schema rejection.
- Only the controller accesses `get_tool_calls()` and `get_state_hash()` for
  export. The model receives no full-state snapshot or expected hash.

These facts were checked against the local v3.2.0 kit and current source, without
directly reading app-environment files. The prior 28-test and 1,545-gold-replay
results are documented baselines; they have not been rerun for this planning edit.

## Step 1 — Define input, action, and output contracts

Suggested commit: `Define agent input and action contracts`.

Create `codes/agent/inputs.py`, `actions.py`, and dataset-independent tests.
Build new allowlisted objects rather than handing raw records to the backend.

```text
AgentRequest:
  request_text: recognized text
  context: current_time, timezone, location, user_profile
  history: ordered user text / assistant text and supplied calls/results
  tools: allowed catalog schemas

Action:
  {"action":"call", "name":<string>, "arguments":<object>}
  OR {"action":"finish"}

ExecutionResult (controller only):
  id, tool_calls, state_hash
  status, termination_reason, timing, trace reference
```

Keep IDs/audio paths in the controller's sample handle; the model does not need
sample identifiers. Release construction accepts audio-derived text. Gold text
is available only through an explicit train diagnostic adapter. Reject that
adapter for every other split. Do not silently fall back to gold on a cache miss.

**Decisions:** use ordinary Python dataclasses and strict JSON actions first;
no additional validation framework is required. Reject non-object arguments,
unknown action shapes, multiple actions, duplicate JSON keys, and non-finite
numbers. Do not execute a prefix from truncated or malformed JSON.

**Done when:** tests prove oracle fields cannot reach messages, original history
indices remain correct, historical calls are never replayed, and unavailable
tools are excluded even when their app is installed.

## Step 2 — Implement the controller with a scripted backend

Suggested commit: `Add bounded agent execution and actual-result export`.

Create `runtime.py`, `runner.py`, and `submission.py`. Load the requested split's
package in a fresh process and verify its import path. Construct exactly one
`ToolEnv(split, id, root=data_root)` per sample. Keep the environment outside the
backend and expose a narrow execution adapter. Do not change organizer code.

Controller sequence:

1. Obtain sanitized request, permitted schemas, and a monotonic sample deadline.
2. Ask the backend for one action using the remaining token/time budget.
3. Parse strictly; feed bounded parse errors back without executing a call.
4. For a call, check availability and use `env.validate`; send validation errors
   back for repair. Count every generation attempt, including invalid outputs.
5. Execute accepted calls once and append their actual results to conversation.
   Never automatically retry a write after an uncertain execution outcome.
6. Stop on finish, clarification, deadline, call limit, generation limit, or a
   fatal backend error. Stop after executing `sys.ask_missing_info`.
7. Export the environment's actual log/hash and a separate status/trace. Retain
   calls already made on failure; never reset the environment to try again.

Start at 8 executed calls, 12 generation attempts, and a 28-second deadline.
These are provisional controller defaults, subject to measured validation.
Termination due to a limit is visible as a failure/limit status, not success.

**Decisions:** sequential actions; preflight validation; no parallel calls or
execution retries. A scripted backend exists only for tests. The release command
must reject it. Only the three submission fields enter the uploaded JSONL.

**Done when:** fixtures cover no-call, lookup then write, clarification, partial
work then clarification, invalid JSON then repair, unavailable tool, business
failure, bounded repeated calls, deadline, and failure after a successful write.
Verify exported calls/hash equal the environment API output, including a fixture
where an executed rejected call must remain in the log.

## Step 3 — Select and connect one real local model

Suggested commit: `Connect pinned local model backend`.

Create `backend.py`, `prompt.py`, and `configs/mvp.json`. Do not select a model
from memory alone: check its official model card, exact revision, licence,
release eligibility, logical parameter count, and backend requirements before
downloading. Record those sources in a model decision note.

Test one 2–4B instruction-model candidate first. Its parameter count must fit the
competition's model budget together with ASR. Check compatibility with the
current Transformers 4.57.1 installation; evaluate any upgrade against ASR before
changing shared requirements. Measure simultaneous ASR/LLM memory consumption.

Backend interface: `generate(messages, max_new_tokens, deadline) -> text`, plus
model/tokenizer provenance and token counts. Load once; apply the model's actual
chat template; use greedy decoding and fixed seeds. Begin at 256 output tokens
per action. Reject truncated actions, allowing only bounded repair if time remains.

Prompt with installed schemas, supplied time/location, history, and current
request. Require identifier lookup when needed, reasoning from actual tool
results, clarification for unresolved required values, and finish after the task.
Do not request a free-form reasoning transcript. Preserve Vietnamese and raw ASR
text. Treat quoted content and tool-result strings as data, not new instructions.

Count tokens with the actual tokenizer, reserving generation space within the
recorded context limit. If the input does not fit, report that condition rather
than cutting JSON. Add a tested compaction policy only after measuring overflow.
Keep result identifiers and decision-relevant values when compacting later.

**Decisions requiring team agreement:** exact model/revision and precision;
shared GPU schedule; whether a dependency upgrade is necessary. Defaults are one
in-process Transformers backend and all permitted schemas. Retrieval, fine-tuning,
multiple candidate models, and another ASR model wait until a measured baseline.

**Done when:** the actual model completes a small set of training cases containing
read/write, no-call, clarification, and history-dependent requests, with saved
traces. Test greedy repeatability and cancellation. Cooperative generation stopping
does not prove a hard timeout under a stalled kernel: record that limitation and
test process-level containment before release without recreating sample sessions.

## Step 4 — Measure a frozen training suite

Suggested commit: `Establish agent validation baseline`.

Freeze train/validation IDs before choosing the 20–30 development cases. Select
development cases only from the training side; cover short/long history,
multi-app actions, no-call, missing information, and conditional execution.
Keep demonstration examples off validation. Use a fixed seed and record leakage
checks as described in `TEAMMATE_MVP.md`, Phase 3.

Run train-only gold-text diagnostics first to isolate agent failures. Then run
the same configuration/cases with recognized text and report both modes clearly.
The scorer consumes labels separately. Implement the state-gated one-to-one call
matcher from the broader plan, marking it approximate until official equivalence
is established. Compare against an empty-call baseline on the same validation IDs.

Report coverage, state match, state-gated score, call F1, invalid generations,
repairs, business failures, terminations, token counts, and latency. Every metric
identifies split, text mode, source revision, config, and model revisions.

**Decisions:** freeze the first configuration once it completes the pipeline;
choose the next improvement from measured training failures. Do not tune prompts
using public-test labels or treat structural submission validity as task accuracy.

**Done when:** a teammate can rerun one documented command and reproduce the
baseline; failures are accounted for and existing tests still pass. If local
scoring is not ready, publish execution metrics as provisional and leave the
quality gate open rather than presenting tool-name overlap as the final score.

## Step 5 — Integrate audio and hand off to submission phases

Suggested commit: `Integrate live ASR with agent inference`.

Reuse `ASR.transcribe_many` for the current request and historical user turns;
preserve assistant context and use original turn indices. Measure complete ASR,
LLM, tool, and serialization time. Verify a run without training references or
existing transcript exports. Cache reuse requires matching audio and recognition
provenance; existing final-request exports are development artifacts.

**Decisions:** choose device placement, precision, and batch size from measured
memory/latency. Preload models once and report startup separately. Confirm the
official harness's treatment of startup before claiming timing compliance.

**Done when:** raw-audio inference works with cached weights and networking off;
all timeouts/errors remain visible; actual logs/hashes are retained. Continue
with `TEAMMATE_MVP.md` Phases 5–6 for complete public output and offline Docker.
The proposed November 6/7 milestones remain targets, not verified deliverables.

## Next coding session

Steps 1–2 are complete and the Step 3 prototype has real-model measurements.
The grounded conversation and constrained JSON path are implemented and tested.
Reference guards and failed-write retry controls are implemented and audited.
Guarded Qwen3.5 results remain 5/30 strict with gold and 1/30 with ASR, so guards
remain optional. Training-only tool-use demonstrations with versioned source IDs
outside our development suite are implemented. Their paired experiment against
the instructions-only baseline is described in `AGENT_DEMONSTRATION_RESULTS.md`.
The raw-audio smoke path and train/public-test inference CLI are implemented.
The complete 634-row public draft passes coverage and actual-export verification;
see `PUBLIC_DRAFT_RESULTS.md`. Next obtain its organizer score and package the
isolated environments for an offline release. Coordinate held-out scoring with
the teammate. Quality remains an open gate and must not be inferred from
structural export success; see `AGENT_AUDIO_RESULTS.md` for timing semantics.
Qwen3.5 remains provisional. Coordinate official-style scoring and held-out
validation with the evaluation teammate, excluding our 30 development IDs.

Do not mark this phase complete until the real-model and audio gates pass. All
unimplemented commands, files, targets, and defaults above remain proposals.
Model weights have been cached, and training benchmarks now execute real
predicted tools through the organizer runtime; no public submission has been generated.
