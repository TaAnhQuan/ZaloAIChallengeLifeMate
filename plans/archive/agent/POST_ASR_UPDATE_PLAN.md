# Agent plan after the ASR update

> **November 9:** remaining work, release decisions and the schedule to the
> November 16 freeze now live in [`OPEN_WORK_DIVISION.md`](../../agent/OPEN_WORK_DIVISION.md).
> This file stays as the record of Steps 1–3.

Updated November 5, 2026. This is the current execution sequence for **you, the
agent member**. It supersedes the next-session ordering in the earlier agent
plan; keep earlier reports as historical measurements.

## Source integration and verified state

- [x] Fetch remote updates. `origin/main` remains at `e0d3007`; the ASR update
  is `origin/ASR-module`, commit `1810885`.
- [x] Back up the uncommitted agent work, fast-forward local `main` to `1810885`,
  restore all 38 original work files, and reconcile both README conflicts.
  No agent work was discarded. The restored implementation and frozen split
  were subsequently committed as `b0f629a`; no push was made.
- [x] Replace the worker's removed `codes.zaic_asr.history.make_predictor`
  import with `ASR`, `configure_determinism`, `warmup()` and `settings()` from
  the library. Disable in-memory caching for timing and cap each batch to
  `min(sample_clips, configured_batch_size)`. Record library settings/source hashes.
- [x] Run the combined tests: **147 run, 146 passed, one optional LangChain
  demo test skipped**. Add two regression tests for the library boundary/cache
  settings and per-sample batching.
- [x] Run a real offline ASR-only smoke: two WAVs for `train_0063`, 2.44s of
  recognition, both texts exactly equal to the previous raw-audio smoke. No
  LLM or tool environments were used. This checks compatibility, not accuracy.
- [x] Preserve the 634-row public draft v1 and its checksum unchanged:
  `abacb5561fa1d275de0a09b566140bc071a2b133e974fe9952d996a63f54099b`.

The pre-pull work is also retained in Git's named preservation stash and
`/tmp/zaloai-pre-asr-pull-bqtrouo7/`. Keep these recovery copies to reproduce old
source hashes, including the pre-update public draft verifier.

## What the ASR update changes

| Change | Consequence for the agent |
|---|---|
| `codes/zaic_asr` is the inference library; export/audit moved to `codes/asr_tools` | Import the library in production, never the export helper |
| Same PhoWhisper-small and revision `a86b604…` | No evidence here of a stronger recognizer or improved agent accuracy |
| Public warmup/settings API, explicit process-wide determinism | Initialize deliberately and capture settings in every new run |
| Content-keyed `greedy-v2` cache, optional memory cache | Legacy path/mtime cache lines are not reusable; time with memory/persistent cache disabled |
| Thread-safe load/inference locks | Sharing is safe; GPU inference is serialized, so threads are not the speed strategy |
| Per-sample batch guidance, with measured batch-size text differences | Keep clip order and batching policy fixed in paired experiments |
| New verified export workflow and provenance | Re-establish recognition inputs before making new model comparisons |
| Separate Qwen3.5:9B/Ollama demo | It is not the competition agent and exceeds the LLM size limit; do not adopt its model or dependencies |

The ASR wiki reports roughly **47% text disagreement** between older final-request
exports and its verified exports. That is an upstream report, not a new local
measurement. The verified train/public final exports and public history exports
are **not present locally** after pulling; generated files do not arrive through
Git. The older train-history export is present with its original metadata.

Our prior cached-ASR benchmarks used the legacy final-request export. Preserve
those results as historical comparisons, not the new recognition baseline.
Public draft v1 was generated from raw WAVs, so it did not use that legacy export.
Its agent still used the pre-update worker; do not relabel it as a new-library run.

The ASR weights, precision and decoding remain unchanged. Gold-text agent success
was only 6/30 in the demonstration experiment, so recognition alone cannot
explain the remaining task failures.

## Ownership

| Owner | Work |
|---|---|
| You: agent member | Agent adapter, predicted-call matcher/scorer, frozen validation IDs, prompt/model experiments, total deadline, export and Docker integration |
| Other member: ASR | Recognizer/library internals, transcript export/provenance, recognition error analysis and ASR improvements |
| Both | Interface changes, GPU scheduling, target-hardware measurements and final release checks |

This follows the updated `PROJECT_LAYOUT.md` and `TEAMMATE_MVP.md`, which assign
predicted-call scoring to the agent member. Earlier notes assumed an ASR/evaluation
teammate would supply it; do not leave this dependency unowned. Reassign it only
if you explicitly agree with the other member. No ASR internals were changed here.

## Step 1 — Freeze validation and implement predicted-call scoring

**Implemented.** See `SCORING_AND_VALIDATION.md` for artifacts, verification and
historical development scores. Step 2's recognition preparation and adapter are
implemented; the paired validation baseline is now complete. Step 3 is next.

- [x] `codes/evaluation/splits.py`: freeze a seeded, stratified 200-case train
  validation set; preserve dataset hash, seed and selection method.
- [x] Exclude all 30 IDs in `configs/agent_benchmark_ids.json` and all five
  `configs/agent_demonstrations_v1.json` source IDs. Those 35 cases are development
  data. With 200 validation cases, 1,310 other records remain as the training pool.
- [x] Inspect audio fingerprints for duplicate/shared clips across partitions;
  group connected samples or reject the candidate split rather than leaking
  identical audio between development and validation.
- [x] Freeze `splits/val_ids.json` and `splits/train_ids.json` before selecting new
  examples or changing prompts. Keep validation labels out of prompts and tuning.
- [x] Implement `codes/evaluation/matching.py` and `score.py`, restricted to train:
  state gate, one-to-one call matching with duplicate multiplicity, tool/argument
  matching according to the confirmed organizer contract, and failure accounting.
- [x] Reuse verified expected train hashes only with matching dataset provenance.
  Never pass hashes, labels or snapshots to the inference backend.
- [x] Test reordered/duplicate calls, empty predictions/gold, wrong hashes, wrong
  IDs, numeric types and the specified fuzzy-string normalization/threshold.
  Mark the scorer approximate until equivalence with an official matcher is
  demonstrated. Keep current strict diagnostics separately named.

**Decision:** use 200 validation cases as the default size. If GPU budget requires
a smaller initial sample, use a fixed nested subset of that frozen set, then
score all 200 before freezing the release configuration. Do not reuse the 30-case
development score as validation or claim call-name overlap is the organizer score.

**Gate:** deterministic split manifests, no overlap/leakage, tested metric
semantics, and correct handling of the empty-call baseline. Scoring public test
without labels is not supported.

## Step 2 — Build a verified recognition baseline on those IDs

- [x] Obtain the ASR member's generated exports **with their metadata**, or
  regenerate the selected validation audio with the updated library.
- [x] Prefer the existing sample-oriented worker for the paired agent experiment:
  one current request plus historical user WAVs, original turn indices, fixed
  clip order and `min(n_clips, 8)` batching, cache disabled. Global exporter
  batching is useful for data preparation but can produce slightly different
  fp16 text; do not silently mix policies.
- [x] Extend the benchmark with an explicit verified-recognition input adapter.
  Check complete/unique IDs, audio hashes, indices, revision, seed, versions,
  decoding and batch policy. Consume only recognized `text`, never `ref`.
  `--text-mode verified_asr --recognition-run PATH` uses the new checked handoff.
  `cached_asr` still means the old diagnostic cache path. Whole-selection checks
  apply even when `--limit` selects a preview. Frozen split files need no edits.
- [x] Report WER/disagreements on train only and keep raw recognition unchanged.
  No ID-to-answer caches or transcript exports may be required by the release.
- [x] Run the fixed current agent on gold text and new recognized text on the
  same validation IDs. Include an empty-call baseline and both strict and
  spec-based scores. This separates recognition loss from agent decision errors.

**Decision:** regenerate the selected validation recognition locally unless the
ASR member supplies a provenance-compatible handoff. Do not wait for a full
1,545-case export before testing the agent, and do not silently fall back to
`train_final.jsonl` when the verified artifact is missing.

Completed recognition: **200 samples / 651 clips**, ready and verified. Current
request WER **36.07%**, historical user WER **33.76%**; 99/200 current texts differ
from the old unverified cache. See `VERIFIED_ASR_VALIDATION.md` for artifacts,
checks and limitations. The paired run is complete: gold **35.96/100, 49/200
strict**, fresh ASR **15.87/100, 24/200 strict**. Both use the same fixed agent.
See `PAIRED_VALIDATION_BASELINE.md` and `configs/agent_validation_baseline_v1.json`.

**Gate:** the 200-case baseline is measured and labeled by mode. It is a local
approximate score, not an organizer score or evidence of a design improvement.

## Step 3 — Enforce a complete sample budget and preserve snapshots

November 6 implementation: `SAMPLE_DEADLINE_RUNTIME.md` describes a new
experimental warm-worker path and bounded response waits. Synthetic containment
improved with identical actual snapshots, but the live 30-case development score
regressed from 12.67 to 10.00. No allocation cutoff fired. A repeated-prompt probe
confirmed semantic output differences across worker restarts with identical
messages. **Do not promote the candidate or claim a quality gain.** Backend
repeatability was investigated in `BACKEND_REPEATABILITY.md`: loaded weights and
tokens matched; an opt-in fixed FLA profile removed logit/action variation on
the two-prompt, two-boot probe. Full 30-case integration had no profile errors
and all samples under 30s: local score 12.67/100, strict 3/30, three model
cutoffs. Keep it opt-in. Repeat broader restart checks and inspect agent latency
before the selected 200-case baseline and A30 verification. This is not an
accuracy promotion.

The new validation baseline has **10/200 fresh-ASR samples over 30s** on the
ASR-plus-agent processing measure (p95 30.133s, max 31.849s), with 12 agent
deadlines and one call limit. Use it as the fixed reference for this phase.

Public draft v1 has 63 agent deadlines, 3 call-limit cases and **20 samples over
30s** even under the ASR-plus-agent processing measure. ASR median/max were
0.85s/2.59s; agent median was 10.35s. The remaining latency issue is largely in
agent execution, and a faster cache or extra ASR threads does not fix it.

- [x] Start one wall clock before per-sample audio preparation. Subtract ASR,
  preparation and export reserve from the remaining agent budget.
- [ ] Measure conservative agent caps (for example 24s/26s) on the frozen
  validation set, reporting task score and complete latency together. These
  values are experiments, not established safe defaults.
- [x] Design cancellation with `ToolEnv` owned by the coordinator and only
  sanitized messages sent to the model worker. A timed-out/killed model worker
  must not destroy the only copy of executed calls/state. Snapshot the one
  existing session and retain failures without reset or replay.
  Implemented as bounded response waits with stale-response quarantine; workers
  may finish late GPU work. Blocking organizer calls/IO remain synchronous.
- [x] Confirm official harness initialization/startup handling before replacing
  the staged offline batch runner with a per-request service.
- [x] If needed, keep two persistent processes/environments with ASR and LLM
  models preloaded. Measure concurrent residency first; separate measured peaks
  do not prove simultaneous fit. ASR cannot cancel an in-flight batch.
  Both models stayed resident for the two complete 30-case development runs.

**Decision:** keep Transformers 4.57.1 and 5.22.1 isolated initially. Do not
install the combined ASR/demo `requirements.txt` into the agent environment or
assume the ASR wrapper is tested on Transformers 5. Avoid thread-based GPU
parallelism. Prefer a safe coordinator/model-worker boundary for hard timeouts.

**Gate:** actual per-sample timing under the confirmed harness contract, safe
timeout snapshots and target A30 measurements. Current summed batch-stage times
exclude startup/queueing/preparation and are not proof of timing compliance.

## Step 4 — Choose the model/prompt from controlled validation

- [ ] Test Qwen3 and Qwen3.5 on identical verified recognition, grounded protocol,
  JSON constraints, guards, examples, limits and hardware. Later protocol
  improvements were tested only on Qwen3.5, so legacy results do not rank the
  two models under the current agent.
- [ ] Use the scorer to compare the small planned candidate set. Focus training
  error analysis on cancellation, unsupported requests, incomplete subtasks,
  ID namespaces, message content and business failures.
- [ ] Keep validation records out of new examples, retrieval and training.
  Change one experimental factor at a time and retain source/config hashes.
- [ ] Freeze `configs/mvp.json` with model revisions, ASR settings/batch policy,
  example artifact hash, guard mode and complete budget after the quality and
  timing comparisons. It is a proposed file, not present today.

**Decision:** retain Qwen3.5 + optional demonstrations as a provisional baseline;
neither switch models solely because the ASR API changed nor promote the 9B demo.
Defer fine-tuning and larger architectural changes until scored failures justify
them. All model-size/context/cutoff/offline constraints still apply.

**Gate:** a reproducible validation decision with score, latency, limits and
failure counts. Controller completion and a valid JSONL file are not accuracy.

## Step 5 — Release and public draft v2

- [ ] Keep v1 immutable. Its artifact checksum is still valid. Its saved verifier
  checks pre-update source hashes and will detect the worker change; use the
  preservation stash/backup for historical source verification rather than
  editing its metadata to pretend it ran the new code.
- [ ] Obtain the first organizer score from v1 if not already done. No score
  receipt is present locally, so none is assumed here.
- [ ] Run a fresh public v2 only after a verified code/config/recognition change
  is selected. Require all 634 IDs, actual call logs/hashes, visible failures,
  and an empty-cache raw-WAV path. Never tune using public labels.
- [ ] Build the offline Docker/harness entrypoint with minimal pinned ASR and
  agent environments, cached eligible weights, reproducible seed and no
  notebook/Ollama/demo dependencies. Test the actual target invocation and
  networking-off behavior before calling the release ready.

**Decision:** no automatic full public rerun for this pull. The weight revision
did not change, the adapter smoke agrees, and another 2h25m batch would not
resolve the missing validation score or timing contract.

**Gate:** a scored/configured, coverage-checked draft plus a clean offline
reproduction. Docker and final timing/accuracy gates remain open today.

## Boundary and follow-ups

The worker still inspects the loaded pipeline's private `_pipe` only to verify
the resolved Hugging Face commit. Ask the ASR owner to expose that resolved
revision in public settings before removing this check; do not weaken provenance
merely to avoid a private attribute. Other worker initialization now uses the
public library and no longer depends on data-export tooling.

The upstream plan index names several ASR handoff/checklist documents that are
not included in `1810885`. The available interface is
`codes/zaic_asr/README.md` and `docs/wiki/ASR-Module.md`. Generated verified
exports and any missing handoff documents need a separate handoff or generation.
