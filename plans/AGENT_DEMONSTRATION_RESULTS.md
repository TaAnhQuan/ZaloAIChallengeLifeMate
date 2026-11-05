# Training-only tool-use demonstrations — November 5, 2026

## Experiment and ownership

Test whether five complete examples improve task execution over instructions
alone. Keep Qwen3.5 revision, grounded policy, constrained JSON, enforced guards,
30 development IDs, text caches and limits identical to `AGENT_GUARD_RESULTS.md`.
This is agent work; ASR and the teammate's official-style scorer are unchanged.
The inference path remains local and uses one organizer environment per sample.

## Example sources and decisions

The frozen artifact is `configs/agent_demonstrations_v1.json`:

| Source | Behavior |
|---|---|
| `train_0509` | Search contacts, use the relationship to choose the correct Quân, then call |
| `train_0042` | Create the independent alarm, search ambiguous Minh, then ask for contact ID |
| `train_0030` | Look up banking account and beneficiary namespaces before a transfer |
| `train_0440` | Reserve the bicycle identified in supplied history without replaying the search |
| `train_0036` | Finish without tools after the user withdraws a request |

These five IDs and all 30 development IDs must remain outside future held-out
validation. Do not select examples using public-test data or held-out labels.
The examples are selected manually for behavior coverage, not retrieval or
population representativeness. They are fixed across all samples and text modes.

Preparation consumes supplied train calls/results through the explicit train
adapter. It exports request text, sanitized context/history and alternating
action/observation steps, without final state, audio paths or the full tool
catalog. Successful sequences get an explicit finish; clarification terminates
its example. Supplied observations remain intact. Dataset/catalog and exclusion
suite hashes are recorded. No tools or app-state files are used for preparation.

At inference only the static artifact is loaded. The loader checks version,
split, source-ID uniqueness and exclusion, dataset/catalog provenance, action
shape, observations, terminal steps and a 14,000-character example budget.
The actual five examples occupy 5,018 compact JSON characters. They are bounded
training data, not a claim of a fixed token count.

The examples appear in a labeled system-message block, separate from actual
context, schemas and history. Instructions explicitly forbid reusing example
IDs or treating example results as actual observations. The guard receives
only the real sanitized request and real tool results. Current request stays
last. With no artifact supplied, existing prompt content remains unchanged.
Legacy protocol plus demonstrations is rejected.

Before any sample environment is created, the benchmark tokenizes every initial
prompt and reserves 256 output tokens under the existing 16,384-token limit.
It records these counts and the artifact hash/source IDs. The backend continues
to check the context limit on every generation; history and schemas are never
silently truncated. Example packing and token checks occur outside per-sample
timing, like the existing request construction.

## Reproduction

From the repository root, prepare a new artifact once:

```bash
python3 -B -m codes.agent.demonstrations --prepare \
  --source-ids train_0509 train_0042 train_0030 train_0440 train_0036 \
  --output configs/agent_demonstrations_v1.json
```

Preparation refuses to overwrite an existing artifact. Use a new path when
recreating it, then compare hashes. Use the GPU setup from the agent README:

```bash
.runtime/agent-venv/bin/python -B -m codes.agent.benchmark \
  --model qwen3.5 --protocol grounded --constrain-json --guard-mode enforce \
  --demonstrations configs/agent_demonstrations_v1.json \
  --text-mode gold --seconds 120 --output-dir reports/agent-demonstrations-v1/qwen35-gold
.runtime/agent-venv/bin/python -B -m codes.agent.benchmark \
  --model qwen3.5 --protocol grounded --constrain-json --guard-mode enforce \
  --demonstrations configs/agent_demonstrations_v1.json \
  --text-mode cached_asr --seconds 120 --output-dir reports/agent-demonstrations-v1/qwen35-asr
```

Run sequentially on the 8 GB GPU with fresh output directories. The comparison
baseline is the saved guarded run with no demonstrations, not the legacy prompt.
Strict exact-call/state diagnostics are not the organizer's fuzzy score. Timing
excludes ASR/model loading and uses a 120-second development budget, so it does
not establish submission deadline compliance.

## Results and decision

| Configuration | Text | Strict success | State match | Strict call F1 |
|---|---|---:|---:|---:|
| Instructions + guards | Gold | 5/30 | 9/30 | 30.86% |
| Same + five demonstrations | Gold | 6/30 | 10/30 | 35.48% |
| Instructions + guards | ASR | 1/30 | 8/30 | 13.38% |
| Same + five demonstrations | ASR | 3/30 | 10/30 | 22.24% |

Gold gains: `train_0063` (send the requested SMS using history), `train_1335`
(log medication at the inferred time), and `train_0103` (correct clarification).
Gold losses: `train_1706` creates a meeting despite the withdrawn request, and
`train_1436` calls the TV guide for an unsupported watchlist operation.
ASR gains: `train_0606` (no call) and `train_1335` (medication log), with no
strict-success regressions. These IDs describe results, not inference exceptions.

The empty-call baseline is 5/30 in both text modes. Demonstrations exceed it by
one gold case and remain below it with ASR. These small, deliberately developed
training samples do not establish generalization. State matches alone include
wrong read calls and failed writes. This Qwen3.5-only experiment does not establish
a ranking against Qwen3 under the new protocol.

| Configuration | Text | Median | p95 | Maximum | Cases <=28s |
|---|---|---:|---:|---:|---:|
| Instructions + guards | Gold | 10.40s | 26.29s | 27.53s | 30/30 |
| Same + demonstrations | Gold | 14.96s | 34.52s | 50.36s | 26/30 |
| Instructions + guards | ASR | 9.08s | 27.13s | 37.64s | 29/30 |
| Same + demonstrations | ASR | 13.05s | 25.60s | 32.00s | 29/30 |

All six gold successes and all three ASR successes finish within 28 seconds,
excluding ASR processing. Median loop time rises about 44% in both modes. Tail
latency also depends on the selected actions and machine/cache conditions; a
single paired run does not isolate compute overhead from changed behavior.
Peak allocated model memory is 4.42 GiB gold and 4.40 GiB ASR, versus about
4.13 GiB for the saved baseline. These are RTX 5060 Laptop measurements.

All 60 samples reach controller completion, but only the successes above satisfy
the strict task metric. There are zero parse errors, token-cap failures,
execution errors or context overflows. Guards reject two unobserved-reference
proposals with gold text and one with ASR. No failed-write retry blocks occur.
Maximum input tokens across actual generations are 9,345 gold and 9,239 ASR;
initial ranges are 3,744–9,084 and 3,742–9,077 respectively.

Verification recomputed strict metrics and aggregates, matched actual execution
events to exported logs, parsed every generated action, checked context budgets,
and verified all dataset/model/guard/decoding/cache provenance. Backend source
is unchanged from the baseline; manifests record the changed prompt/controller
integration and artifact hash. The two new runs use matching current source
hashes. Full aggregates are in ignored
`reports/agent-demonstrations-v1/comparison.json`.

All **93 repository tests pass** in the agent runtime. Ten new tests cover source
exclusion, split/provenance checks, duplicate IDs, malformed sequences, terminal
clarification, bounded examples, detached payloads, absence of final-state/audio
data, prompt boundaries and example IDs being rejected as actual observations.
The artifact also exactly reproduces from the five supplied source records;
their traces passed the previous gold replay.

Keep demonstrations **opt-in**, with no change to default model, guard mode or
prompt. They are a candidate for audio integration because they improve the
measured ASR-text result, but their latency cost and no-call regressions need
held-out evaluation. The MVP quality gate remains open. Preserve both commands
for comparison rather than treating this experiment as a production freeze.

## Next agent implementation step

Build a one-sample raw-audio smoke path first: transcribe the current request
and all historical user clips through the existing ASR adapter, construct the
sanitized request using original turn indices, run the local agent once, and
export actual calls and the final hash. Use no reference-text fallback. Report
ASR, agent and complete elapsed time, memory and visible failure reasons. Keep
the tested ASR environment working while resolving the agent/ASR dependency split.

Once that works, expose a train/public-test inference CLI with the same optional
demonstration flag, complete coverage checks and production-only export. Public
inference must not use the gold diagnostic adapter or gold replay hashes. Keep
one organizer environment per sample, retain unsuccessful executed calls, and
verify the complete public artifact before calling it a submittable draft.

This is your agent integration work. The other member can independently supply
the official-style scorer and held-out IDs excluding the 30 development cases
and the five example sources. Use those results and end-to-end timing to choose
the final prompt/model configuration; successful export alone is not accuracy.
