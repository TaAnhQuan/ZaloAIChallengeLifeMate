# Training evaluation

Run from the repository root. `matching.py`, `score.py` and `splits.py` use only
the standard library and never load models, create tool environments, replay
predicted calls or read environment-state files. Existing `replay.py` is a
separate explicit gold-runtime diagnostic and is not invoked by the scorer.

`recognition.py` separately verifies a saved recognition handoff and measures
train-only corpus WER for requests/history. It loads no models or environments.
See `codes/agent/README.md` for the preparation and diagnostic commands. Reference
normalization here is specific to ASR WER and is not the call-matching metric.

## Frozen partitions

`splits/val_ids.json` freezes 200 validation IDs, `train_ids.json` holds the 1,310
remaining training-pool IDs, and `development_ids.json` reserves 35 cases already
used for agent development or demonstrations. Preserve these files unchanged.
`manifest.json` records dataset/catalog/config fingerprints, seed, audio digest,
source hash, partition file hashes and stratification counts.

The generator reads and hashes raw WAVs, groups samples connected by identical
current/history audio, expands development exclusion to entire connected groups,
then selects a seeded stratified validation set. Strata combine label outcome,
history length and primary app group. These label-derived strata are evaluation
metadata, never model input. Current data has 5,036 distinct audio hashes, so all
groups are singletons and largest-remainder quotas are met exactly. For future
duplicate groups the subset-size search keeps groups indivisible; stratification
is heuristic, with actual counts recorded. Impossible exact sizes fail.

To reproduce into a **new** directory (hashing all audio can take minutes):

```bash
python3 -B -m codes.evaluation.splits --size 200 --seed 0 --output-dir splits-reproduction
```

Semantic/paraphrase and speaker leakage are not audited. Global gold replay and
compatibility audits predate freezing; this is a model-selection validation set,
not an independently untouched competition test. Exclude its IDs from further
prompt examples, retrieval and training.

## Local approximate matcher

The [organizer Evaluation tab](https://challenge.zalo.ai/portal/lifemate) specifies
a state-hash gate and per-sample call F1. Calls match one-to-one without using
their order, with exact tool/non-fuzzy values and fuzzy string token-F1 strictly
above 0.6 after lowercase/NFC. Rejected/unmatched submitted calls count against
precision. Fuzzy text does not affect the official state hash.

`matching.py` computes maximum-cardinality bipartite matches, rather than greedy
pairing. The aggregate is 100 times mean state-gated sample F1; strict exact-call
diagnostics remain separately named. Empty/empty call lists have call-F1 1.

This is **`lifemate-local-approx-v1`**, not the organizer executable. Its explicit
choices are whitespace token multisets with punctuation retained, strict JSON
types (1 differs from 1.0 and True), identical argument key sets, ordered arrays,
and a global state gate including empty-gold cases. Empty fuzzy strings match
each other. These unspecified edge choices are not proven official equivalence;
do not import the ASR WER normalizer or silently strip punctuation/accents.
Source retrieval and assumptions are recorded in
`configs/lifemate_scoring_spec.json`. No network access is needed to score.

## Score saved train predictions

`deadline_comparison.py` compares completed `codes.agent.predict` development
runs with identical source/model/input settings and different budget allocation.
It detects changed recognition, scores actual calls and reports full-sample
timing separately from quality. The observed-30s gate is a local diagnostic,
not an organizer score. Commands and the unpromoted first result are in
`plans/archive/agent/SAMPLE_DEADLINE_RUNTIME.md` and `codes/agent/README.md`.

To investigate first-decision variation on reserved development cases without
creating or replaying any ToolEnv sessions:

```bash
PYTHONHASHSEED=0 .runtime/agent-venv/bin/python -u -B -m codes.evaluation.repeat_probe \
  --source-run reports/deadline-development-v1/legacy \
  --asr-python .runtime/asr-venv/bin/python --ids train_1313 train_1621 \
  --boots 2 --repeats 3 --output-dir reports/deadline-repeat-probe-v1
```

Configure the existing Qwen offline/GPU compiler environment first. The probe
uses saved recognized text with current WAV hashes and the fixed demonstrations;
it accepts only reserved development IDs. ASR and LLM stay resident to approximate
the inference setup. It repeats initial messages only, never executes generated
actions and produces no task score or submission. Summary counts are raw-output
counts; inspect canonical actions before interpreting a difference as semantic.
The first probe did confirm semantic argument differences across boots. Never
use this diagnostic's saved text/output as release prediction caches.

For a completed `codes.agent.benchmark` run, extract the actual exported
submissions, verify executed-call/trace agreement and score without creating any
new tool environments:

```bash
python3 -B -m codes.evaluation.benchmark_report \
  --run-dir reports/validation-agent-v1/qwen35-gold \
  --ids-file splits/val_ids.json \
  --output-dir reports/validation-agent-v1/gold-report
```

For `verified_asr`, use its corresponding run/output paths and add
`--recognition-run reports/validation-asr-v1`. The report checks recognition
provenance and joins per-sample ASR/controller time by ID. Gold-text timing remains
agent-only. Both exclude startup/preparation/queueing/export. Reports include
`predictions.jsonl`, `score/{summary.json,samples.jsonl}` and `report.json` with
hashes and timing. Failed executed calls and trustworthy timeout snapshots are
retained; missing snapshots, incomplete runs and scripted-backend traces fail.

```bash
# Pure identity check of gold labels + previously verified hashes, not an agent run.
python3 -B -m codes.evaluation.score --self-check --output-dir reports/scoring-check-gold

# Reproduce a historical development score; use a fresh output directory.
python3 -B -m codes.evaluation.score \
  --predictions reports/scoring-v1/inputs/demonstrations-asr.jsonl \
  --ids-file configs/agent_benchmark_ids.json \
  --traces reports/agent-demonstrations-v1/qwen35-asr/traces.jsonl \
  --output-dir reports/scoring-check-demo-asr
```

For future validation predictions, supply their saved JSONL and
`--ids-file splits/val_ids.json`. Without an ID manifest, predictions must cover
all train IDs. Missing, extra, duplicate or malformed prediction IDs/rows fail;
there is no implicit filling of missing rows. The CLI rejects public-test scoring.
Replay reports must match the train dataset and kit version and contain verified
hashes for every selected ID. Outputs must be new directories outside organizer
data. Generated reports are ignored by Git.

Outputs: `summary.json` with provenance and aggregate/group scores, plus
`samples.jsonl` with matched/unmatched indices and per-case metrics. The optional
`--traces` checks exported-call agreement and reports statuses, limits, controller
timings, parse/guard events and business failures. No trace means status/timing
are unknown, not zero failures. Controller deadlines do not automatically zero
the metric if the saved calls/hash satisfy it; timing compliance is separate.
Scoring does not prove submitted hashes are genuine runtime outputs; organizer
replay remains authoritative.

The empty-call score is computed analytically from empty gold call lists and
valid unchanged-state semantics. No fake hashes/prediction file or second tool
sessions are created. Gold self-check output is explicitly labeled and never
presented as agent accuracy.

See `plans/archive/agent/SCORING_AND_VALIDATION.md` for verification and measured results.

## Audited backend repeatability

Add `--audit` to the development-only `repeat_probe` command to fingerprint
rendered prompts, token IDs, loaded quantized state, prefill logits and actual
FLA/Triton choices. It creates no ToolEnv or submission predictions. Use the
GPU/compiler environment in the agent README. Audited startup allows 600s;
detailed hashing adds overhead to diagnostic timings.

```bash
python3 -B -m codes.evaluation.backend_audit_report \
  --run-dir reports/backend-audit-v1 \
  --output reports/backend-audit-v1/analysis.json

# Capture first-boot settings without comparing task quality.
python3 -B -m codes.evaluation.capture_kernel_profile \
  --run-dir reports/backend-audit-v1 --output /tmp/lifemate-kernel-profile.json
```

Repeat the audited probe into a fresh directory with
`--kernel-profile configs/kernel_profiles/qwen35-rtx5060-v1.json`, then analyze
that run. Profiles validate hardware, loaded weights and runtime settings; the
laptop profile must not be reused on the A30. See
`plans/archive/agent/BACKEND_REPEATABILITY.md` for evidence and remaining gates.
