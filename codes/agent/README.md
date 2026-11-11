# Agent development

Contracts and controller use the standard library. Model inference is optional
and uses a separate runtime so the existing ASR installation stays intact.

```bash
python3 -B -m unittest discover -s tests -v
```

## Paired Qwen development benchmark

### Verified validation recognition

Freeze IDs before generation. The current validation selection is
`splits/val_ids.json` (200 cases). Prepare raw-audio recognition in the isolated
ASR environment; no LLM or tool environments are created:

```bash
HF_HOME="$PWD/.runtime/huggingface" HF_HUB_OFFLINE=1 \
  .runtime/agent-venv/bin/python -B -m codes.agent.prepare_asr \
  --split train --ids-file splits/val_ids.json \
  --asr-python .runtime/asr-venv/bin/python \
  --output-dir reports/validation-asr-v1
```

Use a fresh output directory for each new run. The artifact records dataset,
catalog, selection, source, WAV and output hashes, dependency versions and pinned
PhoWhisper revision. Current requests precede historical user clips with original
turn indices; batching is `min(sample_clips, 8)`, seed 0, greedy, cache disabled.
Worker failures retain partial files with failed status and never retry.

`recognition.load_recognition` checks all selected cases and current WAV hashes
before returning sanitized `AgentRequest` objects. Missing text, duplicate IDs,
changed sources, stale hashes, extra `ref` fields and incomplete runs fail before
agent inference. These checks detect mixed/stale local artifacts, not forged
provenance. Source changes require fresh recognition; preserve old reports.

The benchmark accepts the frozen split manifest directly:

```bash
HF_HOME="$PWD/.runtime/huggingface" HF_HUB_OFFLINE=1 \
  .runtime/agent-venv/bin/python -B -m codes.agent.benchmark \
  --model qwen3.5 --suite splits/val_ids.json --protocol grounded \
  --constrain-json --guard-mode enforce \
  --demonstrations configs/agent_demonstrations_v1.json \
  --text-mode verified_asr --recognition-run reports/validation-asr-v1 \
  --seconds 28 --output-dir reports/validation-agent-v1/qwen35-asr
```

Configure the Qwen compiler variables below first. Pair this with the identical
command using `--text-mode gold`, removing `--recognition-run` and choosing a fresh
output path. `--limit N` previews the first N frozen IDs but still validates the
whole recognition artifact. Prebuilt-text benchmark timing excludes ASR;
28 seconds is an agent cap, not proof of the full 30-second competition budget.
`cached_asr` remains explicitly the historical unverified development cache;
`verified_asr` never falls back to it.

Train-only WER diagnostics run separately after recognition:

```bash
python3 -B -m codes.evaluation.recognition \
  --recognition-run reports/validation-asr-v1 --ids-file splits/val_ids.json \
  --output-dir reports/validation-asr-v1-diagnostics
```

This reads reference text only for reporting, after verification, and emits
aggregate WER rather than reference/transcript content. It is not agent scoring.

### Historical development runs

The committed `configs/agent_benchmark_ids.json` freezes 30 training IDs and the
dataset checksum. Six selection groups cover no-call, clarification, single/multi
call, and shorter/longer history. Selection deliberately oversamples particular
behaviors; aggregate scores are exploratory, not estimates of the full dataset.
Do not change IDs or prompts between models. No public-test labels are used.
These IDs are now development examples. The evaluation teammate should exclude
them from the eventual held-out validation split used to assess later tuning.

`backend.py` pins official Qwen3-4B-Instruct-2507 and Qwen3.5-4B revisions. Both
use greedy decoding, no thinking, NF4 double quantization, BF16 compute, SDPA,
16,384 total context tokens, and a 256-token action limit. Qwen3.5 loads its
text-only causal model. Missing pretrained weights reject the run.
Both models force flash SDPA and disable generation compilation. Qwen3.5 can
use the optional `flash-linear-attention` kernels; record the actual kernel path
when interpreting latency. The interrupted unoptimized run is preserved under
`reports/agent-comparison-unoptimized/` and excluded from paired final results.
The interrupted Qwen3.5 reference-path run is under
`reports/agent-comparison-reference/` and also excluded.

FLA requires a working C compiler for Triton's driver extension. This machine
uses a checksum-verified official Zig 0.14.1 compiler, extracted from
`.runtime/zig-0.14.1.tar.xz` onto the faster temporary Linux filesystem. A local
wrapper is `.runtime/bin/cc`. Before Qwen3.5 runs in this environment:

```bash
export CC="$PWD/.runtime/bin/cc"
export TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib
export TRITON_CACHE_DIR=/tmp/zaloai-triton-cache
export ZIG_GLOBAL_CACHE_DIR=/tmp/zaloai-zig-cache
```

The wrapper points into `/tmp/zaloai-agent-compiler/zig-x86_64-linux-0.14.1`;
re-extract the verified archive there if temporary files are cleared. A normal
GCC/Clang installation can replace this portable compiler. These paths are local
WSL setup, not Docker requirements. The original ASR runtime is unchanged.

With weights cached under `.runtime/huggingface`, run from the repository root:

```bash
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3 --protocol legacy --text-mode gold --seconds 120 --output-dir reports/agent-comparison/qwen3-gold
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3 --protocol legacy --text-mode cached_asr --seconds 120 --output-dir reports/agent-comparison/qwen3-asr
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3.5 --protocol legacy --text-mode gold --seconds 120 --output-dir reports/agent-comparison/qwen35-gold
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3.5 --protocol legacy --text-mode cached_asr --seconds 120 --output-dir reports/agent-comparison/qwen35-asr
```

Those commands reproduce the November 3 protocol. The current default is
`--protocol grounded`: Vietnamese execution instructions, compact system schemas,
historical turns marked as already applied, the current request last, and actual
observations sent with the `tool` role. Validation/parse feedback is explicitly
marked as controller feedback. Neither protocol replays history or exposes labels.

The November 4 protocol experiment uses Qwen3.5 on the same frozen IDs:

```bash
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3.5 --protocol grounded --text-mode gold --seconds 120 --output-dir reports/agent-grounding-v2/qwen35-gold
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3.5 --protocol grounded --text-mode cached_asr --seconds 120 --output-dir reports/agent-grounding-v2/qwen35-asr
```

The protocol changes are evaluated together; this experiment cannot attribute
any gain to one individual prompt/formatting change. Use new output paths when
rerunning completed jobs. Protocol and prompt source hashes are recorded in each
new run manifest.

The follow-up uses `--constrain-json` with the same grounded prompt:

```bash
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3.5 --protocol grounded --constrain-json --text-mode gold --seconds 120 --output-dir reports/agent-grounding-json/qwen35-gold
.runtime/agent-venv/bin/python -u -B -m codes.agent.benchmark --model qwen3.5 --protocol grounded --constrain-json --text-mode cached_asr --seconds 120 --output-dir reports/agent-grounding-json/qwen35-asr
```

This optional decoder uses [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer)
to filter generated tokens against the call/finish envelope. Arguments remain
generic JSON objects; organizer validation still checks tool availability and
argument schemas, and the strict parser still rejects malformed/truncated output.
It does not guarantee correct values or task completion. Token/time caps remain.

`constraints.py` uses the public low-level API to support Transformers 5, whose
removed `tokenization_utils` module breaks the library's older convenience bridge.
The vocabulary tree is built once per model; parser state is fresh for each
generation. The allowed end token comes from the model's generation configuration,
which differs from the tokenizer's end token for this Qwen3.5 checkpoint. Both
IDs and the decoder version are recorded in new manifests. Truncated generations
retain their raw output/token IDs in diagnostics and are never executed.

Run jobs sequentially on this 8 GB GPU. Output directories must be fresh. A
`--limit` run is a smoke preview, not a complete benchmark. An alternative suite
can be prepared once with `--prepare --suite <new-path> --size 30`, but comparisons
must use identical frozen suites. Gold mode is explicitly train-only. ASR mode
uses recognized `text` from existing train final/history exports, never `ref`.

Each model/sample has one organizer environment. Evaluation-only expected hashes
come from prior verified gold replay reports with matching dataset provenance.
Historical actions are contextual observations, never replayed by the agent.

Outputs (ignored by Git):

- `manifest.json`: revisions, software, GPU, decoding, dataset/suite/source hashes.
- `traces.jsonl`: generated actions, validation/results, actual calls/hash, status.
- `samples.jsonl`: per-case strict metrics, timings, token counts, and memory.
- `summary.json`: running aggregate, including failure reasons and empty baseline.

`state_match` alone misses incorrect read-only calls. `exact_calls` matches the
multiset of complete calls including exact arguments, so order is ignored and
duplicates count. `strict_calls_and_state` requires both. Strict call F1 is not
the organizer's fuzzy F1 and can penalize acceptable free-text variants. The
planned agent-owned scorer remains the source for official-style scoring; see
`plans/archive/agent/POST_ASR_UPDATE_PLAN.md` for the current ownership and sequence.

The 120-second development budget measures accuracy beyond the competition
deadline. A separate count requires strict success, completed status, and <=28
seconds. Time excludes loading and ASR; cached-ASR mode adds no audio processing
time. Memory is LLM-only. These measurements do not establish A30 compliance,
hard kernel cancellation, or simultaneous ASR/LLM fit. Backend stopping criteria
check time between generation steps; an individual prefill/kernel can overrun.

Both runs perform the same neutral warmup before cases. No examples from the
suite are inserted into prompts. Keep prompt/config changes for a separate
experiment and rerun both models if the comparison protocol changes.

### Observation guards

Add `--guard-mode enforce` to check schema `x-ref` arguments before execution.
`audit` records decisions without changing execution; `off` (default) reproduces
the earlier benchmarks. Each decision is retained in the trace and the mode and
guard source hash are saved in the manifest.

The guard accepts IDs observed in supplied historical results, successful
historical writes, current tool results, or explicit identifier literals in
supplied text. Named collections and explicit reference fields retain namespace
boundaries. It never reads app state. A rejected action receives controller
feedback with observed candidates and available lookup tools, and is not called
or added to the environment's actual log.

An identical unsuccessful write is blocked until a previously unseen result
from a relevant app arrives. Re-reading identical data or querying an unrelated
app does not unlock it. Successful repeated writes remain permitted because
training includes intentional repeated redemptions. Changed arguments are a
new action; this guard cannot establish that they are semantically appropriate.

Run the separate train-only compatibility diagnostic with:

```bash
python3 -B -m codes.agent.audit_guards
```

This consumes supplied gold traces only in the diagnostic harness, without
executing tools or passing labels to inference. On the current dataset it checks
1,545 samples and 1,278 annotated references, blocks zero successful gold calls,
and flags one unsuccessful send using an unseen chat ID. Compatibility is not
model accuracy. Fields lacking `x-ref`, stale IDs, entity disambiguation, and
whether a successful repeated write was intended remain outside this check.

### Training demonstrations

Add `--demonstrations configs/agent_demonstrations_v1.json` to a grounded
benchmark to include five fixed training-only tool-use examples. This is opt-in;
omit the flag to preserve the previous prompt. The artifact records its source
IDs and dataset/catalog hashes. Loading rejects overlap with the entire frozen
evaluation suite, including IDs outside a `--limit` preview. Exclude these five
source IDs from future held-out validation as well.

Examples are explicitly separated from actual observations and never enter the
guard's known-reference sets. Initial token counts are checked before sample
environments are created and saved in the manifest; context overflow still
fails explicitly on later generations. Artifact hash and source IDs are recorded.
See `plans/archive/AGENT_DEMONSTRATION_RESULTS.md` for preparation, sources and results.

### Raw-audio inference

The original `infer.py` stages the entire ASR batch before the agent batch.
`predict.py` adds an experimental per-sample path: preload ASR/LLM in separate
persistent interpreters, then time environment creation, WAV preparation/hashing,
recognition, request construction, agent/tool work and the actual snapshot.
This follows the [current organizer Docker guide](https://dl-challenge.zalo.ai/2026/lifemate_argfzdgert/Docker_Guide_ZAC2026_LifeMate.pdf),
whose sample clock starts before audio reads after model loading.

The development comparison regressed (12.67 to 10.00 local score, strict success
3/30 unchanged). Repeated identical prompts also changed semantic output across
worker boots. This path is not promoted as a quality improvement; see
`plans/archive/agent/SAMPLE_DEADLINE_RUNTIME.md` for the evidence and next investigation.

From the repo root, using the existing Qwen GPU/compiler environment above:

```bash
PYTHONHASHSEED=0 .runtime/agent-venv/bin/python -u -B -m codes.agent.predict \
  --split train --ids-file configs/agent_benchmark_ids.json \
  --asr-python .runtime/asr-venv/bin/python --model qwen3.5 \
  --demonstrations configs/agent_demonstrations_v1.json --guard-mode enforce \
  --budget-mode sample --output-dir reports/deadline-development-v1/sample
```

Defaults: 30s total, 2s snapshot/export reserve, ASR at most 8s from sample start,
agent at most 28s subject to the remaining shared budget. The `legacy` control
uses the identical pipeline but gives the agent its independent cap after ASR;
it is a timing diagnostic. Use a fresh directory for every trial. An existing
empty mounted output directory is also accepted. `--split` may be omitted when
exactly one split/catalog is mounted, including `private_test`.

Workers exchange framed JSON over inherited OS pipes; no networking is required.
The coordinator alone owns ToolEnv. Model waits have deadlines; late responses
are discarded before sending a fresh request, never executed or assigned to a
later sample. Waiting for prior work is charged to the current sample. There is
no automatic inference retry, session reset or history replay. Workers may finish
late GPU work; this does not provide physical GPU cancellation. Organizer calls,
snapshots, filesystem IO and CPU serialization remain synchronous: overruns are
reported, so target-hardware verification is still required.

Unfiltered public/private coverage produces `submission.jsonl`; train/filtered
runs produce `preview.jsonl`. These rows include integer **`time` milliseconds**
alongside `id`, actual `tool_calls` and `state_hash`, as in the current Docker
guide. Separate three-field `predictions.jsonl` and `traces.jsonl` retain scorer
compatibility. Partial failures remain in `checkpoint.jsonl`; missing trustworthy
snapshots block the final artifact. No old public draft or recognition artifact
is overwritten. Existing ASR library/model/decoding remain unchanged.

For an identical-settings development comparison, run both budget modes into
separate directories, then:

```bash
python3 -B -m codes.evaluation.deadline_comparison \
  --before reports/deadline-development-v1/legacy \
  --after reports/deadline-development-v1/sample \
  --ids-file configs/agent_benchmark_ids.json \
  --output-dir reports/deadline-development-v1/comparison
```

This checks source/model/input settings and recognition agreement, scores actual
saved exports and reports quality separately from a local observed-30s timing
gate. It is not the organizer's A30 score.

Historical batch path: `python -B -m codes.agent.infer --help` exposes train/public-test inference from
raw WAVs. Supply `--asr-python .runtime/asr-venv/bin/python` while running the
parent with the agent interpreter. The ASR subprocess finishes before the agent
loads, preserving both tested dependency environments and releasing ASR GPU
memory. Existing transcripts/references are never used as fallback.

Use `--ids <id>` or `--limit <n>` for a preview. A full unfiltered public run
exports `submission.jsonl` only after exact input coverage validation. Every
invocation requires a new output directory and makes no automatic retries.
Actual failed calls remain in logs; missing snapshots block final export.
The agent budget defaults to 28 seconds and does not include ASR. See
`plans/archive/AGENT_AUDIO_RESULTS.md` for complete commands, artifacts and timing limits.

After ASR commit `1810885`, the worker initializes `codes.zaic_asr.ASR` directly,
calls public determinism/warmup/settings APIs, disables memory caching for
measurements, and uses `min(n_clips, batch_size)` for each sample. It no longer
imports the moved history exporter. New manifests include ASR library settings
and source hashes. Keep the ASR and agent dependency environments separate.

### Experimental fixed inference kernels

`predict.py`, `model_service.py` and the development `repeat_probe.py` accept
`--kernel-profile configs/kernel_profiles/qwen35-rtx5060-v1.json`. This opt-in
profile pins existing FLA candidates, preserving hooks and geometry checks,
and rejects incompatible hardware/weights/runtime versions. New unprofiled
autotuning fails the generated action. Default inference remains autotuned.
The RTX 5060 profile is experimental and cannot be used on an A30. See
`plans/archive/agent/BACKEND_REPEATABILITY.md`; verification on two prompts does not
establish task accuracy or general determinism.
