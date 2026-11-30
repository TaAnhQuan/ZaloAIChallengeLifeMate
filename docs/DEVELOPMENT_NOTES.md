> **Working notes.** This is the project README as it stood during the competition (early November). It is kept for the command
> reference; parts are outdated. The current overview is the [root README](../README.md).

# ZaloAIChallenge — LifeMate

Vietnamese speech recognition, dataset exploration, and tool-runtime evaluation.
Run commands from this repository root. Python 3.10+ is required; Python 3.12 is
recommended for the ASR environment.

## Open work (as of November 6, 2026)

Freeze deadline: November 16, 23:59 (UTC+7). Full checklist with owners and code locations:
[`plans/agent/OPEN_WORK_DIVISION.md`](plans/agent/OPEN_WORK_DIVISION.md). 

- **A. Release:** Docker package (not started), `time` field in each row, `configs/mvp.json`, A30 vs RTX 5090 question.
- **B. Time budget:** a hard per-sample limit that includes ASR time (20 of 634 public rows exceed 30 s today).
- **C. Agent quality:** local score is about 16/100 with fresh ASR; error analysis of multi-call cases; fixed-seed non-determinism.
- **D. ASR:** WER about 35%; recompute WER for the regenerated validation ASR.
- **E. Submission:** record a real public score, download the pinned Qwen3.5-4B, checksums and sign-off.

## Layout

```text
codes/
  agent/                Local LLM controller, raw-audio runner, actual-result export
  zaic_asr/             ASR library (PhoWhisper wrapper) used by the agent
  asr_tools/            transcript export (history/final), WER/review reports
  demos/asr_agent/      LangChain + local Qwen demo that exercises the ASR library
  evaluation/           Gold replay through the organizer's tools
configs/                Frozen development IDs and training demonstrations; release config planned
splits/                 (planned) frozen train/validation IDs
docs/wiki/              Wiki-style guides (ASR-Module.md)
plans/                  Plans by area: asr/, archive/, TEAMMATE_MVP.md, PROJECT_LAYOUT.md
notebooks/              Exploration notebook, including its saved outputs
tests/                  Unit tests named after the package they cover; no dataset/model required
data/                   Organizer kit (ignored; do not modify)
asr_output/             Final-request transcripts and generated history transcripts
reports/                Replay/ASR quality reports (ignored)
.runtime/               Optional local environments, downloads, and model cache (ignored)
requirements.txt        All pinned dependencies (ASR runtime, notebooks, demo agent)
requirements/           Separate pinned agent benchmark environment
pyproject.toml          Package metadata and optional dependency ranges
```

See `plans/PROJECT_LAYOUT.md` for owners, status and the list of moved commands.
The notebook accepts kernels launched from the root or `notebooks/`, then sets
its working directory to the repository root.

Current work to the Nov 16 freeze is in
[`plans/agent/OPEN_WORK_DIVISION.md`](plans/agent/OPEN_WORK_DIVISION.md). The earlier
sequence after ASR update `1810885` (frozen validation and predicted-call scoring,
verified recognition inputs, sample deadline) is archived in
[the post-ASR plan](plans/archive/agent/POST_ASR_UPDATE_PLAN.md). The worker now uses the ASR library directly.
The combined suite now runs 231 tests in the agent environment (230 pass, one
optional demo test skipped). Tensor fingerprint tests also skip without PyTorch.
ASR and agent retain separate Transformers environments; this update does not
establish an accuracy gain or regenerate the existing public draft.

The [training scorer and frozen partitions](codes/evaluation/README.md) are now
implemented: 200 validation, 1,310 training-pool and 35 reserved development IDs,
with no exact-audio overlap. The scorer is a documented local approximation,
not an organizer score. A fresh-ASR preparation script and verified benchmark
adapter are available; see [commands](codes/agent/README.md#verified-validation-recognition).
Fresh recognition is verified for all 200 cases / 651 clips; see
[recognition results](plans/archive/agent/VERIFIED_ASR_VALIDATION.md).
The [paired 200-case baseline](plans/archive/agent/PAIRED_VALIDATION_BASELINE.md) is now
complete: local scores **35.96/100 gold** and **15.87/100 fresh ASR**, with strict
success **49/200** and **24/200**. These establish a baseline, not a design gain.
An [experimental warm-worker sample runtime](plans/archive/agent/SAMPLE_DEADLINE_RUNTIME.md)
now accounts for the full sample and bounds model waits while preserving actual
tool state. It remains unpromoted: the development score regressed, and a probe
confirmed semantic output variation across worker restarts despite identical
messages. An [audited fixed-kernel profile](plans/archive/agent/BACKEND_REPEATABILITY.md)
now produces identical logits/actions across two fresh workers on both probe
prompts (12 generations). All 30 development cases then ran without profile
errors and within 30 seconds: local score 12.67/100, strict success 3/30, with
three model cutoffs. It remains opt-in and laptop-specific; broader restart
checks, validation and A30 verification precede release. No accuracy gain is claimed.
Existing public artifacts are unchanged.

## Setup and tests

Gold replay, history coverage checks, audit-only mode, and unit tests use only
Python's standard library, apart from optional tensor fingerprint tests requiring
PyTorch. Model inference needs the ASR dependencies:

```bash
python3 -m venv .venv
# Linux/WSL; on Windows activate .venv/Scripts/activate instead.
source .venv/bin/activate

# Install the appropriate PyTorch build for your GPU/CPU first, then:
python -m pip install -e '.[asr]'
# Optional notebook dependencies:
python -m pip install -e '.[notebook]'

python -B -m unittest discover -s tests -v
```

Choose a PyTorch wheel using the [official installation guide](https://pytorch.org/get-started/locally/).
The ASR adapter targets Transformers 4.57.1. Everything (ASR runtime, notebooks,
demo agent) is pinned in one file, `requirements.txt` (tested on Python 3.12 with
CUDA 12.8; Linux-only and Windows-only packages carry platform markers):

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

When the local runtime from this session is present, use `.runtime/asr-venv/bin/python`
for ASR commands.

## Training-history transcription

```bash
# Enumerate user history turns and check file coverage; no model/download needed.
python3 -B -m codes.asr_tools.history --dry-run --report-dir reports/history-preflight

# First GPU check: 20 history clips, with separate output/report files.
python -B -m codes.asr_tools.history --device cuda:0 --batch-size 8 --limit 20 --output asr_output/train_history_smoke.jsonl --report-dir reports/history-asr-smoke

# Full training history. Rerun the same command to resume a checkpoint.
python -B -m codes.asr_tools.history --device cuda:0 --batch-size 8

# Rebuild WER and review reports without loading the model.
python3 -B -m codes.asr_tools.history --audit-only
```

The v3.2.0 kit has 3,491 user-history clips. Only user turns in `train.history`
are transcribed; final requests and assistant turns are excluded. Gold references
are used for evaluation only and never passed to the recognizer. App environment
files and `zaic_tools` are not used by this workstream.

Output: `asr_output/train_history.jsonl`, plus its `.meta.json` provenance file.
Each transcript contains `id`, `kind`, `turn_index`, relative `path`, `ref`, raw
recognized `text`, and an `audio_sha256` checksum. Join with the agent's history
using `(id, turn_index)`. `kind=u0` means history list index 0, not audio filename
suffix `_u0`. Assistant turns also count toward `turn_index`.

Checkpoints are replaced atomically after each completed batch. Resume verifies
dataset/configuration metadata and hashes of previously completed audio. Use a
new output filename when changing model, revision, device, seed, or batch size.
Only one process should write a particular output file. `--limit` counts clips.
Empty recognition results are reported and retried on a subsequent run.

The default report directory is `reports/history-asr/`:

- `manifest.jsonl`: selected audio and references.
- `summary.json` and `README.md`: coverage, corpus WER, and heuristic risk groups.
- `per_clip.jsonl`: per-clip WER and review flags.
- `review_queue.csv`: candidates covering names, amounts, times, negation, and
  corrections; fill its `verdict` and `notes` columns after manual review.

Use a separate report directory for preflight/smoke runs. Report files are
regenerated; keep handwritten review notes in a separate file. Risk flags are
heuristics, not measured semantic accuracy. WER counts digits versus spoken
numbers as errors. Keep raw transcripts unchanged.

ASR model files must already be cached (downloads are a separate step, see
`docs/wiki/ASR-Module.md`). `HF_HOME` defaults to `.runtime/huggingface`; set it
explicitly to reuse another cache. Add `--offline` once model files are cached. Decoding is greedy, seeds are fixed, and PyTorch
deterministic algorithms are enabled. A full history-preparation run's time is
not the competition's end-to-end per-sample inference latency.

## Create submission.jsonl

Full public test, raw audio -> ASR -> agent. Needs the full pinned Qwen3.5-4B in
`.runtime/huggingface` and the agent venv (Transformers 5.22.1). `--backend transformers`
is required: only that backend is release-eligible (a local Ollama model only writes
`preview.jsonl`). Use a fresh `--output-dir` (no resume).

```powershell
$env:PYTHONUTF8="1"; $env:HF_HUB_OFFLINE="1"
.runtime\agent-venv\Scripts\python.exe -u -B -m codes.agent.infer `
  --split public_test --backend transformers --model qwen3.5 `
  --asr-python .runtime\asr-venv\Scripts\python.exe `
  --output-dir reports\agent-public-v3
```

```bash
.runtime/agent-venv/bin/python -u -B -m codes.agent.infer \
  --split public_test --backend transformers --model qwen3.5 \
  --asr-python .runtime/asr-venv/bin/python --output-dir reports/agent-public-v3
```

Development-only variant with a local Ollama model (same file format, **not** a release artifact;
refused for models of 5B parameters or more, so use `qwen3.5:4b`, not `gemma4:e4b` or `qwen3.5:9b`):

```powershell
.\.runtime\agent-venv\Scripts\python.exe -u -B -m codes.agent.infer `
  --split public_test --backend ollama --ollama-model qwen3.5:4b --dev-submission `
  --asr-python .\.runtime\asr-venv\Scripts\python.exe --output-dir reports\agent-public-dev
```

It writes `submission.jsonl` + `traces.jsonl`, with `dev_submission: true` and `production_backend: false`
in `summary.json` and `manifest.json`.

Output: `<output-dir>/submission.jsonl` plus traces, `summary.json`, `manifest.json`.
If `.runtime/asr-venv` does not exist, pass any ASR-capable interpreter (e.g.
`.venv\Scripts\python.exe`). `--limit`/`--ids` runs write only `preview.jsonl`;
`submission.jsonl` needs an unfiltered public run covering all 634 rows. See
`codes/agent/README.md` for the backend choice and checks.

## Gold replay

```bash
python3 -B -m codes.evaluation.replay
python3 -B -m codes.evaluation.replay --limit 20 --output-dir reports/gold-replay-smoke
```

Every labeled train sample gets exactly one train `ToolEnv`; history is already
applied. Checks cover accepted calls, exact gold tool results, the complete call
log, and the final hash of initial state overlaid with `label.final_state`.
Initial/final snapshots use the documented `get_state()` training/debug API;
they must never be inference inputs. No environment files are opened directly
by evaluator code. Organizer packages and files remain unchanged.

Reports: `reports/gold-replay/{summary.json,samples.jsonl}`. Exact state equality
is a separate diagnostic because hashing intentionally ignores some fields.
This validates gold/runtime consistency; it is not prediction scoring or F1.
Each run replaces its reports. Exit codes: `0` all selected samples pass, `1`
replay failures, `2` setup/input errors. Different splits' `zaic_tools` packages
must run in separate Python processes.

See [the ASR workstream plan](plans/asr/HISTORY_ASR.md) for the teammate handoff and
[the ASR library](codes/zaic_asr/README.md) for individual-file transcription and
[the ASR tools](codes/asr_tools/README.md) for transcript export.

## Verified baseline — November 2, 2026

- Training-history ASR: **3,491/3,491 clips**, no empty transcripts, **34.22% corpus WER**.
- Quality review: [findings and limitations](reports/history-asr/quality_review.md),
  22 reviewed comparisons, and a 40-row review queue.
- Resume verified without loading the model; existing final-request transcripts preserved.
- **28 unit tests pass**; gold replay passes **1,545/1,545 samples** (3,541 calls).

Generated data, reports, environments, and model weights are ignored by Git.

## Agent implementation — November 3, 2026

Steps 1–2 are implemented: `codes/agent/inputs.py` builds model-facing inputs from
recognized text and permitted schemas; `actions.py` parses one strict JSON call
or finish action. A separate train-only adapter supports gold-text diagnostics.
Assistant history observations are preserved without executing historical calls.
Input construction succeeds for all 1,545 train records; all 58 unit tests pass.
`runtime.py` loads the selected split's package. `runner.run_sample` uses one
environment, validates actions, bounds repairs/calls, and preserves actual state
and logs after failures. `submission.write_results` exports preview JSONL and
separate traces; complete release output rejects fixture backends and requires
exact input-ID coverage. Four scripted training fixtures also pass against the
organizer runtime. These are integration checks, not an agent accuracy baseline.

The controller calls `backend.generate(messages, max_new_tokens=..., deadline=...)`.
Only model-facing messages reach the backend; it receives no environment object.
Pass a zero-argument `env_factory` binding the split, sample ID, and data root.
Fixture backends require `release=False`; production is the default. The backend
implements cooperative deadline stopping; the controller cannot interrupt a
blocked prefill/kernel. Hard cancellation remains a release requirement.

`backend.py` now connects pinned Qwen3 and Qwen3.5 models, and
`python -m codes.agent.benchmark` runs a training-only comparison. Across 30
shared cases, strict calls-plus-state success was 3/30 versus 4/30 with gold text,
and 1/30 each with cached ASR. Both configurations need quality improvements.
The release audio runner, public submission CLI, and Docker entrypoint remain
future work. See [measured results](plans/archive/AGENT_MODEL_COMPARISON.md),
[benchmark setup](codes/agent/README.md), and
[the agent implementation plan](plans/archive/AGENT_IMPLEMENTATION.md).

## Agent protocol experiment — November 4, 2026

The agent now supports a grounded conversation policy and optional constrained
JSON generation. The current request follows marked historical context; actual
observations use tool messages. The decoder preserves the strict call/finish
contract and uses the model's configured end token.

All **83 tests pass** in the agent runtime. On the same 30 development IDs,
Qwen3.5 strict success changes from 4/30 to 5/30 with gold text and stays 1/30
with cached ASR. The final constrained runs have no format/truncation failures;
semantic tool/argument errors still block the MVP quality gate. Use explicit
`--protocol grounded --constrain-json` for this development configuration.
See [results and limits](plans/archive/AGENT_PROTOCOL_RESULTS.md) and
[commands](codes/agent/README.md).

Optional observation guards now check annotated IDs and prevent identical failed
writes without new relevant observations. The full-train compatibility audit
blocks zero successful gold calls. See the
[guard implementation and evaluation](plans/archive/AGENT_GUARD_RESULTS.md).
Across 60 guarded evaluations, three unobserved references are blocked but strict
success stays 5/30 gold and 1/30 ASR. Guards remain optional; the next experiment
adds training-only tool-use demonstrations.

## Training demonstrations — November 5, 2026

All **93 tests pass**. Five optional training examples improve Qwen3.5 strict
success from 5/30 to 6/30 with gold text and 1/30 to 3/30 with cached ASR, while
increasing median loop time to 14.96s and 13.05s respectively. They remain opt-in;
task quality and end-to-end timing gates remain open.

See [sources, results and next integration step](plans/archive/AGENT_DEMONSTRATION_RESULTS.md).
Example IDs are excluded from development evaluation and must also stay outside
future held-out validation. Examples never supply IDs to the actual-observation
guard. Next is a one-sample raw-audio smoke path, then a public inference CLI.

## Raw-audio runner — November 5, 2026

`codes.agent.infer` now transcribes the current request and historical user
audio in the tested ASR environment, then runs the agent in its own environment.
All **105 tests pass**. Filtered/train runs export previews; an unfiltered public
run requires exact coverage before exporting `submission.jsonl`. Runs use fresh
output directories, retain actual failed calls and make no automatic retries.

See [commands, smoke results and timing limits](plans/archive/AGENT_AUDIO_RESULTS.md).
ASR/agent processing and startup-inclusive wall time are reported separately.
The complete public draft is now generated and verified:
`reports/agent-public-draft-v1/submission.jsonl` contains all 634 input IDs.
It retains 63 deadline-limited and 3 call-limit samples. See
[full draft results and checksum](plans/archive/PUBLIC_DRAFT_RESULTS.md).
Accuracy, complete timing compliance and Docker release remain open.
