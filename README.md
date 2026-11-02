# ZaloAIChallenge — LifeMate

Vietnamese speech recognition, dataset exploration, and tool-runtime evaluation.
Run commands from this repository root. Python 3.10+ is required; Python 3.12 is
recommended for the ASR environment.

## Layout

```text
codes/
  zaic_asr/             PhoWhisper wrapper, history transcription, WER/review reports
  evaluation/           Gold replay through the organizer's tools
plans/                  Workstream plans and historical findings
notebooks/              Exploration notebook, including its saved outputs
tests/                  Standard-library unit tests; no dataset/model required
requirements/           Archived dependency snapshot and tested runtime versions
data/                   Organizer kit (ignored; do not modify)
asr_output/             Final-request transcripts and generated history transcripts
reports/                Replay/ASR quality reports (ignored)
.runtime/               Optional local environments, downloads, and model cache (ignored)
pyproject.toml          Current package metadata and optional dependencies
```

The original files have moved: Python packages are now under `codes/`, planning
documents under `plans/`, and the notebook under `notebooks/`. Dataset and saved
transcript paths are unchanged. The notebook accepts kernels launched from the
root or `notebooks/`, then sets its working directory to the repository root.

## Setup and tests

Gold replay, history coverage checks, audit-only mode, and unit tests use only
Python's standard library. Model inference needs the ASR dependencies:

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
`requirements/notebook-original.txt` is an archived environment dump, not the
current installation recipe. The ASR adapter targets Transformers 4.57.1.
The tested Linux/CUDA runtime pins are in
`requirements/asr-runtime-linux-cu128.txt`. When the local runtime from this
session is present, use `.runtime/asr-venv/bin/python` for ASR commands.

## Training-history transcription

```bash
# Enumerate user history turns and check file coverage; no model/download needed.
python3 -B -m codes.zaic_asr.history --dry-run --report-dir reports/history-preflight

# First GPU check: 20 history clips, with separate output/report files.
python -B -m codes.zaic_asr.history --device cuda:0 --batch-size 8 --limit 20 --output asr_output/train_history_smoke.jsonl --report-dir reports/history-asr-smoke

# Full training history. Rerun the same command to resume a checkpoint.
python -B -m codes.zaic_asr.history --device cuda:0 --batch-size 8

# Rebuild WER and review reports without loading the model.
python3 -B -m codes.zaic_asr.history --audit-only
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

The first inference run downloads the model. `HF_HOME` defaults to
`.runtime/huggingface`; set it explicitly to reuse another cache. Add `--offline`
after model files are cached. Decoding is greedy, seeds are fixed, and PyTorch
deterministic algorithms are enabled. A full history-preparation run's time is
not the competition's end-to-end per-sample inference latency.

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

See [the ASR workstream plan](plans/HISTORY_ASR.md) for the teammate handoff and
[the ASR API](codes/zaic_asr/README.md) for individual-file transcription.

## Verified baseline — November 2, 2026

- Training-history ASR: **3,491/3,491 clips**, no empty transcripts, **34.22% corpus WER**.
- Quality review: [findings and limitations](reports/history-asr/quality_review.md),
  22 reviewed comparisons, and a 40-row review queue.
- Resume verified without loading the model; existing final-request transcripts preserved.
- **28 unit tests pass**; gold replay passes **1,545/1,545 samples** (3,541 calls).

Generated data, reports, environments, and model weights are ignored by Git.
