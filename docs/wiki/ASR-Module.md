# ASR module guide

Speech recognition for the LifeMate project, using `vinai/PhoWhisper-medium`.
Updated November 5, 2026. Run every command from the repository root.

## 1. What is in the ASR module

| Package | Role | Who uses it |
|---|---|---|
| `codes/zaic_asr/` | The **library**: audio paths in, text out. Thread-safe, cached by audio content, pinned model revision | the agent, the demo, the export tools |
| `codes/asr_tools/` | **Tools** for data exploration: export transcripts with fingerprints, audit them, compute WER | the ASR owner |
| `codes/demos/asr_agent/` | A **demo**: a LangChain agent with a local Qwen that calls the library | testing only |

The library never imports the tools. The agent uses only the library.

```text
audio .wav --> ASR (codes/zaic_asr) --> text --> agent (colleague)
                    ^
                    |  uses
          codes/asr_tools/history.py  --> asr_output/*.jsonl  (development cache, never shipped)
```

## 2. Install

Python 3.12 and the project venv (`.venv`). Pinned stack that is known to work:

| Package | Version | Why |
|---|---|---|
| torch | 2.7.1 (CUDA 12.8 build) | needs 2.6 or newer to load `.bin` weights |
| transformers | 4.57.1 | the code uses the `dtype=` argument |
| huggingface_hub | 0.36.2 | transformers 4.57.1 needs `>=0.34,<1.0`; do not `pip install -U` it |
| numpy | 2.x with torch 2.7 | an old torch with numpy 2 fails |
| scipy | `>=1.11,<2` | resampling audio that is not 16 kHz |

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt  # everything, pinned (ASR runtime, notebooks, demo agent)
python -m pip install --no-deps -e .       # the project itself
# loose ranges instead: pip install -e ".[asr]"  /  ".[notebook]"  /  ".[demo]"
python -X utf8 -B -m unittest discover -s tests
```

On Windows add `-X utf8` to Python commands, or Vietnamese text can crash printing.

### Model weights

The weights (about 3 GB for PhoWhisper-medium) are cached in `.runtime/huggingface` (`HF_HOME`). Download once, then run
with `offline=True` / `--offline`. If Hugging Face is slow or blocked, set a mirror in your shell before
the first download, for example `$env:HF_ENDPOINT = "https://hf-mirror.com"`. The library itself never reads
mirror settings; that is only a download aid.

## 3. Quick start (library)

```python
from codes.zaic_asr import ASR, configure_determinism

configure_determinism(0)            # optional, process-wide (see 5.4)
asr = ASR(offline=True)             # pinned revision; ASR("/weights/dir", offline=True) for a local folder
asr.warmup()                        # load the model now, not on the first call
texts = asr.transcribe_many(paths, batch_size=min(len(paths), 8))   # same order as paths
text = asr.transcribe("data/public_test/audio/public_0006/public_0006.wav")
```

Command line for single files: `python -X utf8 -m codes.zaic_asr a.wav b.wav --device cuda:0 --json`

## 4. Library reference

`ASR(model_id=MODEL_ID, device=None, cache=None, language="vi", revision=REVISION, memory_cache=True, offline=False)`

| Argument | Meaning |
|---|---|
| `model_id` | hub id, or a local weights folder (then `revision` is ignored and the folder is logged) |
| `device` | `cuda:0`, `cpu`, ... default: CUDA if available. fp16 on CUDA, fp32 on CPU |
| `cache` | optional JSONL file that keeps transcripts between runs |
| `revision` | pinned commit `55a7e3eb6c906de891f8f06a107754427dd3be79` for the hub id. `None` means unpinned |
| `memory_cache` | `False` turns remembering off completely. Use it for timing |
| `offline` | sets `HF_HUB_OFFLINE` when the model loads. Set it before anything else imports `transformers` |

| Method | What it does |
|---|---|
| `transcribe_many(paths, batch_size=8)` | list of transcripts, same order as `paths` |
| `transcribe(path)` | one clip |
| `warmup()` | loads the model, returns the object |
| `settings()` | JSON-safe dict of model, revision, language, decoding, device, seed, package versions (for run manifests) |
| `clear_cache()` | forgets the in-memory transcripts (the JSONL file is untouched) |

Other helpers: `load_audio(path, sr=16000)` (PCM WAV to mono float32), `audio_fingerprint(path)` (sha256 of the file
bytes), `configure_determinism(seed)`, `MODEL_ID`, `REVISION`.

Errors: a missing file raises `FileNotFoundError`, a non-WAV file raises `ValueError`. One bad clip fails the whole
call. Raw text is returned unchanged; number and date interpretation belongs to the agent.

## 5. How it works

### 5.1 Decoding
Greedy decoding (`do_sample=False`, `num_beams=1`), Vietnamese, `chunk_length_s=30`. The same settings produced every
exported transcript.

### 5.2 Cache
The cache key is `model | revision | language | greedy-v2 | sha256 of the audio bytes`. So:
the same bytes at another path hit; changed bytes miss even if size and modification time are equal; moving the
folder (Docker) does not matter. Old path-based cache lines are still read but never match. An empty cache works.

### 5.3 Threads
One `ASR` can be shared by many threads:

- the model loads exactly once;
- one batch uses the model at a time (the GPU would serialize them anyway);
- audio decoding and cache hits happen outside that lock, so hits never wait behind a GPU job;
- cache writes have their own lock, so the JSONL file stays valid.

Threads are therefore safe but **not faster** on one GPU. Speed comes from batching.

### 5.4 Determinism
`configure_determinism(seed)` seeds Python, NumPy and PyTorch, turns off the cuDNN benchmark and forces deterministic
kernels. It affects the **whole process**, including any LLM in the same process, so `ASR()` never calls it and the host
program decides. The export tool calls it for you.

## 6. Speed and reproducibility (RTX 3060, fp16, 120 public-test clips)

| Batch size | Time per clip | Same text as the stored export |
|---|---|---|
| 8, file order | 0.23 s | 120/120 |
| 8, shuffled | 0.25 s | 120/120 |
| 3 | 0.52 s | 117/120 |
| 1 | 1.13 s (p95 1.89 s) | 117/120 |

- Peak GPU memory was about 1 GB for PhoWhisper-small; measure it again for medium (about 3x the parameters).
- Batch 8 reproduces the stored transcripts exactly. Smaller batches change about 3% of clips by a word or two
  (fp16 numeric noise, about 0.2-0.3% word disagreement).
- Live rule for the agent: one `transcribe_many` call per sample, `batch_size=min(n_clips, 8)`. A 2-6 clip sample
  should take roughly 1-2 s on a GPU (extrapolated). Measure on the target A30 and on CPU.
- A running batch cannot be cancelled. Keep batches small.

## 7. Exported transcripts (`codes/asr_tools/history.py`)

The tool transcribes the dataset audio and writes checkpointed JSONL files plus a `.meta.json` with the settings,
package versions and dataset fingerprint. They are **development files**: git ignores them, and the release must
work without them (no ID-to-answer tables).

| File | Rows | Key | Content |
|---|---|---|---|
| `asr_output/train_history.jsonl` | 3,491 | `(id, turn_index)` | user history turns of train (corpus WER 34.2%) |
| `asr_output/public_test_history.jsonl` | 1,299 | `(id, turn_index)` | user history turns of public test |
| `asr_output/train_final_verified.jsonl` | 1,545 | `id` | final requests of train (WER 34.2%) |
| `asr_output/public_test_final_verified.jsonl` | 634 | `id` | final requests of public test |
| `asr_output/train_final.jsonl`, `public_test_final.jsonl` | 1,545 / 634 | `id` | **older exports, diagnostic only**: no fingerprints; 47% of the texts differ from the verified ones |

Row fields: `id, kind, turn_index, path, text, ref, audio_sha256`. `kind` is `u<i>` for history and `final` for the final
request. `ref` is the gold text on train and `null` on public test. Use `text` only; never feed `ref` to a model.
`turn_index` is the index in the record's `history` list (assistant turns count), not the `_uN` file suffix.

### Commands

```powershell
$rev = "55a7e3eb6c906de891f8f06a107754427dd3be79"
# 1. coverage check, no model
python -X utf8 -m codes.asr_tools.history --kind final --split public_test --dry-run
# 2. small practice run into a separate file
python -X utf8 -m codes.asr_tools.history --kind final --split public_test --device cuda:0 --batch-size 8 --revision $rev --offline --limit 20 --output asr_output\smoke_final.jsonl --report-dir reports\smoke
# 3. real run (rerun the same command to resume)
python -X utf8 -m codes.asr_tools.history --kind final --split public_test --device cuda:0 --batch-size 8 --revision $rev --offline
# 4. verify against the audio, no model
python -X utf8 -m codes.asr_tools.history --kind final --split public_test --audit-only
```

Options: `--split train|public_test`, `--kind history|final`, `--limit N` (clips, not samples), `--output`,
`--report-dir`, `--seed`, `--batch-size`, `--device`, `--offline`. Defaults write to
`asr_output/<split>_history.jsonl` or `<split>_final_verified.jsonl`, and reports to `reports/`.

Rules that protect the data:

- It saves after every batch. Change any setting (model, revision, device, seed, batch size) and it refuses to resume:
  use a **new output filename**.
- Only one process may write a given output file.
- Each row stores the audio fingerprint; a changed audio file is detected.
- Public test has no gold text, so its reports show coverage only and never a WER.
- Raw transcripts are never edited by hand. Report files are overwritten each run; keep handwritten notes elsewhere.

## 8. Using the ASR from the agent

1. Create one `ASR(offline=True)` at startup and call `warmup()`.
2. Per sample: collect the user-turn audio paths (with their `turn_index`) and the final request path, call
   `transcribe_many` once.
3. For development you may read the exported files by key; the release path must run live ASR with an empty cache.
4. Call `asr.settings()` when writing a run manifest. Use `ASR(memory_cache=False)` for timing.
5. The models must follow the competition limits (LLM under 5B parameters, 30 s per sample, offline).

Details for the teammate: `plans/asr/ASR_HANDOFF_AGENT.md`.

## 9. Demo agent

```powershell
python -X utf8 -m codes.demos.asr_agent "Transcribe the final request and user history of public_0006 with 2 threads"
python -X utf8 -m codes.demos.asr_agent --interactive
python -X utf8 -m codes.demos.asr_agent --bench 16 --workers 4      # times single / batch / threads, no LLM
```

Needs Ollama running with `qwen3.5:9b`. Tools: `find_sample_audio` (paths only, never gold text) and
`transcribe_audio` with modes `single`, `batch` (default) and `threads`. It is a test bench; a 9B model is not allowed in
the competition. See `codes/demos/asr_agent/README.md`.

## 10. Tests

`python -X utf8 -B -m unittest discover -s tests` runs 68 tests without data, GPU or Ollama:
`tests/test_zaic_asr.py` (cache, threads, config, package boundary), `tests/test_asr_tools.py` (export, resume,
audit), `tests/test_demo_asr_agent.py` (demo tools), `tests/test_replay.py`. A single test:
`python -m unittest tests.test_zaic_asr.CacheTests.test_same_bytes_at_another_path_hit_the_cache`.

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ImportError: huggingface-hub>=0.34.0,<1.0 is required` | `pip install -U` upgraded it. Run `pip install "huggingface_hub[hf_xet]==0.36.2"` |
| `TypeError ... unexpected keyword argument 'dtype'` | transformers is too old: `pip install transformers==4.57.1` |
| NumPy 2 with torch 2.2 errors, or "require torch >= 2.6 to load .bin" | install torch 2.7.1 (cu128) and scipy `>=1.11,<2` |
| `history.py: error: --revision: expected one argument` | `$rev` is empty in this terminal. Set it again or paste the hash |
| `UnicodeEncodeError` / charmap on Windows | add `-X utf8` |
| Model download is slow or blocked | set `HF_ENDPOINT` to a mirror for the first download, then use `--offline` |
| "ASR configuration changed" when resuming | you changed a setting. Put it back or write to a new output file |
| CUDA out of memory | close other GPU programs; or `--batch-size 4` into a **new** output file |
| Timing a repeat call returns instantly | the cache answered. Use `ASR(memory_cache=False)` or `clear_cache()` |
| Many texts differ from the old `*_final.jsonl` | expected: those exports came from an earlier, unrecorded setup |
| `infer`/`benchmark`: "pinned runtime model ... is incomplete" | the Qwen weights were never fully downloaded; use a local Ollama model (default `--backend auto`) or run the printed download command |
| Demo: `Cannot reach Ollama` | start Ollama (`ollama list` must work); the demo bypasses proxies for localhost |

## 12. Rules to remember

- Keep raw ASR text unchanged. Never create labels for public or private test.
- Gold text (`audio_text`, `ref`) never reaches a model prompt.
- Same model, revision and fp16 settings everywhere; pinned revision, fixed seed, greedy decoding.
- Do not commit `asr_output/*` or `reports/` (git ignores them) and never write into `data/`.

## 13. Where to read more

- `codes/zaic_asr/README.md` (library contract), `codes/asr_tools/README.md` (tools)
- `plans/asr/ASR_LIBRARY_PLAN.md`, `plans/asr/ASR_TASK1_PUBLIC_HISTORY.md`, `plans/asr/ASR_TASK2_PROVENANCE.md`
- `plans/asr/ASR_HANDOFF_AGENT.md`, `plans/archive/TEAMMATE_MVP.md`, `plans/PROJECT_LAYOUT.md`
