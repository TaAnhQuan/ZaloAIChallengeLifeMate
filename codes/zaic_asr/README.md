# zaic_asr

PhoWhisper-medium inference for LifeMate. Run from the repository root; install
the `asr` optional dependencies in `pyproject.toml` first (pinned stack:
`transformers==4.57.1`, `huggingface_hub==0.36.2`, `torch>=2.7`, scipy).

This package is **only the library** the agent calls. Transcript export, WER and
data-exploration helpers are in `codes/asr_tools/` (see its README); the library
never imports them.

## Library contract (for the agent)

Audio paths in, text out. The library knows nothing about records, splits,
history turns or gold text; mapping `(id, turn_index)` to paths is the caller's job.

```python
from codes.zaic_asr import ASR, configure_determinism

configure_determinism(0)            # optional, explicit, process-wide (see below)
asr = ASR(offline=True)             # or ASR("/path/to/weights", offline=True); loads on first call
asr.warmup()                        # optional: load the model at startup, not on the first sample
texts = asr.transcribe_many(paths, batch_size=min(len(paths), 8))   # same order as `paths`
text = asr.transcribe(path)
asr.settings()                      # dict for a run manifest
```

| Topic | Behavior |
|---|---|
| Model | `vinai/PhoWhisper-medium`, revision pinned to `REVISION` (`config.py`) for hub ids; a local folder is used as is and logged (`revision` ignored) |
| Decoding | greedy, Vietnamese, fp16 on CUDA / fp32 on CPU; raw text is returned unchanged |
| Offline | `offline=True` sets `HF_HUB_OFFLINE` when the model loads (set it, or export it, before anything else imports `transformers`). The library does not read mirror/endpoint variables |
| Threads | One `ASR` can be shared by many threads. The model loads once, batches run one at a time on it (threads wait; the GPU serializes anyway), audio decoding and cache hits do not wait |
| Batching | Send all clips of a sample in one `transcribe_many` call, `batch_size=min(n_clips, 8)`. Measured on 120 clips: batch 8 is 0.23 s/clip, batch 1 is 1.13 s/clip, and batch 8 reproduces the exported transcripts exactly. Smaller batches change about 3% of clips by a word or two (fp16 numerics, about 0.2-0.3% word disagreement) |
| Cache | Keyed by the **content** (sha256) of the audio plus model, revision, language and decoding. The same bytes at another path hit; changed bytes miss. `cache="file.jsonl"` keeps it between runs; `memory_cache=False` disables it (use that for timing); `clear_cache()` empties the memory copy. An empty cache works. Old path/mtime cache lines are read but never reused |
| Errors | A missing or non-WAV file raises (`FileNotFoundError` / `ValueError`) and fails the whole call; no silent empty strings. Call per clip if you need per-file isolation |
| Deadline | A running batch cannot be cancelled. Keep batches small and budget about 1-2 s for a 2-6 clip sample on a GPU (extrapolated; measure on the target hardware) |
| Determinism | `configure_determinism(seed)` seeds Python/NumPy/PyTorch and forces deterministic kernels for the **whole process**, including an LLM in the same process. `ASR()` never calls it; the host decides |

Other library functions: `load_audio(path, sr=16000)` (PCM WAV to mono float32,
resampling only if needed), `audio_fingerprint(path)` (sha256 of the bytes),
`transcribe(path)` (shared default `ASR()`), `MODEL_ID`, `REVISION`.
Exported transcript files are a development cache only; the release must work
with an empty cache and no transcript exports (no ID-to-answer tables).

## Files

`model.py` (`ASR`), `audio.py` (`load_audio`), `fingerprint.py` (`audio_fingerprint`),
`runtime.py` (`configure_determinism`), `config.py` (`MODEL_ID`, `REVISION`),
`__main__.py` (tiny CLI: `python -m codes.zaic_asr a.wav b.wav --device cuda:0 --json`).
Importing the package loads no heavy dependency until a model or audio function is used.
No app state is read by this package.

Full guide (install, reference, workflow, troubleshooting): `docs/wiki/ASR-Module.md`.
