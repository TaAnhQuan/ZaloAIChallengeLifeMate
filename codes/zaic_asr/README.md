# zaic_asr

PhoWhisper-small inference for LifeMate. Run from the repository root; install
the `asr` optional dependencies in `pyproject.toml` first.

```python
from codes.zaic_asr import ASR, normalize, wer

asr = ASR(device="cuda:0")
text = asr.transcribe("data/train/audio/train_0001/train_0001.wav")
texts = asr.transcribe_many(paths, batch_size=8)
```

The model loads lazily. `ASR(model_id, device, cache, language, revision)` accepts
a model ID or local directory and optional append-only recognition cache. Its
keys include decoding settings, language, revision, and audio path/stat metadata;
old cache keys predating this layout remain readable but are not reused under
the new decoding configuration. Saved final-request transcript exports are
unchanged.

```bash
python -m codes.zaic_asr a.wav b.wav --device cuda:0 --json
python -m codes.zaic_asr.history --dry-run --report-dir reports/history-preflight
python -m codes.zaic_asr.history --device cuda:0 --batch-size 8
python -m codes.zaic_asr.history --audit-only
```

See the root README for history checkpointing, output fields, review reports,
offline caching, and installation. The history command feeds bounded batches
to the model and checkpoints each batch, avoiding an all-audio in-memory load.

Other APIs:

- `load_audio(path, sr=16000)`: supported PCM WAV to mono float32, with resampling.
- `audio_items(records, split, root, include_history)`: enumerate final and user-history audio.
- `transcribe_records(...)`: enumerate and transcribe those items.
- `normalize(text)`, `wer(ref, hyp)`: NFC/lowercase/punctuation normalization and WER.
- `evaluate(asr, records, ...)`: final-request corpus WER against train gold.

Imports of metrics, dataset enumeration, and history auditing need no NumPy,
PyTorch, or Transformers. Model/audio imports load dependencies only when
needed. Raw ASR text is preserved; number and date interpretation belongs in
the downstream agent. No app state is read by this package.
