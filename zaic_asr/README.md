# zaic_asr

Small speech recognition library for ZAC 2026, built on `vinai/PhoWhisper-small`. Audio path in, transcript out. It is separate from the competition's `zaic_tools` and does not touch it.

```python
from zaic_asr import ASR

asr = ASR()                                              # cuda if available, else cpu; the model loads on the first call
asr.transcribe("data/train/audio/train_0001/train_0001.wav")
# -> 'trợ lý ơi giảm độ sáng đèn phòng ngủ nhỏ xuống còn một nửa nhé.'

asr.transcribe_many(paths, batch_size=8)                 # list of transcripts, same order as `paths`
```

Run it from the folder that holds `zaic_asr/` and `data/` (`ZaloAIChallenge/`).

## Functions

| Name | What it does |
|---|---|
| `ASR(model_id, device, cache, language)` | the recognizer. `model_id` can be a Hugging Face id or a local folder. `cache` is an optional JSONL file. `language="vi"` fixes the language. |
| `ASR.transcribe(path)` | one file to a string |
| `ASR.transcribe_many(paths, batch_size=8)` | many files, batched; files already in the cache are not run again |
| `transcribe(path)` | shortcut that uses one shared `ASR()` |
| `load_audio(path, sr=16000)` | WAV to a mono float32 array; resamples and mixes down only when needed |
| `transcribe_records(asr, records, split, root="data")` | transcribes the final request and the user turns of the history of a list of records; returns `{id, kind, path, ref, text}` rows (`ref` is the gold transcript in train) |
| `audio_items(records, split, root)` | the same rows without running the model |
| `normalize(text)`, `wer(ref, hyp)` | scoring helpers: lowercase and drop punctuation, then word error rate |
| `evaluate(asr, records, split="train", n=None)` | corpus WER of the final requests against `audio_text`, plus per-sample rows |

## Command line

```
python -m zaic_asr data/train/audio/train_0001/train_0001.wav [more.wav ...] [--device cpu] [--batch-size 8] [--cache asr_cache.jsonl] [--json]
```

## Notes

- **First run downloads the model** (about 1 GB) into the Hugging Face cache and needs internet. Loading from the cache takes a few seconds.
- **Cache:** a transcript is reused when the path, file size and modification time are unchanged, and the model id is the same. Delete the file to start over.
- **Input:** PCM WAV (8, 16 or 32 bit), any sample rate or channel count. Other formats must be converted first.
- **Output is the raw model text**: lowercase, little punctuation, and numbers are often spelled out ("năm mươi ngàn", "một") where the gold transcript uses digits ("50 nghìn", "1"). Use `normalize` only for scoring. For slots such as times and amounts, write your own number conversion before comparing.
- **Speed:** about 8 s for 20 clips on a GPU after the model is loaded.
- **Measured on the first 20 train requests:** corpus WER 0.35 with `normalize` only. Much of it comes from digits against spelled-out numbers and from names and brand words; do not read it as the final quality.
- **Dependencies:** `torch`, `transformers`, `numpy`, `scipy`. `soundfile` and `librosa` are not needed.
