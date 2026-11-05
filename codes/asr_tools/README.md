# asr_tools

Transcript export, auditing and WER helpers for data exploration. **Not the ASR
library**: they use `codes/zaic_asr` (`ASR`, `audio_fingerprint`,
`configure_determinism`), and the library never imports them.

- `history.py`: exports transcripts with audio fingerprints, settings metadata,
  atomic checkpoints and resume. `--split train|public_test`,
  `--kind history|final`. Defaults: `asr_output/<split>_history.jsonl`,
  `asr_output/<split>_final_verified.jsonl`.
- `audit.py`, `metrics.py`: WER and review reports; `normalize`, `wer`,
  `evaluate(asr, records, ...)` (train gold only, never in the inference path).
- `dataset.py`: `audio_items`, `transcribe_records` (record enumeration, older
  `u<i>` naming; prefer the `history.py` collectors).

```bash
python -m codes.asr_tools.history --split public_test --dry-run
python -m codes.asr_tools.history --kind final --split train --device cuda:0 --batch-size 8 --revision <hash> --offline
python -m codes.asr_tools.history --kind final --split train --audit-only
```

```python
from codes.asr_tools.metrics import wer, normalize     # no NumPy/PyTorch needed
```

See the root README for checkpointing, output fields, review reports and offline
caching. Imports of metrics, dataset enumeration and history auditing need no
NumPy, PyTorch or Transformers.
