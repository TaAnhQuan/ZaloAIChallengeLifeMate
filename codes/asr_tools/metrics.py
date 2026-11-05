"""Word error rate against the gold transcripts of train."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from codes.zaic_asr.model import ASR


def normalize(text: str) -> str:
    """Lowercase, NFC, drop punctuation, collapse spaces. For scoring only; `ASR` never changes its output."""
    text = unicodedata.normalize("NFC", text or "").lower()
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _edits(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    """Word error rate of one pair: word edits / number of reference words (after `normalize`)."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    return _edits(r, h) / len(r)


def evaluate(asr: ASR, records, split: str = "train", root: str | Path = "data", n: int | None = None,
             batch_size: int = 8) -> dict:
    """Transcribe the final requests of the first `n` records and compare them with `audio_text`.
    Returns {"wer": corpus WER (total edits / total reference words), "n": samples, "rows": per-sample dicts}."""
    from .dataset import transcribe_records

    records = list(records)[:n] if n else list(records)
    rows = transcribe_records(asr, records, split, root, include_history=False, batch_size=batch_size)
    edits = words = 0
    for r in rows:
        ref, hyp = normalize(r["ref"]).split(), normalize(r["text"]).split()
        r["wer"] = wer(r["ref"], r["text"])
        edits += _edits(ref, hyp)
        words += len(ref)
    return {"wer": edits / max(words, 1), "n": len(rows), "rows": rows}
