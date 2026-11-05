"""Transcribe the audio of the competition records (final request and the user turns of the history)."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from codes.zaic_asr.model import ASR


def audio_items(records, split: str, root: str | Path = "data", include_history: bool = True) -> list[dict]:
    """One item per audio file: {id, kind, path, ref}. `kind` is "final" or "u<i>" (history turn i, as in the
    notebook's audio_info). `ref` is the gold transcript when the record has one (train), else None."""
    items = []
    for r in records:
        items.append({"id": r["id"], "kind": "final", "path": Path(root) / split / r["audio"], "ref": r.get("audio_text")})
        if include_history:
            for i, t in enumerate(r["history"]):
                if t["role"] == "user":
                    items.append({"id": r["id"], "kind": f"u{i}", "path": Path(root) / split / t["audio"],
                                  "ref": t.get("audio_text")})
    return items


def transcribe_records(asr: ASR, records, split: str, root: str | Path = "data", include_history: bool = True,
                       batch_size: int = 8) -> list[dict]:
    """audio_items + a `text` field with the transcript of each file."""
    items = audio_items(records, split, root, include_history)
    texts = asr.transcribe_many([it["path"] for it in items], batch_size=batch_size)
    for it, t in zip(items, texts):
        it["text"] = t
    return items
