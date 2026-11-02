"""Speech recognition with vinai/PhoWhisper-small (Hugging Face `transformers` pipeline)."""
from __future__ import annotations

import json
from pathlib import Path

from .audio import SAMPLE_RATE, load_audio
from .config import MODEL_ID


class ASR:
    """Audio path in, transcript out. The model is loaded on the first call, not on import.

        asr = ASR()                                   # cuda if available, else cpu
        asr.transcribe("data/train/audio/x.wav")      # -> "gọi cho Minh giúp tôi"
        asr.transcribe_many(paths, batch_size=8)      # -> list of str, same order as `paths`

    `model_id` can also be a local folder. `cache` is an optional JSONL file: transcripts of files that have not
    changed (same path, size and modification time) are read from it instead of running the model again.
    """

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None, cache: str | Path | None = None,
                 language: str | None = "vi", revision: str | None = None):
        self.model_id = model_id
        self.device = device
        self.language = language
        self.revision = revision
        self.cache_path = Path(cache) if cache else None
        self._pipe = None
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.is_file():
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        self._cache[d["key"]] = d["text"]

    # ------------------------------------------------------------------ model
    def _load(self):
        if self._pipe is not None:
            return self._pipe
        import torch
        from transformers import pipeline

        device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self._pipe = pipeline("automatic-speech-recognition", model=self.model_id, revision=self.revision,
                              dtype=dtype, device=device,
                              chunk_length_s=30)
        return self._pipe

    def _generate_kwargs(self) -> dict:
        kw = {"task": "transcribe", "do_sample": False, "num_beams": 1}
        if self.language:
            kw["language"] = self.language
        return kw

    # ------------------------------------------------------------------ cache
    def _key(self, path: Path) -> str:
        st = path.stat()
        return (f"{self.model_id}|{self.revision}|{self.language}|greedy-v1|"
                f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}")

    def _remember(self, items: list[tuple[str, str]]):
        if not (self.cache_path and items):
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            for key, text in items:
                f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ public
    def transcribe(self, path: str | Path) -> str:
        return self.transcribe_many([path])[0]

    def transcribe_many(self, paths, batch_size: int = 8) -> list[str]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        paths = [Path(p) for p in paths]
        out: list[str | None] = [None] * len(paths)
        todo = []                                                  # (position, path, cache key)
        for i, p in enumerate(paths):
            key = self._key(p) if p.is_file() else ""
            if key and key in self._cache:
                out[i] = self._cache[key]
            else:
                todo.append((i, p, key))

        if todo:
            pipe = self._load()
            audio = [{"raw": load_audio(p), "sampling_rate": SAMPLE_RATE} for _, p, _ in todo]
            res = pipe(audio, batch_size=batch_size, generate_kwargs=self._generate_kwargs())
            if len(res) != len(todo):
                raise RuntimeError("ASR returned a different number of results than input clips")
            new = []
            for (i, _, key), r in zip(todo, res):
                out[i] = r["text"].strip()
                if key:
                    self._cache[key] = out[i]
                    new.append((key, out[i]))
            self._remember(new)
        return out


_default: ASR | None = None


def transcribe(path: str | Path) -> str:
    """Shortcut with a shared default `ASR()` (created on first use)."""
    global _default
    if _default is None:
        _default = ASR()
    return _default.transcribe(path)
