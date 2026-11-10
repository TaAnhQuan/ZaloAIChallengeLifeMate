"""Speech recognition with vinai/PhoWhisper-medium (Hugging Face `transformers` pipeline)."""
from __future__ import annotations

import json
import logging
import os
import threading
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .audio import SAMPLE_RATE, load_audio
from .config import MODEL_ID, REVISION
from .fingerprint import audio_fingerprint
from .runtime import determinism_seed

log = logging.getLogger(__name__)


class ASR:
    """Audio path in, transcript out. The model is loaded on the first call, not on import.

        asr = ASR()                                   # cuda if available, else cpu
        asr.transcribe("data/train/audio/x.wav")      # -> "gọi cho Minh giúp tôi"
        asr.transcribe_many(paths, batch_size=8)      # -> list of str, same order as `paths`

    `model_id` is a hub id (pinned to `revision`, default `REVISION`) or a local folder (`revision` is ignored and
    the folder is logged). `offline=True` sets `HF_HUB_OFFLINE` before the model is loaded; pass it, or export the
    variable, before anything else imports `transformers`. Mirror/endpoint settings are not read here; they are
    a download aid of the tooling. `settings()` describes the configuration for run manifests. Transcripts are
    remembered by the *content* of the audio file (sha256) plus model, revision, language and decoding: the same bytes at another path hit, changed bytes miss. `cache`
    is an optional JSONL file that keeps them between runs; `memory_cache=False` turns remembering off entirely
    (use it for timing). Safe to share between threads: the model loads once and one batch runs on it at a time.
    """

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None, cache: str | Path | None = None,
                 language: str | None = "vi", revision: str | None = REVISION, memory_cache: bool = True,
                 offline: bool = False):
        self.model_id = str(model_id)
        self.local_model = Path(self.model_id).is_dir()
        self.device = device
        self.language = language
        self.revision = None if self.local_model else revision
        self.offline = offline
        self.memory_cache = memory_cache
        self.cache_path = Path(cache) if cache else None
        self._pipe = None
        self._load_lock = threading.Lock()      # model is created once
        self._infer_lock = threading.Lock()     # one batch at a time on the model
        self._cache_lock = threading.Lock()     # _cache and the JSONL file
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
        with self._load_lock:
            if self._pipe is None:
                if self.offline:
                    os.environ["HF_HUB_OFFLINE"] = "1"
                import torch
                from transformers import pipeline

                device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
                log.info("loading ASR model %s (%s)", Path(self.model_id).resolve() if self.local_model
                         else self.model_id, "local folder" if self.local_model else f"revision {self.revision}")
                dtype = torch.float16 if device.startswith("cuda") else torch.float32
                self._pipe = pipeline("automatic-speech-recognition", model=self.model_id, revision=self.revision,
                                      dtype=dtype, device=device,
                                      chunk_length_s=30)
        return self._pipe

    def warmup(self) -> "ASR":
        """Load the model now, so the first real call does not pay for it. Returns self."""
        self._load()
        return self

    def _generate_kwargs(self) -> dict:
        kw = {"task": "transcribe", "do_sample": False, "num_beams": 1}
        if self.language:
            kw["language"] = self.language
        return kw

    def settings(self) -> dict:
        """Everything that decides the transcripts, for a run manifest (JSON-serializable)."""
        return {"model": self.model_id, "local_model": self.local_model, "revision": self.revision,
                "language": self.language, "decoding": self._generate_kwargs(), "device": self.device,
                "offline": self.offline, "determinism_seed": determinism_seed(),
                "versions": {name: _version(name) for name in ("torch", "transformers", "numpy", "scipy")}}

    # ------------------------------------------------------------------ cache
    def _key(self, path: Path) -> str:
        return f"{self.model_id}|{self.revision}|{self.language}|greedy-v2|sha256:{audio_fingerprint(path)}"

    def _remember(self, items: list[tuple[str, str]]):
        """Call with `_cache_lock` held."""
        if not (self.cache_path and items):
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            for key, text in items:
                f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")

    def clear_cache(self):
        """Forget the transcripts held in memory (the JSONL file is not touched)."""
        with self._cache_lock:
            self._cache.clear()

    # ------------------------------------------------------------------ public
    def transcribe(self, path: str | Path) -> str:
        return self.transcribe_many([path])[0]

    def transcribe_many(self, paths, batch_size: int = 8) -> list[str]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        paths = [Path(p) for p in paths]
        out: list[str | None] = [None] * len(paths)
        todo = []                                                  # (position, path, cache key)
        keys = [self._key(p) if self.memory_cache and p.is_file() else "" for p in paths]
        with self._cache_lock:
            for i, (p, key) in enumerate(zip(paths, keys)):
                if key and key in self._cache:
                    out[i] = self._cache[key]
                else:
                    todo.append((i, p, key))

        if todo:
            audio = [{"raw": load_audio(p), "sampling_rate": SAMPLE_RATE} for _, p, _ in todo]   # CPU, no lock
            pipe = self._load()
            with self._infer_lock:
                res = pipe(audio, batch_size=batch_size, generate_kwargs=self._generate_kwargs())
            if len(res) != len(todo):
                raise RuntimeError("ASR returned a different number of results than input clips")
            new = []
            for (i, _, key), r in zip(todo, res):
                out[i] = r["text"].strip()
                if key:
                    new.append((key, out[i]))
            if new:
                with self._cache_lock:
                    self._cache.update(new)
                    self._remember(new)
        return out


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


_default: ASR | None = None


def transcribe(path: str | Path) -> str:
    """Shortcut with a shared default `ASR()` (created on first use)."""
    global _default
    if _default is None:
        _default = ASR()
    return _default.transcribe(path)
