"""Tools for the demo agent. The core functions are plain Python (testable without LangChain or a GPU);
`build_tools` wraps them as LangChain tools.

Only audio paths go to the ASR. Gold text (`audio_text`) is never read or returned.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODES = ("single", "batch", "threads")
SPLITS = ("train", "public_test")
_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def resolve_audio(data_root: Path, path: str) -> Path:
    """A .wav file that exists under `data_root`. Relative paths are taken from `data_root`."""
    root = Path(data_root).resolve()
    candidate = Path(path)
    full = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if root not in full.parents:
        raise ValueError(f"audio must be inside {root}: {path}")
    if full.suffix.lower() != ".wav":
        raise ValueError(f"only .wav files are supported: {path}")
    if not full.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    return full


def find_audio(data_root: Path, split: str, sample_id: str) -> dict:
    """Audio paths of one sample: its final request and the user turns of its history (paths only)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if not _ID.match(sample_id):
        raise ValueError(f"invalid sample id: {sample_id!r}")
    records_file = Path(data_root) / split / f"{split}.jsonl"
    with open(records_file, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("id") != sample_id:
                continue
            rel = lambda audio: (Path(split) / audio).as_posix()
            return {"id": sample_id, "split": split, "final": rel(record["audio"]),
                    "history": [{"turn_index": i, "path": rel(turn["audio"])}
                                for i, turn in enumerate(record.get("history", []))
                                if turn.get("role") == "user" and turn.get("audio")]}
    raise KeyError(f"no sample {sample_id} in {split}")


def transcribe_paths(asr, paths: list[Path], mode: str = "batch", workers: int = 4, batch_size: int = 8) -> dict:
    """Run the ASR library on `paths` and time it.

    single   one thread, one clip per call (the slow baseline)
    batch    one thread, one batched call (the recommended way for an agent)
    threads  `workers` threads sharing one ASR, one clip per call; the library lets one batch use the model at a
             time, so this shows thread-safety, not a speed-up on one GPU
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if workers <= 0 or batch_size <= 0:
        raise ValueError("workers and batch_size must be greater than zero")
    started = time.perf_counter()
    if mode == "single":
        texts = [asr.transcribe(p) for p in paths]
    elif mode == "batch":
        texts = asr.transcribe_many(paths, batch_size=min(len(paths), batch_size)) if paths else []
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            texts = list(pool.map(asr.transcribe, paths))
    seconds = time.perf_counter() - started
    return {"mode": mode, "workers": workers if mode == "threads" else 1, "clips": len(paths),
            "seconds": round(seconds, 3), "results": [{"path": str(p), "text": t} for p, t in zip(paths, texts)]}


def build_tools(asr, data_root: Path, default_workers: int = 4):
    """LangChain tools bound to one shared ASR instance."""
    from langchain_core.tools import StructuredTool

    data_root = Path(data_root)

    def find_sample_audio(split: str, sample_id: str) -> str:
        """List the audio file paths of one dataset sample (its final request and the user turns of its
        history). `split` is 'train' or 'public_test'; `sample_id` looks like 'public_0002'. Returns paths only."""
        try:
            return json.dumps(find_audio(data_root, split, sample_id), ensure_ascii=False)
        except (ValueError, KeyError, OSError) as e:
            return f"ERROR: {e}"

    def transcribe_audio(paths: list[str], mode: str = "batch", workers: int = default_workers) -> str:
        """Transcribe Vietnamese speech in WAV files with PhoWhisper. `paths` are WAV paths as returned by
        find_sample_audio. `mode`: 'batch' (one batched call, fastest, default), 'single' (one clip at a time on
        one thread) or 'threads' (several threads sharing the model; `workers` sets how many). Returns JSON with
        the transcript of every clip and the elapsed seconds."""
        try:
            files = [resolve_audio(data_root, p) for p in paths]
            out = transcribe_paths(asr, files, mode=mode, workers=workers)
        except (ValueError, OSError) as e:
            return f"ERROR: {e}"
        for r in out["results"]:
            r["path"] = Path(r["path"]).resolve().relative_to(data_root.resolve()).as_posix()
        return json.dumps(out, ensure_ascii=False)

    return [StructuredTool.from_function(find_sample_audio), StructuredTool.from_function(transcribe_audio)]
