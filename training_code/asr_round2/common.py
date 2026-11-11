"""Shared helpers for ASR round 2: paths, JSONL, audio hash cache, run_meta.json. Standard library only at import time."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
SPLITS_DIR = ROOT / "splits"
R1_DATA = ROOT / ".runtime/asr-finetune/data"          # round-1 manifests (train / holdout / validation)
R2 = ROOT / ".runtime/asr-finetune/round2"             # everything round 2 writes lives here
REPORTS = ROOT / "reports/asr"


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows) -> None:
    """Atomic write (temp file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class HashCache:
    """sha256 of files, remembered between runs by (path, size, mtime_ns)."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self._data: dict[str, list] = {}
        self._dirty = False
        if self.path and self.path.is_file():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def sha(self, file) -> str:
        file = Path(file)
        stat = file.stat()
        key = str(file.resolve())
        hit = self._data.get(key)
        if hit and hit[0] == stat.st_size and hit[1] == stat.st_mtime_ns:
            return hit[2]
        digest = sha256_file(file)
        self._data[key] = [stat.st_size, stat.st_mtime_ns, digest]
        self._dirty = True
        return digest

    def save(self) -> None:
        if self.path and self._dirty:
            write_json(self.path, self._data)
            self._dirty = False


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def run_meta(config: dict, *, seed: int | None = None, started: float | None = None, extra: dict | None = None) -> dict:
    """Versions, GPU, config and wall time for a run folder. `started` is a time.time() value."""
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu = {"name": props.name, "memory_gib": round(props.total_memory / 2**30, 2)}
    except Exception:                                   # no torch in a pure CPU tool run
        pass
    now = time.time()
    return {"python": sys.version.split()[0], "platform": platform.platform(), "gpu": gpu,
            "packages": {n: _version(n) for n in ("torch", "transformers", "peft", "accelerate", "numpy", "scipy", "soundfile")},
            "seed": seed, "config": config, "started_unix": started, "finished_unix": now,
            "wall_seconds": None if started is None else round(now - started, 1), **(extra or {})}


def write_run_meta(path, config: dict, **kwargs) -> dict:
    meta = run_meta(config, **kwargs)
    write_json(path, meta)
    return meta


def clip_key(row: dict) -> tuple:
    return (row["id"], row["kind"], row.get("turn_index"))


def last_checkpoint(folder) -> str | None:
    """Newest `checkpoint-<step>` folder (by step number, not by name), or None."""
    folder = Path(folder)
    found = sorted(folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if folder.is_dir() else []
    return str(found[-1]) if found else None


def read_hyp(path) -> list[dict]:
    """Hypothesis rows with repeated clips dropped (first one wins). Repeats appear when two decoders ran at once."""
    seen, rows = set(), []
    for row in read_jsonl(path):
        if clip_key(row) not in seen:
            seen.add(clip_key(row))
            rows.append(row)
    return rows


class OutputLock:
    """Exclusive lock on `<output>.lock` held while a decoder writes `output`. The operating system releases it when
    the process ends (even when killed), so there are no stale locks."""

    def __init__(self, output):
        self.path = Path(str(output) + ".lock")
        self._file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._file.close()
            raise SystemExit(f"another process is already writing {str(self.path)[:-5]}; wait for it or stop it first")
        return self

    def __exit__(self, *exc):
        try:
            if os.name == "nt":
                import msvcrt
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._file.close()


def load_gold_records(data_root=DATA_ROOT) -> dict[str, dict]:
    """Records of data/train/train.jsonl by id. (Never the environment state.json files.)"""
    return {r["id"]: r for r in read_jsonl(Path(data_root) / "train" / "train.jsonl")}
