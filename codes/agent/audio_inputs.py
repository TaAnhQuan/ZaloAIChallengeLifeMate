"""Audio-only manifests and recognized-text handoff, without reference fallback."""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath

from .inputs import build_request


SPLITS = ("train", "public_test", "private_test")      # private_test: the grader's split, same layout as public_test


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_dir_files(path):
    """sha256 of every top-level file of a local model folder (identifies a fine-tuned ASR model)."""
    return {p.name: sha(p) for p in sorted(Path(path).iterdir()) if p.is_file()}


def resolve_audio(data_root, split, relative):
    if split not in SPLITS:
        raise ValueError("unsupported inference split")
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("invalid audio path")
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "audio" or path.suffix.lower() != ".wav":
        raise ValueError("audio must be a relative audio/*.wav path")
    split_root = (Path(data_root).resolve() / split).resolve()
    audio_root = (split_root / "audio").resolve()
    resolved = (split_root / path).resolve()
    if not split_root.is_relative_to(Path(data_root).resolve()) or not audio_root.is_relative_to(split_root) or not resolved.is_relative_to(audio_root):
        raise ValueError("audio path escapes the split audio directory")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def make_audio_jobs(records, *, data_root, split):
    jobs, seen = [], set()
    for record in records:
        sid = record["id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("invalid or duplicate input ID")
        seen.add(sid)
        clips = [{"kind": "request", "turn_index": None, "audio": record["audio"]}]
        for index, turn in enumerate(record["history"]):
            if turn["role"] == "user":
                clips.append({"kind": "history", "turn_index": index, "audio": turn["audio"]})
            elif turn["role"] != "assistant":
                raise ValueError("unsupported history role")
        for clip in clips:
            clip["audio_sha256"] = sha(resolve_audio(data_root, split, clip["audio"]))
        jobs.append({"id": sid, "clips": clips})
    if not jobs:
        raise ValueError("no audio jobs selected")
    return jobs


def recognized_request(record, job, recognized, *, catalog):
    if record["id"] != job["id"] or recognized.get("id") != job["id"]:
        raise ValueError("recognized sample ID differs")
    clips = recognized.get("clips")
    if not isinstance(clips, list) or len(clips) != len(job["clips"]):
        raise ValueError("recognized audio coverage differs")
    request_text, history = None, {}
    for expected, actual in zip(job["clips"], clips):
        if not isinstance(actual, dict) or set(actual) != set(expected) | {"text"}:
            raise ValueError("unexpected recognized clip fields")
        if any(actual[k] != v or type(actual[k]) is not type(v) for k, v in expected.items()):
            raise ValueError("recognized audio provenance differs")
        text = actual["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty recognition; reference fallback is forbidden")
        if expected["kind"] == "request":
            request_text = text
        else:
            history[expected["turn_index"]] = text
    return build_request(record, request_text=request_text, history_text=history, catalog=catalog)
