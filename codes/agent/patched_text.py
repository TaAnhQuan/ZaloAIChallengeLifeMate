"""EXPERIMENTAL: requests whose final-request text is replaced by a patched transcript (train diagnostics only).

Used by `benchmark.py --text-mode patched --allow-experimental`. Nothing in the submission path imports this module
(`infer.py` has no such mode). History turns keep the verified ASR text.
"""
from __future__ import annotations

import json
from pathlib import Path

from .audio_inputs import make_audio_jobs, recognized_request, sha


def load_patched(path) -> dict[str, str]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = {}
    for row in rows:
        if (set(row) != {"id", "kind", "turn_index", "text"} or row["kind"] != "request" or row["turn_index"] is not None
                or not isinstance(row["id"], str) or not isinstance(row["text"], str) or not row["text"].strip()):
            raise ValueError("invalid patched transcript row")
        if row["id"] in texts:
            raise ValueError("duplicate patched transcript id")
        texts[row["id"]] = row["text"]
    return texts


def patched_requests(records, catalog, rows, patched: dict[str, str], *, data_root):
    """Rebuild each request from the verified recognition rows with the request text replaced."""
    ids = [r["id"] for r in records]
    if set(patched) != set(ids) or [r["id"] for r in rows] != ids:
        raise ValueError("patched transcripts must cover exactly the selected ids, in dataset order")
    jobs = make_audio_jobs(records, data_root=data_root, split="train")
    out = {}
    for record, job, row in zip(records, jobs, rows):
        clips = [{**c, "text": patched[row["id"]]} if c.get("turn_index") is None else dict(c) for c in row["clips"]]
        out[record["id"]] = recognized_request(record, job, {**row, "clips": clips}, catalog=catalog)
    return out


def file_sha256(path) -> str:
    return sha(path)
