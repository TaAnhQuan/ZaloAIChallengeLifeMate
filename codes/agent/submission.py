"""Validate and atomically export controller results, separate from traces."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re
import tempfile


def validate_rows(rows: list[dict], expected_ids) -> None:
    expected = list(expected_ids)
    if len(expected) != len(set(expected)):
        raise ValueError("duplicate expected ids")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "tool_calls", "state_hash"}:
            raise ValueError("submission row must contain exactly id, tool_calls, state_hash")
        sid = row["id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("invalid or duplicate prediction id")
        seen.add(sid)
        if not isinstance(row["state_hash"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["state_hash"]):
            raise ValueError("state_hash must be an actual SHA-256 hex digest")
        if not isinstance(row["tool_calls"], list):
            raise ValueError("tool_calls must be a list")
        for call in row["tool_calls"]:
            if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
                    or not isinstance(call["name"], str) or not call["name"]
                    or not isinstance(call["arguments"], dict)):
                raise ValueError("malformed submitted call")
        json.dumps(row, allow_nan=False)
    if seen != set(expected):
        raise ValueError("prediction ids do not exactly cover the expected inputs")


def _atomic_jsonl(path: Path, rows):
    # Serialize before touching the destination, including on trace encoding errors.
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_results(results, *, output_dir: Path, expected_ids, complete: bool = False,
                  allow_non_production: bool = False) -> Path:
    """Preview permits fixture backends; complete release requires real backends.

    `allow_non_production` (explicit opt-in, used by `infer --dev-submission`) writes the complete
    `submission.jsonl` from a development backend such as a local Ollama model. The caller must record that
    the file is not a release artifact.

    Failed samples with trustworthy snapshots remain present with failures in the
    trace; missing snapshots block export. Caller supplies IDs from actual inputs.
    This validates output structure, not task correctness or organizer acceptance.
    """
    results = list(results)
    if not results or any(result.submission is None for result in results):
        raise ValueError("cannot export empty run or untrusted/missing snapshots")
    if complete and not allow_non_production and any(not result.production_backend for result in results):
        raise ValueError("complete submission requires production backends")
    rows = [result.submission for result in results]
    validate_rows(rows, expected_ids)
    output_dir = Path(output_dir)
    path = output_dir / ("submission.jsonl" if complete else "preview.jsonl")
    _atomic_jsonl(output_dir / ("traces.jsonl" if complete else "preview_traces.jsonl"),
                  [asdict(result) for result in results])
    _atomic_jsonl(path, rows)
    return path
