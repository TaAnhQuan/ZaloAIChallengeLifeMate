"""Per-file manifest for a fine-tuned local ASR model folder, and the check that refuses a folder that differs from it.

The manifest lists every top-level file of the folder (sha256 and size), the parameter count taken from the
safetensors header, and where the model came from. `verify_model_dir` fails closed: a missing, extra, changed or
resized file, a different parameter count or a malformed manifest raises ValueError. The manifest may live inside the
folder (then it is not listed in itself) or next to it.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path

MANIFEST_NAME = "model_manifest.json"
FORMAT_VERSION = 1
WEIGHTS_NAME = "model.safetensors"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safetensors_param_count(path) -> int:
    """Sum of tensor sizes from the safetensors header (no tensor data is read)."""
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length <= 0 or length > 100 * 1024 * 1024:
            raise ValueError("invalid safetensors header")
        header = json.loads(handle.read(length))
    return sum(math.prod(entry["shape"]) for name, entry in header.items() if name != "__metadata__")


def folder_files(model_dir) -> dict[str, dict]:
    """sha256 and byte size of every top-level file except the manifest itself."""
    model_dir = Path(model_dir)
    return {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in sorted(model_dir.iterdir()) if p.is_file() and p.name != MANIFEST_NAME}


def build_manifest(model_dir, *, base_model: str, base_revision: str, recipe: dict | None = None,
                   run_json: Path | None = None, seeds: dict | None = None, versions: dict | None = None) -> dict:
    model_dir = Path(model_dir)
    weights = model_dir / WEIGHTS_NAME
    if not weights.is_file():
        raise ValueError(f"{WEIGHTS_NAME} not found in {model_dir}")
    if not re.fullmatch(r"[0-9a-f]{40}", base_revision):
        raise ValueError("base_revision must be a 40-character commit hash")
    manifest = {"format_version": FORMAT_VERSION, "folder": model_dir.name, "base_model": base_model,
                "base_revision": base_revision, "weights_file": WEIGHTS_NAME,
                "parameter_count": safetensors_param_count(weights), "files": folder_files(model_dir),
                "recipe": recipe, "seeds": seeds, "versions": versions}
    if run_json is not None:
        manifest["run_json"] = {"path": str(run_json), "sha256": sha256_file(run_json)}
    return manifest


def verify_model_dir(model_dir, manifest_path=None) -> dict:
    """Return {manifest_sha256, parameter_count, files{name: sha256}, base_model, base_revision, dir} or raise ValueError."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise ValueError(f"model folder not found: {model_dir}")
    manifest_path = Path(manifest_path) if manifest_path else model_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError(f"model manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"model manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported model manifest format")
    listed = manifest.get("files")
    if (not isinstance(listed, dict) or not listed or
            any(not isinstance(v, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(v.get("sha256"))) or
                type(v.get("bytes")) is not int for v in listed.values())):
        raise ValueError("model manifest has an invalid file list")
    if MANIFEST_NAME in listed:
        raise ValueError("model manifest must not list itself")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("base_revision"))) or not manifest.get("base_model"):
        raise ValueError("model manifest lacks a base model revision")
    actual = {p.name for p in model_dir.iterdir() if p.is_file() and p.name != MANIFEST_NAME}
    if actual != set(listed):
        extra, missing = sorted(actual - set(listed)), sorted(set(listed) - actual)
        raise ValueError(f"model folder files differ from the manifest (extra {extra[:3]}, missing {missing[:3]})")
    for name, entry in listed.items():
        path = model_dir / name
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"model file changed since the manifest was made: {name}")
    weights = manifest.get("weights_file", WEIGHTS_NAME)
    if weights not in listed:
        raise ValueError("model manifest does not list its weights file")
    count = safetensors_param_count(model_dir / weights)
    if count != manifest.get("parameter_count"):
        raise ValueError(f"parameter count {count} differs from the manifest {manifest.get('parameter_count')}")
    return {"manifest_sha256": sha256_file(manifest_path), "parameter_count": count,
            "files": {name: entry["sha256"] for name, entry in listed.items()},
            "base_model": manifest["base_model"], "base_revision": manifest["base_revision"],
            "dir": str(model_dir.resolve())}
