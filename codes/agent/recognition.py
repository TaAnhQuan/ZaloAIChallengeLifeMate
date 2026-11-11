"""Verified raw-audio recognition handoff. No model or ToolEnv is loaded here."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .asr_worker import ASR_MODEL, ASR_REVISION
from .audio_inputs import make_audio_jobs, model_dir_files, recognized_request, sha


ROOT = Path(__file__).resolve().parents[2]
ASR_FILES = ("__init__.py", "model.py", "audio.py", "config.py", "fingerprint.py", "runtime.py")
HANDOFF_FILES = ("prepare_asr.py", "recognition.py", "asr_worker.py", "audio_inputs.py", "inputs.py")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      object_pairs_hook=_pairs, parse_constant=_nonfinite)


def read_rows(path):
    return [json.loads(line, object_pairs_hook=_pairs, parse_constant=_nonfinite)
            for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def source_hashes():
    return {name: sha(Path(__file__).parent / name) for name in HANDOFF_FILES}


def selected_inputs(data_root, split, ids_file):
    """Validate the entire frozen selection, preserving organizer dataset order."""
    data = Path(data_root)
    if split not in ("train", "public_test"):
        raise ValueError("unsupported recognition split")
    source = data / split / f"{split}.jsonl"
    catalog_path = data / split / f"{split}_tools_catalog.json"
    selection = read_json(ids_file)
    for key, value in (("source_split", split), ("dataset_sha256", sha(source)),
                       ("catalog_sha256", sha(catalog_path))):
        if selection.get(key) != value:
            raise ValueError(f"frozen selection {key} differs")
    ids = selection.get("ids")
    if (not isinstance(ids, list) or not ids or
            any(not isinstance(sid, str) or not sid for sid in ids) or len(set(ids)) != len(ids)):
        raise ValueError("frozen IDs must be nonempty, unique strings")
    records = read_rows(source)
    all_ids = [r["id"] for r in records]
    if len(set(all_ids)) != len(all_ids) or not set(ids) <= set(all_ids):
        raise ValueError("unknown frozen IDs or duplicate dataset IDs")
    wanted = set(ids)
    return [r for r in records if r["id"] in wanted], read_json(catalog_path), selection


def _custom_model(metadata):
    """(dir, beams) of a development run with a fine-tuned local ASR folder, else None. Checks the folder's files."""
    custom = metadata.get("custom_model")
    if custom is None:
        return None
    if (not isinstance(custom, dict) or set(custom) != {"dir", "files_sha256", "beams"} or
            not isinstance(custom["dir"], str) or type(custom["beams"]) is not int or custom["beams"] < 1 or
            not isinstance(custom["files_sha256"], dict) or not custom["files_sha256"]):
        raise ValueError("invalid custom ASR model record")
    folder = Path(custom["dir"])
    if not folder.is_dir() or model_dir_files(folder) != custom["files_sha256"]:
        raise ValueError("custom ASR model folder is missing or changed; regenerate recognition")
    return custom["dir"], custom["beams"]


def validate_worker(metadata, jobs_path):
    custom = _custom_model(metadata)
    model_id, revision, beams = (ASR_MODEL, ASR_REVISION, 1) if custom is None else (custom[0], None, custom[1])
    expected = {"model_id": model_id, "revision": revision, "language": "vi",
                "seed": 0, "do_sample": False, "num_beams": beams, "cache_reuse": False,
                "jobs_sha256": sha(jobs_path),
                "batch_policy": "min(sample_clips, configured_batch_size)"}
    for key, value in expected.items():
        if type(metadata.get(key)) is not type(value) or metadata[key] != value:
            raise ValueError(f"ASR {key} differs")
    device = metadata.get("device")
    if device not in ("cuda:0", "cpu") or metadata.get("dtype") != ("float16" if device == "cuda:0" else "float32"):
        raise ValueError("ASR device/precision differs")
    if type(metadata.get("batch_size")) is not int or metadata["batch_size"] <= 0:
        raise ValueError("invalid ASR batch size")
    settings = metadata.get("library_settings", {})
    expected_settings = {"model": model_id, "revision": revision, "local_model": custom is not None,
                         "language": "vi", "device": device, "offline": True, "determinism_seed": 0,
                         "decoding": {"task": "transcribe", "do_sample": False, "num_beams": beams, "language": "vi"}}
    for key, value in expected_settings.items():
        if json.dumps(settings.get(key), sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"ASR library {key} differs")
    versions = settings.get("versions", {})
    if any(not isinstance(versions.get(name), str) or not versions[name] for name in ("torch", "transformers", "numpy", "scipy")):
        raise ValueError("missing ASR dependency versions")
    if any(metadata.get(name) != versions[name] for name in ("torch", "transformers", "numpy")):
        raise ValueError("ASR dependency versions disagree")
    if metadata.get("asr_source_sha256") != {name: sha(ROOT / "codes/zaic_asr" / name) for name in ASR_FILES}:
        raise ValueError("ASR library source changed; regenerate recognition")


def load_recognition(run_dir, *, data_root, split, ids_file, require_ready=True):
    """Verify full coverage before any subset is consumed; never use old caches.

    Hashes detect stale/mixed local artifacts, not maliciously forged manifests.
    Source changes require a fresh run instead of relabeling historical output.
    """
    run = Path(run_dir)
    manifest = read_json(run / "manifest.json")
    records, catalog, selection = selected_inputs(data_root, split, ids_file)
    expected = {"schema_version": 1, "split": split, "ids": [r["id"] for r in records],
                "dataset_sha256": selection["dataset_sha256"], "catalog_sha256": selection["catalog_sha256"],
                "ids_file_sha256": sha(ids_file), "source_sha256": source_hashes()}
    if any(json.dumps(manifest.get(k), sort_keys=True) != json.dumps(v, sort_keys=True) for k, v in expected.items()):
        raise ValueError("recognition manifest provenance/selection differs")
    if require_ready and manifest.get("status") != "ready":
        raise ValueError("recognition run is not ready")
    jobs_path, rows_path = run / "audio_jobs.json", run / "asr/recognized.jsonl"
    jobs = read_json(jobs_path)
    if json.dumps(jobs, sort_keys=True) != json.dumps(make_audio_jobs(records, data_root=data_root, split=split), sort_keys=True):
        raise ValueError("audio jobs differ from current WAVs/history")
    worker_path = run / "asr/manifest.json"
    worker = read_json(worker_path)
    validate_worker(worker, jobs_path)
    if worker["device"] != manifest.get("asr_device") or worker["batch_size"] != manifest.get("asr_batch_size"):
        raise ValueError("ASR configuration differs from requested configuration")
    if require_ready and (manifest.get("recognized_sha256") != sha(rows_path) or
                          manifest.get("worker_manifest_sha256") != sha(worker_path)):
        raise ValueError("recognition artifact checksum differs")
    rows = read_rows(rows_path)
    if [r.get("id") for r in rows] != expected["ids"]:
        raise ValueError("recognized IDs/coverage/order differ")
    requests = {}
    for record, job, row in zip(records, jobs, rows):
        if set(row) != {"id", "clips", "asr_seconds", "peak_allocated_gib"}:
            raise ValueError("unexpected recognition row fields")
        for key in ("asr_seconds", "peak_allocated_gib"):
            value = row[key]
            if value is None and key == "peak_allocated_gib" and worker["device"] == "cpu":
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid recognition timing/memory")
        requests[record["id"]] = recognized_request(record, job, row, catalog=catalog)
    provenance = {"manifest_sha256": sha(run / "manifest.json"), "recognized_sha256": sha(rows_path),
                  "worker_manifest_sha256": sha(worker_path), "asr": worker, "n_samples": len(rows),
                  "n_clips": sum(len(row["clips"]) for row in rows)}
    return requests, rows, provenance
