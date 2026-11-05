"""Transcribe user-history (or final-request) audio, resume checkpoints, and audit recognition.

Run from the repository root: python -m codes.asr_tools.history --dry-run
Add --split public_test for the public-test history (no gold text, so coverage only).
Add --kind final to transcribe each sample's final request instead (default output: <split>_final_verified.jsonl).
Gold references are used only in exported records and the quality report.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time

from .audit import write_audit
from codes.zaic_asr.config import MODEL_ID
from codes.zaic_asr.fingerprint import audio_fingerprint


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def key(row: dict) -> tuple[str, str]:
    return row["id"], row["kind"]


def _checked_audio_path(where: str, audio: str) -> PurePosixPath:
    relative = PurePosixPath(audio)
    if (relative.is_absolute() or ".." in relative.parts or "\\" in audio
            or not relative.parts or relative.parts[0] != "audio" or relative.suffix.lower() != ".wav"):
        raise ValueError(f"{where}: unsafe or unsupported audio path")
    return relative


def _gold_text(split: str, where: str, text) -> str | None:
    """Only train has gold text; other splits get ref=None."""
    if split != "train":
        return None
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{where}: missing training reference")
    return text


def collect_items(data_root: Path, split: str = "train", kind: str = "history") -> tuple[list[dict], str]:
    """Audio to transcribe: user-history clips ("history") or one final request per sample ("final")."""
    if kind not in ("history", "final"):
        raise ValueError(f"unknown audio kind: {kind}")
    raw = (data_root / split / f"{split}.jsonl").read_bytes()
    items, seen = [], set()
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        sid = record["id"]
        if sid in seen:
            raise ValueError(f"duplicate sample id: {sid}")
        seen.add(sid)
        if kind == "final":
            where = f"{sid} final request"
            relative = _checked_audio_path(where, record["audio"])
            items.append({"id": sid, "kind": "final", "turn_index": None,
                          "path": (PurePosixPath(split) / relative).as_posix(),
                          "ref": _gold_text(split, where, record.get("audio_text"))})
            continue
        for i, turn in enumerate(record["history"]):
            if turn["role"] != "user":
                continue
            where = f"{sid} history turn {i}"
            relative = _checked_audio_path(where, turn["audio"])
            items.append({"id": sid, "kind": f"u{i}", "turn_index": i,
                          "path": (PurePosixPath(split) / relative).as_posix(),
                          "ref": _gold_text(split, where, turn.get("audio_text"))})
    if not items:
        raise ValueError(f"no {kind} audio found")
    return items, hashlib.sha256(raw).hexdigest()


def collect_history(data_root: Path, split: str = "train") -> tuple[list[dict], str]:
    return collect_items(data_root, split, "history")


def write_json_atomic(path: Path, value) -> None:
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint(path: Path, items: list[dict], completed: dict) -> None:
    text = "".join(json.dumps(completed[key(item)], ensure_ascii=False) + "\n"
                   for item in items if key(item) in completed)
    write_atomic(path, text)


def load_completed(path: Path, items: list[dict]) -> dict:
    if not path.exists():
        return {}
    expected = {key(item): item for item in items}
    completed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        identity = key(row)
        if identity in completed or identity not in expected:
            raise ValueError(f"duplicate or unknown transcript key: {identity}")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("audio_sha256"), str):
            raise ValueError(f"invalid checkpoint row: {identity}")
        if any(row.get(field) != expected[identity][field] for field in ["path", "ref", "turn_index"]):
            raise ValueError(f"checkpoint source differs from dataset: {identity}")
        completed[identity] = row
    return completed


def transcribe_batches(items: list[dict], selected: list[dict], completed: dict, *, data_root: Path,
                       output: Path, predictor_factory, batch_size: int) -> None:
    """Only audio paths reach the recognizer. Checkpoint after each whole batch."""
    predictor, pending = None, []
    total = len(selected)
    for i, item in enumerate(selected, 1):
        path = data_root / item["path"]
        digest = audio_fingerprint(path)
        previous = completed.get(key(item))
        if previous and previous["audio_sha256"] != digest:
            raise ValueError(f"audio changed for {key(item)}; use a new output file")
        if not previous or not previous["text"].strip():
            pending.append((item, path, digest))
        if pending and (len(pending) == batch_size or i == total):
            if predictor is None:
                predictor = predictor_factory()
            texts = predictor.transcribe_many([path for _, path, _ in pending], batch_size=batch_size)
            if len(texts) != len(pending) or any(not isinstance(t, str) for t in texts):
                raise ValueError("recognizer returned invalid or incomplete batch results")
            for (source, _, audio_hash), text in zip(pending, texts):
                completed[key(source)] = {**source, "text": text.strip(), "audio_sha256": audio_hash}
            checkpoint(output, items, completed)
            pending.clear()
            print(f"Clips checked: {i}/{total}; saved: {len(completed)}", flush=True)
    print(f"Checked {total} selected audio files; checkpoint has {len(completed)} clips", flush=True)


def package_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for name in ["torch", "transformers", "numpy", "scipy"]:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def make_predictor(args, resolved_revision=None):
    print(f"Initializing ASR dependencies for {args.device}", flush=True)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    # os.environ.setdefault("HF_ENDPOINT", os.environ.get("ZAIC_HF_ENDPOINT", "https://hf-mirror.com"))
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".runtime" / "huggingface"))
    import torch
    from codes.zaic_asr.model import ASR
    from codes.zaic_asr.runtime import configure_determinism

    configure_determinism(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use a GPU environment or --device cpu")
    recognizer = ASR(args.model, device=args.device, language="vi",
                     revision=args.revision or resolved_revision)
    print(f"Loading {args.model} ({'offline cache' if args.offline else 'cache/download'})", flush=True)
    recognizer._load()
    print("ASR model ready", flush=True)
    return recognizer


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--split", choices=("train", "public_test"), default="train")
    parser.add_argument("--kind", choices=("history", "final"), default="history",
                        help="history: user turns before the request; final: the request itself")
    parser.add_argument("--output", type=Path,
                        help="default: asr_output/<split>_history.jsonl or <split>_final_verified.jsonl")
    parser.add_argument("--report-dir", type=Path,
                        help="default: reports/history-asr[-<split>] or reports/final-asr[-<split>]")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", help="Hugging Face model revision or commit")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 (default) or cpu")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=positive_int, help="number of audio clips, not samples")
    parser.add_argument("--review-size", type=positive_int, default=40)
    parser.add_argument("--offline", action="store_true", help="use only locally cached model files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="check audio coverage and write manifest; no model needed")
    mode.add_argument("--audit-only", action="store_true", help="score an existing checkpoint; no model needed")
    args = parser.parse_args(argv)
    stem = "history" if args.kind == "history" else "final_verified"
    output = args.output or PROJECT_ROOT / "asr_output" / f"{args.split}_{stem}.jsonl"
    report_name = "history-asr" if args.kind == "history" else "final-asr"
    report_dir = args.report_dir or PROJECT_ROOT / "reports" / (
        report_name if args.split == "train" else f"{report_name}-{args.split}")
    data_root, output, report_dir = args.data_root.resolve(), output.resolve(), report_dir.resolve()
    if output.is_relative_to(data_root) or report_dir.is_relative_to(data_root):
        parser.error("outputs must be outside the organizer's data directory")
    metadata_path = output.with_suffix(".meta.json")
    started = time.perf_counter()
    try:
        items, dataset_hash = collect_items(data_root, args.split, args.kind)
        selected = items[:args.limit] if args.limit else items
        completed = load_completed(output, items)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        config = {"model": args.model, "revision": args.revision, "language": "vi", "seed": args.seed,
                  "batch_size": args.batch_size, "device": args.device, "decoding": "greedy-v1"}
        if completed and metadata.get("dataset_sha256") != dataset_hash:
            raise ValueError("checkpoint metadata is missing or dataset changed; use a new output file")
        if not args.dry_run and not args.audit_only and metadata and metadata.get("config") != config:
            raise ValueError("ASR configuration changed; use a new output file")
        if (completed and not args.dry_run and not args.audit_only
                and metadata.get("runtime_versions") != package_versions()):
            raise ValueError("ASR runtime versions changed; use a new output file")
        missing = [item["path"] for item in selected if not (data_root / item["path"]).is_file()]
        report_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(report_dir / "manifest.jsonl", "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in selected))
        failure = None
        if not args.dry_run and not args.audit_only and not missing:
            metadata = {**metadata, "schema_version": 1, "dataset_sha256": dataset_hash, "config": config,
                        "runtime_versions": package_versions()}
            write_json_atomic(metadata_path, metadata)

            def predictor_factory():
                predictor = make_predictor(args, metadata.get("resolved_model_revision"))
                model = getattr(getattr(predictor, "_pipe", None), "model", None)
                resolved = getattr(getattr(model, "config", None), "_commit_hash", None)
                if resolved:
                    metadata["resolved_model_revision"] = resolved
                write_json_atomic(metadata_path, metadata)
                return predictor

            try:
                transcribe_batches(items, selected, completed, data_root=data_root, output=output,
                                   predictor_factory=predictor_factory, batch_size=args.batch_size)
            except Exception as exc:
                failure = {"type": type(exc).__name__, "message": str(exc)}
                completed = load_completed(output, items)
        rows = [completed[key(item)] for item in selected if key(item) in completed]
        empty = sum(not row["text"].strip() for row in rows)
        status = "ready" if args.dry_run and not missing else "complete" if len(rows) == len(selected) and not empty and not missing and not failure else "incomplete"
        coverage = {"split": args.split, "kind": args.kind,
                    "mode": "dry_run" if args.dry_run else "audit_only" if args.audit_only else "transcribe",
                    "status": status, "n_history_total": len(items), "n_selected": len(selected),
                    "n_transcribed": len(rows), "n_empty": empty, "n_missing_audio": len(missing),
                    "missing_audio": missing, "dataset_sha256": dataset_hash, "provenance": metadata,
                    "elapsed_seconds": round(time.perf_counter() - started, 3), "failure": failure}
        if args.split == "train":
            summary = write_audit(report_dir, rows, coverage, review_size=args.review_size)
            print(f"{status}: {len(rows)}/{len(selected)} transcripts; {len(items)} total {args.kind} clips")
            print(f"Corpus WER: {summary['corpus_wer']}; reports: {report_dir}")
        else:
            # No gold text exists for this split, so there is nothing to score.
            write_json_atomic(report_dir / "summary.json", {
                **coverage, "corpus_wer": None,
                "note": "No reference text exists for this split; coverage only, no accuracy measured."})
            print(f"{status}: {len(rows)}/{len(selected)} transcripts; {len(items)} total {args.kind} clips")
            print(f"No accuracy measured for {args.split}; reports: {report_dir}")
        if failure:
            print(f"Transcription failed: {failure['type']}: {failure['message']}", file=sys.stderr)
        return 0 if status in {"ready", "complete"} else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ASR setup failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
