"""Persistent ASR process for the per-sample Docker entry point (`docker_predict`). Run with the ASR Python environment.

Protocol on stdin/stdout, one JSON object per line (everything else goes to stderr):
  <- {"event": "ready", "load_seconds": ..., "model": ..., "beams": ..., "manifest_sha256": ...}      after the model is loaded
  -> {"op": "transcribe", "paths": ["a.wav", ...]}      <- {"ok": true, "texts": [...], "seconds": ...}
  -> {"op": "quit"}
A fine-tuned folder (`--model-dir`) is verified file by file against its manifest before it is loaded (fails closed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .asr_model_manifest import verify_model_dir


def emit(channel, payload: dict) -> None:
    channel.write(json.dumps(payload, ensure_ascii=False) + "\n")
    channel.flush()


def serve(recognizer, stdin, stdout, *, batch_size: int = 8) -> int:
    served = 0
    for line in stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        if request.get("op") == "quit":
            break
        try:
            paths = request["paths"]
            started = time.perf_counter()
            texts = recognizer.transcribe_many(paths, batch_size=min(len(paths), batch_size))
            emit(stdout, {"ok": True, "texts": texts, "seconds": time.perf_counter() - started})
            served += 1
        except Exception as exc:                       # report, keep serving; the caller decides what to do
            emit(stdout, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return served


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.beams < 1 or (args.beams != 1 and args.model_dir is None):
        parser.error("--beams must be >= 1 and needs --model-dir")
    channel = sys.stdout
    sys.stdout = sys.stderr                            # stray prints must not corrupt the protocol
    os.environ["HF_HUB_OFFLINE"] = "1"
    verified = None
    if args.model_dir is not None:
        verified = verify_model_dir(args.model_dir, args.manifest)
    started = time.perf_counter()
    from .asr_worker import create_recognizer
    recognizer = create_recognizer(args.device, args.model_dir.resolve() if args.model_dir else None, args.beams)
    emit(channel, {"event": "ready", "load_seconds": time.perf_counter() - started, "beams": args.beams,
                   "model": str(args.model_dir) if args.model_dir else "pinned hub model",
                   "manifest_sha256": verified["manifest_sha256"] if verified else None})
    serve(recognizer, sys.stdin, channel, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
