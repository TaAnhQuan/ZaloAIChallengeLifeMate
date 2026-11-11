"""Create fresh, verified recognition for a frozen ID manifest, without an LLM."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from .audio_inputs import make_audio_jobs, sha
from .recognition import ROOT, load_recognition, selected_inputs, source_hashes


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=("train", "public_test"), required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--asr-python", type=Path, required=True)
    parser.add_argument("--asr-device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--asr-model-dir", type=Path, default=None,
                        help="development: fine-tuned local ASR folder instead of the pinned hub model")
    parser.add_argument("--asr-beams", type=int, default=1, help="beam width; only with --asr-model-dir")
    parser.add_argument("--asr-model-manifest", type=Path, default=None,
                        help="optional model manifest; when given the folder is verified file by file first")
    args = parser.parse_args(argv)
    if args.asr_model_manifest is not None:
        if args.asr_model_dir is None:
            parser.error("--asr-model-manifest needs --asr-model-dir")
        from .asr_model_manifest import verify_model_dir
        try:
            verify_model_dir(args.asr_model_dir, args.asr_model_manifest)
        except (ValueError, OSError) as exc:
            parser.error(f"ASR model folder rejected: {exc}")
    if args.asr_beams < 1 or (args.asr_beams != 1 and args.asr_model_dir is None):
        parser.error("--asr-beams must be >= 1 and needs --asr-model-dir")
    if args.asr_model_dir is not None and not args.asr_model_dir.is_dir():
        parser.error(f"ASR model folder not found: {args.asr_model_dir}")
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.exists() or output.is_relative_to(data):
        parser.error("choose a fresh directory outside organizer data; no resume or retries")
    if not args.asr_python.is_file() or args.asr_batch_size <= 0:
        parser.error("ASR Python must exist and batch size must be positive")
    records, _, selection = selected_inputs(data, args.split, args.ids_file)
    jobs = make_audio_jobs(records, data_root=data, split=args.split)
    started = time.monotonic()
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "status": "preparing", "split": args.split,
                "ids": [r["id"] for r in records], "ids_file_sha256": sha(args.ids_file),
                "dataset_sha256": selection["dataset_sha256"], "catalog_sha256": selection["catalog_sha256"],
                "source_sha256": source_hashes(), "asr_device": args.asr_device,
                "asr_batch_size": args.asr_batch_size, "asr_python": str(args.asr_python.absolute()),
                "audio_source": "raw WAV; no reference or transcript-cache fallback"}
    write_json(output / "manifest.json", manifest)
    write_json(output / "audio_jobs.json", jobs)
    command = [str(args.asr_python.absolute()), "-B", "-m", "codes.agent.asr_worker",
               "--jobs", str(output / "audio_jobs.json"), "--data-root", str(data), "--split", args.split,
               "--output-dir", str(output / "asr"), "--device", args.asr_device,
               "--batch-size", str(args.asr_batch_size)]
    if args.asr_model_dir is not None:
        command += ["--model-dir", str(args.asr_model_dir.resolve()), "--beams", str(args.asr_beams)]
        manifest["custom_asr_model"] = {"dir": str(args.asr_model_dir.resolve()), "beams": args.asr_beams}
        write_json(output / "manifest.json", manifest)
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    environment.setdefault("HF_HOME", str(ROOT / ".runtime/huggingface"))
    print(f"Fresh ASR: {len(jobs)} samples, {sum(len(j['clips']) for j in jobs)} clips", flush=True)
    try:
        with (output / "asr_worker.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        _, rows, _ = load_recognition(output, data_root=data, split=args.split,
                                      ids_file=args.ids_file, require_ready=False)
        manifest.update(status="ready", recognized_sha256=sha(output / "asr/recognized.jsonl"),
                        worker_manifest_sha256=sha(output / "asr/manifest.json"),
                        n_samples=len(rows), n_clips=sum(len(r["clips"]) for r in rows),
                        wall_seconds=time.monotonic() - started)
        write_json(output / "manifest.json", manifest)
        load_recognition(output, data_root=data, split=args.split, ids_file=args.ids_file)
        print(f"Verified {len(rows)} samples; ready: {output}", flush=True)
    except Exception as exc:
        manifest["status"] = "failed"
        write_json(output / "manifest.json", manifest)
        write_json(output / "failure.json", {"type": type(exc).__name__, "message": str(exc),
                                             "retry": "none; partial output retained; use a new directory"})
        raise


if __name__ == "__main__":
    main()
