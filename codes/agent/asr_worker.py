"""Isolated offline ASR stage. Run with the tested ASR Python environment."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from .audio_inputs import SPLITS, model_dir_files, resolve_audio, sha


from codes.zaic_asr.config import MODEL_ID as ASR_MODEL, REVISION as ASR_REVISION     # single source of truth


def create_recognizer(device, model_dir=None, beams=1):
    """Use the ASR library directly, without importing development exporters.

    `model_dir` (a fine-tuned local folder) and `beams` are a development option: the library stays unchanged and
    the choice is recorded in the worker manifest as `custom_model`, which recognition verifies.
    """
    from codes.zaic_asr import ASR, configure_determinism
    configure_determinism(0)
    if model_dir is None:
        recognizer = ASR(ASR_MODEL, device=device, language="vi", revision=ASR_REVISION,
                         offline=True, memory_cache=False)
    else:
        recognizer = ASR(str(model_dir), device=device, language="vi", revision=None,
                         offline=True, memory_cache=False)
        if beams != 1:
            library_kwargs = recognizer._generate_kwargs
            recognizer._generate_kwargs = lambda: {**library_kwargs(), "num_beams": beams}
    recognizer.warmup()
    return recognizer


def recognize_jobs(jobs, *, recognizer, data_root, split, batch_size, synchronize=lambda: None,
                   reset_peak=lambda: None, peak_memory=lambda: None, clock=time.monotonic):
    for job in jobs:
        paths = [resolve_audio(data_root, split, clip["audio"]) for clip in job["clips"]]
        if any(sha(path) != clip["audio_sha256"] for path, clip in zip(paths, job["clips"])):
            raise ValueError("audio changed after manifest creation")
        reset_peak()
        synchronize()
        started = clock()
        texts = recognizer.transcribe_many(paths, batch_size=min(len(paths), batch_size))
        synchronize()
        elapsed = clock() - started
        if len(texts) != len(paths) or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("incomplete or empty recognition; no fallback permitted")
        yield {"id": job["id"], "clips": [{**clip, "text": text} for clip, text in zip(job["clips"], texts)],
               "asr_seconds": elapsed, "peak_allocated_gib": peak_memory()}


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="fine-tuned local ASR folder instead of the pinned hub model (development)")
    parser.add_argument("--beams", type=int, default=1, help="beam width; only with --model-dir")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("batch size must be positive")
    if args.beams < 1 or (args.beams != 1 and args.model_dir is None):
        parser.error("--beams must be >= 1 and needs --model-dir")
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error(f"model folder not found: {args.model_dir}")
    output = args.output_dir.resolve()
    if output.is_relative_to(args.data_root.resolve()) or output.exists():
        parser.error("choose a new worker output directory outside organizer data")
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    model_dir = args.model_dir.resolve() if args.model_dir else None
    recognizer = create_recognizer(args.device, model_dir, args.beams)
    import torch
    cuda = args.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else lambda: None
    sync()
    if model_dir is None:
        actual_revision = getattr(recognizer._pipe.model.config, "_commit_hash", None)
        if actual_revision != ASR_REVISION:
            raise RuntimeError(f"ASR model revision differs: {actual_revision}")
    else:
        actual_revision = None
    metadata = {"model_id": str(model_dir) if model_dir else ASR_MODEL, "revision": actual_revision, "language": "vi",
                "device": args.device, "dtype": "float16" if cuda else "float32", "batch_size": args.batch_size,
                "seed": 0, "do_sample": False, "num_beams": args.beams, "cache_reuse": False,
                "torch": torch.__version__, "transformers": version("transformers"),
                "numpy": version("numpy"), "jobs_sha256": sha(args.jobs),
                "library_settings": recognizer.settings(),
                "asr_source_sha256": {name: sha(Path(__file__).resolve().parents[1] / "zaic_asr" / name)
                                      for name in ("__init__.py", "model.py", "audio.py", "config.py", "fingerprint.py", "runtime.py")},
                "batch_policy": "min(sample_clips, configured_batch_size)",
                "startup_seconds": time.monotonic() - started}
    if model_dir is not None:
        metadata["custom_model"] = {"dir": str(model_dir), "files_sha256": model_dir_files(model_dir), "beams": args.beams}
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (output / "recognized.jsonl").open("x", encoding="utf-8") as handle:
        for index, row in enumerate(recognize_jobs(jobs, recognizer=recognizer, data_root=args.data_root,
                split=args.split, batch_size=args.batch_size, synchronize=sync,
                reset_peak=torch.cuda.reset_peak_memory_stats if cuda else lambda: None,
                peak_memory=(lambda: torch.cuda.max_memory_allocated() / 2**30) if cuda else lambda: None), 1):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            print(f"ASR {index}/{len(jobs)} {row['id']}: {len(row['clips'])} clips, {row['asr_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
