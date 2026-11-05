"""Isolated offline ASR stage. Run with the tested ASR Python environment."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from .audio_inputs import SPLITS, resolve_audio, sha


ASR_MODEL = "vinai/PhoWhisper-small"
ASR_REVISION = "a86b604c346caf7148c37512eafe783a16420adb"


def create_recognizer(device):
    """Use the ASR library directly, without importing development exporters."""
    from codes.zaic_asr import ASR, configure_determinism
    configure_determinism(0)
    recognizer = ASR(ASR_MODEL, device=device, language="vi", revision=ASR_REVISION,
                     offline=True, memory_cache=False)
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
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("batch size must be positive")
    output = args.output_dir.resolve()
    if output.is_relative_to(args.data_root.resolve()) or output.exists():
        parser.error("choose a new worker output directory outside organizer data")
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    recognizer = create_recognizer(args.device)
    import torch
    cuda = args.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else lambda: None
    sync()
    actual_revision = getattr(recognizer._pipe.model.config, "_commit_hash", None)
    if actual_revision != ASR_REVISION:
        raise RuntimeError(f"ASR model revision differs: {actual_revision}")
    metadata = {"model_id": ASR_MODEL, "revision": actual_revision, "language": "vi",
                "device": args.device, "dtype": "float16" if cuda else "float32", "batch_size": args.batch_size,
                "seed": 0, "do_sample": False, "num_beams": 1, "cache_reuse": False,
                "torch": torch.__version__, "transformers": version("transformers"),
                "numpy": version("numpy"), "jobs_sha256": sha(args.jobs),
                "library_settings": recognizer.settings(),
                "asr_source_sha256": {name: sha(Path(__file__).resolve().parents[1] / "zaic_asr" / name)
                                      for name in ("__init__.py", "model.py", "audio.py", "config.py", "fingerprint.py", "runtime.py")},
                "batch_policy": "min(sample_clips, configured_batch_size)",
                "startup_seconds": time.monotonic() - started}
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
