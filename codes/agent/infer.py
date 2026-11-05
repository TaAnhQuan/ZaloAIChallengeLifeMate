"""Offline raw-audio train/public inference with isolated ASR and actual exports.

Every invocation is a new trial: fresh output directory, no resume, no automatic
retry, no transcript-cache/reference fallback. Full public coverage produces a
submission; filtered runs and all train runs produce a preview.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from .audio_inputs import SPLITS, make_audio_jobs, recognized_request, sha
from .demonstrations import load_demonstrations
from .guards import GUARD_MODES
from .prompts import build_messages
from .runner import Limits, run_sample
from .runtime import load_runtime
from .submission import write_results


ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def select_records(records, *, ids=None, limit=None):
    all_ids = [r["id"] for r in records]
    if not all_ids or any(not isinstance(sid, str) or not sid for sid in all_ids) or len(set(all_ids)) != len(all_ids):
        raise ValueError("input IDs must be nonempty and unique")
    if ids is not None and limit is not None:
        raise ValueError("choose IDs or limit")
    if ids is not None:
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(all_ids):
            raise ValueError("requested IDs must be unique and present in the split")
        wanted = set(ids)
        return [r for r in records if r["id"] in wanted]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be positive")
    return records[:limit] if limit is not None else records


def execute_requests(records, requests, *, runtime, backend, data_root, split, output,
                     limits, guard_mode, demonstrations, asr_rows):
    """Append each trustworthy result; failed snapshots block the final artifact."""
    if not records or len(records) != len(requests) or len(records) != len(asr_rows):
        raise ValueError("request/recognition coverage differs; no environments created")
    if [r["id"] for r in records] != [r["id"] for r in asr_rows]:
        raise ValueError("recognized sample order differs; no environments created")
    results, timings = [], []
    with (output / "checkpoint.jsonl").open("x", encoding="utf-8") as checkpoint:
        for record, request, audio in zip(records, requests, asr_rows):
            sid = record["id"]
            backend.torch.cuda.reset_peak_memory_stats()
            offset = len(backend.generations)
            result = run_sample(sid, request, backend=backend,
                env_factory=lambda sid=sid: runtime.ToolEnv(split, sid, root=data_root),
                limits=limits, guard_mode=guard_mode, demonstrations=demonstrations)
            timing = {"id": sid, "asr_seconds": audio["asr_seconds"],
                      "agent_seconds": result.elapsed_seconds,
                      "asr_plus_agent_seconds": audio["asr_seconds"] + result.elapsed_seconds,
                      "asr_peak_allocated_gib": audio["peak_allocated_gib"],
                      "agent_peak_allocated_gib": backend.torch.cuda.max_memory_allocated() / 2**30}
            checkpoint.write(json.dumps({"timing": timing, "generations": backend.generations[offset:],
                                        "result": asdict(result)},
                                        ensure_ascii=False, allow_nan=False) + "\n")
            checkpoint.flush()
            if result.submission is None:
                raise RuntimeError(f"missing trustworthy snapshot for {sid}; checkpoint retained; no retry")
            results.append(result)
            timings.append(timing)
            print(f"AGENT {len(results)}/{len(records)} {sid}: {result.termination_reason}, "
                  f"ASR+agent {timing['asr_plus_agent_seconds']:.2f}s", flush=True)
    return results, timings


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--asr-python", type=Path, required=True)
    parser.add_argument("--asr-device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--model", choices=("qwen3", "qwen3.5"), default="qwen3.5")
    parser.add_argument("--guard-mode", choices=GUARD_MODES, default="off")
    parser.add_argument("--demonstrations", type=Path)
    parser.add_argument("--seconds", type=float, default=28)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+")
    group.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    limits = Limits(seconds=args.seconds)
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.is_relative_to(data) or output.exists():
        parser.error("choose a fresh output directory outside organizer data; runs are not resumed")
    if not args.asr_python.is_file() or args.asr_batch_size <= 0:
        parser.error("ASR Python must exist and batch size must be positive")
    source, catalog_path = data / args.split / f"{args.split}.jsonl", data / args.split / f"{args.split}_tools_catalog.json"
    all_records = read_jsonl(source)
    records = select_records(all_records, ids=args.ids, limit=args.limit)
    jobs = make_audio_jobs(records, data_root=data, split=args.split)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    demonstrations = None
    if args.demonstrations:
        # Public deployments need only their split and the static artifact.
        # Its hash records training origin; current public schemas remain
        # authoritative. Never open train files in the public inference path.
        demonstrations = load_demonstrations(args.demonstrations,
            excluded_ids=[r["id"] for r in records],
            dataset_sha256=sha(source) if args.split == "train" else None,
            catalog_sha256=sha(catalog_path) if args.split == "train" else None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(ROOT / ".runtime/huggingface"))
    output.mkdir(parents=True)
    manifest = {"split": args.split, "ids": [r["id"] for r in records],
        "full_input_count": len(all_records), "dataset_sha256": sha(source), "catalog_sha256": sha(catalog_path),
        "audio_source": "raw WAV; no transcript cache or reference fallback", "limits": asdict(limits),
        "guard_mode": args.guard_mode, "protocol": "grounded", "constrain_json": True,
        "asr_python": str(args.asr_python.resolve()), "agent_python": sys.executable,
        "demonstrations": {"sha256": sha(args.demonstrations), "source_ids": list(demonstrations.source_ids)} if demonstrations else None,
        "timing": "ASR batch stage followed by agent batch stage; summed per-sample processing excludes startup, queueing and export",
        "source_sha256": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    job_path = output / "audio_jobs.json"
    job_path.write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n")
    try:
        asr_started = time.monotonic()
        command = [str(args.asr_python.absolute()), "-B", "-m", "codes.agent.asr_worker", "--jobs", str(job_path),
                   "--data-root", str(data), "--split", args.split, "--output-dir", str(output / "asr"),
                   "--device", args.asr_device, "--batch-size", str(args.asr_batch_size)]
        print(f"ASR stage: {len(jobs)} samples, {sum(len(j['clips']) for j in jobs)} clips", flush=True)
        with (output / "asr_worker.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, check=True)
        asr_stage_seconds = time.monotonic() - asr_started
        audio_rows = read_jsonl(output / "asr/recognized.jsonl")
        if len(audio_rows) != len(jobs) or [r["id"] for r in audio_rows] != manifest["ids"]:
            raise ValueError("ASR output IDs/coverage differ; no sample environments created")
        requests = [recognized_request(r, j, a, catalog=catalog) for r, j, a in zip(records, jobs, audio_rows)]
        manifest["recognized_sha256"] = sha(output / "asr/recognized.jsonl")
        manifest["asr"] = json.loads((output / "asr/manifest.json").read_text())
        agent_started = time.monotonic()
        from .backend import TransformersBackend
        backend = TransformersBackend(args.model, constrain_json=True)
        backend.generate([{"role": "user", "content": 'Reply only with {"action":"finish"}.'}],
                         max_new_tokens=64, deadline=time.monotonic() + 120)
        backend.generations.clear()
        manifest["agent"] = backend.provenance
        initial_tokens = {}
        for record, request in zip(records, requests):
            messages = build_messages(request, demonstrations=demonstrations)
            prompt = backend.tokenizer.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            count = len(backend.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            if count + limits.max_new_tokens > backend.context_limit:
                raise ValueError(f"initial context overflow for {record['id']}; no sample environments created")
            initial_tokens[record["id"]] = count
        manifest["initial_prompt_tokens"] = initial_tokens
        agent_startup_seconds = time.monotonic() - agent_started
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        runtime = load_runtime(data, args.split)
        results, timings = execute_requests(records, requests, runtime=runtime, backend=backend,
            data_root=data, split=args.split, output=output, limits=limits, guard_mode=args.guard_mode,
            demonstrations=demonstrations, asr_rows=audio_rows)
        complete = args.split == "public_test" and args.ids is None and args.limit is None
        export_started = time.monotonic()
        artifact = write_results(results, output_dir=output, expected_ids=manifest["ids"], complete=complete)
        elapsed = [t["asr_plus_agent_seconds"] for t in timings]
        summary = {"status": "completed", "n_samples": len(results), "artifact": artifact.name,
            "complete_public_coverage": complete, "terminations": dict(Counter(r.termination_reason for r in results)),
            "controller_completed": sum(r.status == "completed" for r in results),
            "asr_stage_seconds_including_startup": asr_stage_seconds,
            "agent_startup_seconds": agent_startup_seconds, "export_seconds": time.monotonic() - export_started,
            "wall_seconds_including_startup": time.monotonic() - started,
            "asr_plus_agent_median": statistics.median(elapsed), "asr_plus_agent_max": max(elapsed),
            "asr_plus_agent_within_30s": sum(t <= 30 for t in elapsed), "samples": timings,
            "limitation": "structure/coverage only; no accuracy scoring or competition timing compliance claim"}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {artifact}; full public coverage: {complete}", flush=True)
    except Exception as exc:
        (output / "failure.json").write_text(json.dumps({"type": type(exc).__name__, "message": str(exc),
            "wall_seconds": time.monotonic() - started, "retry": "none; use a new output directory for a new trial"}, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
