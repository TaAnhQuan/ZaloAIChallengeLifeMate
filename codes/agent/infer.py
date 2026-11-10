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

from .asr_model_manifest import MANIFEST_NAME, verify_model_dir
from .audio_inputs import SPLITS, make_audio_jobs, recognized_request, sha
from .backend_select import add_backend_arguments, preflight_backend, select_backend
from .ollama_backend import LLM_LIMIT_BILLIONS, parameter_billions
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
                limits=limits, guard_mode=guard_mode, demonstrations=demonstrations,
                release=backend.is_production)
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
    parser.add_argument("--asr-model-dir", type=Path, default=None,
                        help="fine-tuned local ASR folder instead of the pinned hub model; needs a model manifest and "
                             "is verified file by file before and after the ASR stage (fails closed)")
    parser.add_argument("--asr-beams", type=int, default=1, help="beam width for --asr-model-dir (default 1 = greedy)")
    parser.add_argument("--asr-model-manifest", type=Path, default=None,
                        help="default: <asr-model-dir>/model_manifest.json")
    parser.add_argument("--model", choices=("qwen3", "qwen3.5"), default="qwen3.5")
    parser.add_argument("--guard-mode", choices=GUARD_MODES, default="off")
    add_backend_arguments(parser)
    parser.add_argument("--dev-submission", action="store_true",
                        help="DEVELOPMENT: with a local Ollama backend, also write a complete submission.jsonl "
                             "(same format as a release run) from an unfiltered public_test run. Marked "
                             "dev_submission=true / production_backend=false in summary.json and manifest.json; "
                             "refused for models of 5B parameters or more. Not a release artifact.")
    parser.add_argument("--demonstrations", type=Path)
    parser.add_argument("--seconds", type=float, default=28)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+")
    group.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    limits = Limits(seconds=args.seconds)
    args.constrain_json = True                         # this runner always constrains the action JSON
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.is_relative_to(data) or output.exists():
        parser.error("choose a fresh output directory outside organizer data; runs are not resumed")
    if not args.asr_python.is_file() or args.asr_batch_size <= 0:
        parser.error("ASR Python must exist and batch size must be positive")
    asr_custom = None
    if args.asr_beams < 1 or (args.asr_beams != 1 and args.asr_model_dir is None) or \
            (args.asr_model_manifest is not None and args.asr_model_dir is None):
        parser.error("--asr-beams must be >= 1, and --asr-beams/--asr-model-manifest need --asr-model-dir")
    if args.asr_model_dir is not None:
        try:
            asr_custom = verify_model_dir(args.asr_model_dir, args.asr_model_manifest)
        except (ValueError, OSError) as exc:
            parser.error(f"ASR model folder rejected before any work started: {exc}")
        asr_custom["beams"] = args.asr_beams
    choice = preflight_backend(args)                   # fail before the slow ASR stage, not after it
    if args.dev_submission and choice.kind == "ollama":
        size = choice.info.get("details", {}).get("parameter_size")
        billions = parameter_billions(size)
        if billions is None or billions >= LLM_LIMIT_BILLIONS:
            parser.error(f"--dev-submission refused: {choice.tag} reports {size or 'an unknown size'}, which is not "
                         f"verifiably under the competition's {LLM_LIMIT_BILLIONS:g}B LLM limit")
        print("WARNING: --dev-submission writes submission.jsonl from a local Ollama model: development only, "
              "NOT the pinned runtime model and not a release artifact.", flush=True)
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
    if asr_custom:
        manifest["asr_custom_model"] = {k: asr_custom[k] for k in
                                        ("dir", "manifest_sha256", "parameter_count", "base_model", "base_revision", "beams")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    job_path = output / "audio_jobs.json"
    job_path.write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        asr_started = time.monotonic()
        command = [str(args.asr_python.absolute()), "-B", "-m", "codes.agent.asr_worker", "--jobs", str(job_path),
                   "--data-root", str(data), "--split", args.split, "--output-dir", str(output / "asr"),
                   "--device", args.asr_device, "--batch-size", str(args.asr_batch_size)]
        if asr_custom:
            command += ["--model-dir", asr_custom["dir"], "--beams", str(args.asr_beams)]
        print(f"ASR stage: {len(jobs)} samples, {sum(len(j['clips']) for j in jobs)} clips", flush=True)
        with (output / "asr_worker.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, check=True)
        asr_stage_seconds = time.monotonic() - asr_started
        audio_rows = read_jsonl(output / "asr/recognized.jsonl")
        if len(audio_rows) != len(jobs) or [r["id"] for r in audio_rows] != manifest["ids"]:
            raise ValueError("ASR output IDs/coverage differ; no sample environments created")
        requests = [recognized_request(r, j, a, catalog=catalog) for r, j, a in zip(records, jobs, audio_rows)]
        manifest["recognized_sha256"] = sha(output / "asr/recognized.jsonl")
        manifest["asr"] = json.loads((output / "asr/manifest.json").read_text(encoding="utf-8"))
        if asr_custom:                                  # the worker must have used exactly the folder we verified
            from .recognition import validate_worker
            validate_worker(manifest["asr"], job_path)
            used = manifest["asr"]["custom_model"]
            if (used["dir"] != asr_custom["dir"] or used["beams"] != args.asr_beams or
                    {k: v for k, v in used["files_sha256"].items() if k != MANIFEST_NAME} != asr_custom["files"]):
                raise ValueError("ASR worker used a different model folder or beam width than the verified one")
        agent_started = time.monotonic()
        backend = select_backend(args, choice=choice)
        manifest["backend"] = {"kind": choice.kind, "model": choice.tag or args.model,
                               "production": backend.is_production,
                               "dev_submission": bool(args.dev_submission and not backend.is_production)}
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
        dev_submission = bool(args.dev_submission and not backend.is_production)
        complete = (args.split == "public_test" and args.ids is None and args.limit is None
                    and (backend.is_production or dev_submission))   # Ollama only writes a preview unless --dev-submission
        export_started = time.monotonic()
        artifact = write_results(results, output_dir=output, expected_ids=manifest["ids"], complete=complete,
                                 allow_non_production=dev_submission)
        elapsed = [t["asr_plus_agent_seconds"] for t in timings]
        summary = {"status": "completed", "n_samples": len(results), "artifact": artifact.name,
            "complete_public_coverage": complete, "production_backend": backend.is_production, "dev_submission": dev_submission, "terminations": dict(Counter(r.termination_reason for r in results)),
            "controller_completed": sum(r.status == "completed" for r in results),
            "asr_stage_seconds_including_startup": asr_stage_seconds,
            "agent_startup_seconds": agent_startup_seconds, "export_seconds": time.monotonic() - export_started,
            "wall_seconds_including_startup": time.monotonic() - started,
            "asr_plus_agent_median": statistics.median(elapsed), "asr_plus_agent_max": max(elapsed),
            "asr_plus_agent_within_30s": sum(t <= 30 for t in elapsed), "samples": timings,
            "limitation": "structure/coverage only; no accuracy scoring or competition timing compliance claim"}
        if asr_custom:
            summary["asr_custom_model"] = manifest["asr_custom_model"]
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {artifact}; full public coverage: {complete}", flush=True)
    except Exception as exc:
        (output / "failure.json").write_text(json.dumps({"type": type(exc).__name__, "message": str(exc),
            "wall_seconds": time.monotonic() - started, "retry": "none; use a new output directory for a new trial"}, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
