"""Warm-worker, per-sample raw-audio inference with organizer time-ms exports.

The earlier infer.py batch pipeline remains a historical diagnostic. This path
counts audio preparation/ASR/agent/snapshot work on one clock. It never retries a
sample. Late worker responses are discarded; tool state remains in this process.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

from .argument_policy import ArgumentPolicy
from .clarification_policy import ClarificationPolicy
from .audio_inputs import sha
from .demonstrations import load_demonstrations
from .guards import GUARD_MODES
from .infer import select_records
from .process_rpc import ProcessBackend, ProcessClient
from .recognition import read_json, read_rows
from .runner import Limits
from .runtime import load_runtime
from .sample_runtime import SampleBudget, run_audio_sample
from .submission import _atomic_jsonl, validate_rows


ROOT = Path(__file__).resolve().parents[2]


def validate_timed_rows(rows, ids):
    if any(not isinstance(r, dict) or set(r) != {"id", "tool_calls", "state_hash", "time"}
           or type(r["time"]) is not int or r["time"] < 0 for r in rows):
        raise ValueError("timed rows require exact export fields and nonnegative integer milliseconds")
    validate_rows([{k: v for k, v in r.items() if k != "time"} for r in rows], ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--asr-python", type=Path, required=True)
    parser.add_argument("--asr-device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--asr-batch-size", type=int, default=8)
    parser.add_argument("--model", choices=("qwen3", "qwen3.5"), default="qwen3.5")
    parser.add_argument("--kernel-profile", type=Path)
    parser.add_argument("--argument-policy", type=Path)
    parser.add_argument("--clarification-policy", type=Path)
    parser.add_argument("--guard-mode", choices=GUARD_MODES, default="enforce")
    parser.add_argument("--demonstrations", type=Path)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--budget-mode", choices=("sample", "legacy"), default="sample")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--reserve-seconds", type=float, default=2)
    parser.add_argument("--asr-seconds", type=float, default=8)
    parser.add_argument("--agent-seconds", type=float, default=28)
    args = parser.parse_args(argv)
    budget = SampleBudget(args.seconds, args.reserve_seconds, args.asr_seconds)
    policy = ArgumentPolicy.load(args.argument_policy) if args.argument_policy else None
    clarification = ClarificationPolicy.load(args.clarification_policy) if args.clarification_policy else None
    limits = Limits(seconds=args.agent_seconds)
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    occupied = output.exists() and (not output.is_dir() or any(output.iterdir()))
    if occupied or output.is_relative_to(data) or args.asr_batch_size <= 0 or not args.asr_python.is_file():
        parser.error("use a fresh output directory outside data, an existing ASR Python and positive batch size")
    split = args.split
    if split is None:
        candidates = [p.name for p in data.iterdir() if p.is_dir() and (p / f"{p.name}_tools_catalog.json").is_file()]
        if len(candidates) != 1:
            parser.error("specify --split when data root has multiple splits")
        split = candidates[0]
    import re
    if not re.fullmatch(r"[a-z][a-z0-9_]*", split) or not (data / split).resolve().is_relative_to(data):
        parser.error("invalid split")
    source, catalog_path = data / split / f"{split}.jsonl", data / split / f"{split}_tools_catalog.json"
    all_records = read_rows(source)
    suite = read_json(args.ids_file) if args.ids_file else None
    if suite is not None and (suite.get("dataset_sha256") != sha(source) or
            suite.get("source_split", split) != split or suite.get("catalog_sha256", sha(catalog_path)) != sha(catalog_path)):
        parser.error("ID manifest provenance differs")
    records = select_records(all_records, ids=suite["ids"] if suite else None)
    excluded = [r["id"] for r in records]
    if args.limit is not None:
        records = select_records(records, limit=args.limit)
    catalog = read_json(catalog_path)
    demos = load_demonstrations(args.demonstrations, excluded_ids=excluded,
        dataset_sha256=sha(source) if split == "train" else None,
        catalog_sha256=sha(catalog_path) if split == "train" else None) if args.demonstrations else None
    os.environ.setdefault("HF_HOME", str(ROOT / ".runtime/huggingface"))
    random.seed(0)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"split": split, "ids": [r["id"] for r in records], "dataset_sha256": sha(source),
        "catalog_sha256": sha(catalog_path), "suite_sha256": sha(args.ids_file) if suite else None,
        "budget_mode": args.budget_mode, "budget": asdict(budget), "limits": asdict(limits),
        "guard_mode": args.guard_mode, "demonstrations_sha256": sha(args.demonstrations) if demos else None,
        "kernel_profile_sha256": sha(args.kernel_profile) if args.kernel_profile else None,
        "argument_policy_sha256": sha(args.argument_policy) if args.argument_policy else None,
        "clarification_policy_sha256": sha(args.clarification_policy) if args.clarification_policy else None,
        "source_sha256": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "asr_library_sha256": {p.name: sha(p) for p in sorted((ROOT / "codes/zaic_asr").glob("*.py"))},
        "timing": "models preloaded; each clock starts before environment/WAV preparation; output time is integer ms"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    clients, samples = [], []
    started = time.monotonic()
    try:
        asr = ProcessClient(args.asr_python, ["-m", "codes.agent.model_service", "--role", "asr",
            "--device", args.asr_device, "--batch-size", str(args.asr_batch_size)],
            log_path=output / "asr.log", cwd=ROOT)
        clients.append(asr)
        print("ASR ready; loading LLM with both models resident", flush=True)
        llm_args = ["-m", "codes.agent.model_service", "--role", "llm", "--model", args.model]
        if args.kernel_profile:
            llm_args.extend(["--kernel-profile", str(args.kernel_profile.resolve())])
        llm = ProcessClient(sys.executable, llm_args,
            log_path=output / "llm.log", cwd=ROOT, startup_seconds=600 if args.kernel_profile else 300)
        clients.append(llm)
        backend = ProcessBackend(llm)
        manifest.update(asr=asr.provenance, agent=llm.provenance, startup_seconds=time.monotonic() - started)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        runtime = load_runtime(data, split)
        with (output / "checkpoint.jsonl").open("x", encoding="utf-8") as checkpoint:
            for record in records:
                offset = len(backend.generations)
                sample = run_audio_sample(record, catalog=catalog, data_root=data, split=split,
                    env_factory=lambda sid=record["id"]: runtime.ToolEnv(split, sid, root=data),
                    asr_client=asr, backend=backend, budget=budget, limits=limits, mode=args.budget_mode,
                    guard_mode=args.guard_mode, demonstrations=demos,
                    argument_policy=policy, clarification_policy=clarification)
                checkpoint.write(json.dumps({"result": asdict(sample.result), "timing": sample.timing,
                    "time": sample.time_ms, "recognition": sample.recognition,
                    "generations": backend.generations[offset:],
                    "late_responses_discarded": {"asr": len(asr.discarded), "llm": len(llm.discarded)}},
                    ensure_ascii=False, allow_nan=False) + "\n")
                checkpoint.flush()
                if sample.row is None:
                    raise RuntimeError("missing trustworthy snapshot; checkpoint retained, no retry")
                samples.append(sample)
                print(f"{args.budget_mode} {len(samples)}/{len(records)} {record['id']}: "
                      f"{sample.result.termination_reason}, total {sample.time_ms / 1000:.3f}s", flush=True)
        rows = [s.row for s in samples]
        validate_timed_rows(rows, manifest["ids"])
        complete = split != "train" and suite is None and args.limit is None
        artifact = output / ("submission.jsonl" if complete else "preview.jsonl")
        _atomic_jsonl(output / "predictions.jsonl", [s.result.submission for s in samples])
        _atomic_jsonl(output / "traces.jsonl", [asdict(s.result) for s in samples])
        _atomic_jsonl(artifact, rows)
        elapsed = [s.time_ms / 1000 for s in samples]
        summary = {"n_samples": len(samples), "artifact": artifact.name, "complete_coverage": complete,
            "budget_mode": args.budget_mode, "median_seconds": statistics.median(elapsed),
            "max_seconds": max(elapsed), "within_30s": sum(t <= 30 for t in elapsed),
            "late_responses_discarded": {"asr": len(asr.discarded), "llm": len(llm.discarded)},
            "limitation": "model waits bounded; organizer calls/snapshots and filesystem IO are synchronous; verify target hardware"}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        (output / "failure.json").write_text(json.dumps({"type": type(exc).__name__, "message": str(exc),
            "retry": "none; partial checkpoint retained"}, indent=2) + "\n")
        raise
    finally:
        for client in clients:
            client.close()


if __name__ == "__main__":
    main()
