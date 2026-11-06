"""Development-only repeated first-decision probe; no ToolEnv or task scoring.

Uses verified saved recognition and identical messages, with both model workers
resident. Outputs diagnose repeatability; they are never submission predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from codes.agent.audio_inputs import recognized_request, sha
from codes.agent.demonstrations import load_demonstrations
from codes.agent.process_rpc import ProcessClient
from codes.agent.prompts import build_messages
from codes.agent.recognition import ROOT, read_json, read_rows
from codes.agent.sample_runtime import audio_job


def repeatability(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["id"], {}).setdefault(row["boot"], []).append(row)
    result = {}
    for sid, boots in groups.items():
        all_rows = [r for values in boots.values() for r in values]
        if len({r["messages_sha256"] for r in all_rows}) != 1:
            raise ValueError("probe messages changed between repeats")
        result[sid] = {"n_runs": len(all_rows), "unique_outputs": len({r["output"] for r in all_rows}),
            "within_boot_unique_outputs": {str(boot): len({r["output"] for r in values}) for boot, values in boots.items()}}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--asr-python", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boots", type=int, default=2)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--kernel-profile", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    development = read_json(ROOT / "configs/agent_benchmark_ids.json")
    if (len(args.ids) != len(set(args.ids)) or not set(args.ids) <= set(development["ids"]) or
            args.repeats <= 0 or args.boots <= 0 or output.exists() or output.is_relative_to(ROOT / "data")):
        parser.error("choose unique reserved development IDs, positive repetitions/boots and a fresh output directory")
    source, catalog_path = ROOT / "data/train/train.jsonl", ROOT / "data/train/train_tools_catalog.json"
    manifest = read_json(args.source_run / "manifest.json")
    if (manifest["split"] != "train" or manifest["dataset_sha256"] != sha(source) or
            manifest["catalog_sha256"] != sha(catalog_path) or not set(args.ids) <= set(manifest["ids"])):
        raise ValueError("probe source run provenance differs")
    indexed = {r["id"]: r for r in read_rows(source)}
    checkpoints = {r["result"]["submission"]["id"]: r for r in read_rows(args.source_run / "checkpoint.jsonl")}
    demos_path = ROOT / "configs/agent_demonstrations_v1.json"
    if manifest["demonstrations_sha256"] != sha(demos_path):
        raise ValueError("probe requires the same fixed demonstration artifact")
    demos = load_demonstrations(demos_path, excluded_ids=development["ids"],
        dataset_sha256=sha(source), catalog_sha256=sha(catalog_path))
    catalog = read_json(catalog_path)
    messages = {}
    for sid in args.ids:
        record = indexed[sid]
        job = audio_job(record, data_root=ROOT / "data", split="train")
        request = recognized_request(record, job, checkpoints[sid]["recognition"], catalog=catalog)
        messages[sid] = build_messages(request, demonstrations=demos)
    os.environ.setdefault("HF_HOME", str(ROOT / ".runtime/huggingface"))
    output.mkdir(parents=True)
    rows, provenance = [], []
    for boot in range(args.boots):
        clients = []
        try:
            asr = ProcessClient(args.asr_python, ["-m", "codes.agent.model_service", "--role", "asr"],
                cwd=ROOT, log_path=output / f"asr-{boot}.log")
            clients.append(asr)
            print(f"probe boot {boot + 1}: ASR resident; loading LLM", flush=True)
            arguments = ["-m", "codes.agent.model_service", "--role", "llm"]
            if args.audit:
                arguments.append("--audit")
            if args.kernel_profile:
                arguments.extend(["--kernel-profile", str(args.kernel_profile.resolve())])
            llm = ProcessClient(sys.executable, arguments,
                cwd=ROOT, log_path=output / f"llm-{boot}.log", startup_seconds=600 if args.audit else 300)
            clients.append(llm)
            provenance.append({"asr": asr.provenance, "llm": llm.provenance})
            for sid in args.ids:
                digest = hashlib.sha256(json.dumps(messages[sid], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                for rep in range(args.repeats):
                    started = time.monotonic()
                    result = llm.request({"op": "generate", "messages": messages[sid],
                        "max_new_tokens": 256, "deadline": started + 120}, deadline=started + 120)
                    text = result["output"]
                    rows.append({"id": sid, "boot": boot, "repeat": rep, "messages_sha256": digest,
                        "output": text, "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "seconds": time.monotonic() - started, "generations": result["generations"]})
                    with (output / "samples.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(rows[-1], ensure_ascii=False, allow_nan=False) + "\n")
                    print(f"probe boot {boot + 1} {sid} repeat {rep + 1}: {rows[-1]['output_sha256'][:12]}", flush=True)
        finally:
            for client in clients:
                client.close()
    report = {"kind": "repeatability_diagnostic_not_agent_accuracy", "cases": repeatability(rows),
        "source_manifest_sha256": sha(args.source_run / "manifest.json"), "worker_provenance": provenance,
        "source_sha256": {name: sha(ROOT / "codes/agent" / name) for name in
            ("backend.py", "backend_audit.py", "kernel_profile.py", "model_service.py", "process_rpc.py", "prompts.py")}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["cases"], indent=2), flush=True)


if __name__ == "__main__":
    main()
