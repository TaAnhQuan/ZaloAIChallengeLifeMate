"""Offline check of the exclusion rules (Q6, plans/agent/Q6_EXCLUSION_CHECK.md). No GPU, no model.

Pool (gold text, gold results): every gold write call is run through `ExclusionChecker` in audit mode; a finding on a gold call is a
FALSE BLOCK and must not happen. Validation (ASR transcripts, the executed calls and tool results of one benchmark run): which
samples would have a call blocked, split by whether the sample is fully correct today (must stay untouched) or not.

    python -B -m codes.evaluation.exclusion_check_eval [--run reports/policy-ab-v1/wsl3060-prefix-cache]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from types import SimpleNamespace

from codes.agent.exclusion_check import ExclusionChecker

ROOT = Path(__file__).resolve().parents[2]


def load():
    catalog = json.loads((ROOT / "data/train/train_tools_catalog.json").read_text(encoding="utf-8"))
    tools = [t for a in catalog["apps"] for t in a["tools"]]
    records = {}
    for line in (ROOT / "data/train/train.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            r = json.loads(line)
            records[r["id"]] = r
    return tools, records


def pool_check(tools, records, ids):
    stats = collections.Counter()
    false_blocks = []
    for sid in ids:
        record = records[sid]
        label = record["label"]
        request = SimpleNamespace(request_text=record["audio_text"], tools=tools)
        checker = ExclusionChecker(request, mode="audit")
        stats["records"] += 1
        stats["active"] += checker.active()
        for call, result in zip(label["tool_calls"], label["tool_results"]):
            finding = checker.check(call["name"], call["arguments"])
            if finding:
                false_blocks.append({"id": sid, "call": call, "finding": finding})
            checker.observe(call["name"], call["arguments"], result)
    stats["false_blocks"] = len(false_blocks)
    return stats, false_blocks


def run_check(tools, run_dir, texts, analysis):
    """Replay the executed calls of one benchmark run through the checker with the ASR text."""
    caught, touched_ok = [], []
    for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines():
        trace = json.loads(line)
        sid = trace["submission"]["id"]
        checker = ExclusionChecker(SimpleNamespace(request_text=texts[sid], tools=tools), mode="audit")
        findings = []
        for event in trace["trace"]:
            if event["event"] == "tool_result":
                checker.observe(event["name"], {}, event["result"])
            elif event["event"] == "call_started":
                finding = checker.check(event["name"], event["arguments"])
                if finding:
                    findings.append((event["name"], finding["rule"], finding["chosen"]))
        if findings:
            row = {"id": sid, "primary": analysis[sid]["primary"], "score": round(analysis[sid]["sample_score"], 2),
                   "findings": findings}
            (touched_ok if analysis[sid]["primary"] == "success" else caught).append(row)
    return caught, touched_ok


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "reports/policy-ab-v1/wsl3060-prefix-cache")
    parser.add_argument("--analysis", type=Path, default=None)
    args = parser.parse_args(argv)
    tools, records = load()
    pool = json.loads((ROOT / "splits/train_ids.json").read_text(encoding="utf-8"))["ids"]
    stats, false_blocks = pool_check(tools, records, pool)
    print("pool:", dict(stats))
    for item in false_blocks[:10]:
        print("  FALSE BLOCK", item["id"], item["call"], item["finding"]["rule"])
    texts = {}
    for line in (ROOT / "reports/validation-asr-small-run1-beam5/asr/recognized.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        texts[r["id"]] = next(c["text"] for c in r["clips"] if c["kind"] == "request")
    analysis_path = args.analysis or (args.run.parent / f"error-analysis-{args.run.name}" / "samples.jsonl")
    analysis = {json.loads(l)["id"]: json.loads(l) for l in analysis_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    caught, touched_ok = run_check(tools, args.run, texts, analysis)
    print(f"validation run {args.run.name}: samples with a would-be block: {len(caught) + len(touched_ok)}")
    for row in caught:
        print("  not fully correct today:", row)
    for row in touched_ok:
        print("  FULLY CORRECT TODAY (must be empty):", row)
    return 1 if false_blocks or touched_ok else 0


if __name__ == "__main__":
    raise SystemExit(main())
