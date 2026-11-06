"""Analyze opt-in repeated-prompt fingerprints; never run a model or ToolEnv."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from codes.agent.audio_inputs import sha
from .score import read_jsonl, strict_json


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def kernel_configs(snapshot):
    return {(name, canonical(entry["key"])): entry["config"]
            for name, kernel in snapshot["kernels"].items() for entry in kernel["entries"]}


def analyze(provenance, rows):
    audits = [p["llm"]["audit"] for p in provenance]
    if len(audits) < 2:
        raise ValueError("at least two audited worker boots required")
    weight_changes = {}
    first = audits[0]["state"]["tensors"]
    for boot, audit in enumerate(audits[1:], 1):
        current = audit["state"]["tensors"]
        weight_changes[str(boot)] = [name for name in sorted(set(first) | set(current))
                                    if first.get(name) != current.get(name)]
    report = {"loaded_state_identical": len({a["state"]["sha256"] for a in audits}) == 1,
        "changed_state_entries_vs_boot0": weight_changes,
        "model_config_identical": len({a["model_config_sha256"] for a in audits}) == 1,
        "generation_config_identical": len({a["generation_config_sha256"] for a in audits}) == 1,
        "runtime_flags_identical": len({canonical(a["runtime"]) for a in audits}) == 1,
        "cases": {}}
    for sid in sorted({r["id"] for r in rows}):
        selected = [r for r in rows if r["id"] == sid]
        by_boot, semantic = {}, set()
        for row in selected:
            if len(row["generations"]) != 1 or "audit" not in row["generations"][0]:
                raise ValueError("each audited request must have one generation record")
            by_boot.setdefault(row["boot"], []).append(row)
            try:
                semantic.add(canonical(strict_json(row["output"])))
            except ValueError:
                semantic.add("invalid:" + hashlib.sha256(row["output"].encode()).hexdigest())
        generations = [r["generations"][0]["audit"] for r in selected]
        base_kernels = kernel_configs(by_boot[0][0]["generations"][0]["audit"]["prefill"]["kernels"])
        changed = {}
        for boot, values in by_boot.items():
            if boot == 0:
                continue
            current = kernel_configs(values[0]["generations"][0]["audit"]["prefill"]["kernels"])
            changed[str(boot)] = [{"kernel": key[0], "key": strict_json(key[1]),
                "before": base_kernels[key], "after": current[key]}
                for key in sorted(set(base_kernels) & set(current)) if base_kernels[key] != current[key]]
        report["cases"][sid] = {"n_runs": len(selected),
            "rendered_prompt_identical": len({g["prompt_sha256"] for g in generations}) == 1,
            "tokenized_inputs_identical": len({g["inputs"]["sha256"] for g in generations}) == 1,
            "unique_prefill_logits": len({g["prefill"]["last_logits"]["sha256"] for g in generations}),
            "unique_raw_outputs": len({r["output"] for r in selected}),
            "unique_semantic_outputs": len(semantic), "changed_prefill_kernel_configs_vs_boot0": changed}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh audit report path")
    summary_path, rows_path = args.run_dir / "summary.json", args.run_dir / "samples.jsonl"
    summary = strict_json(summary_path.read_text())
    report = analyze(summary["worker_provenance"], read_jsonl(rows_path))
    report["provenance"] = {"summary_sha256": sha(summary_path), "samples_sha256": sha(rows_path)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
