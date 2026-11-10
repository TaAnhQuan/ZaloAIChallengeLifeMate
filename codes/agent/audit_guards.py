"""Train-only guard audit over supplied gold traces, without executing tools.

Labels/results are consumed only in this diagnostic harness. Inference guards
receive AgentRequest history and actual env.call observations, never labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .guards import ActionGuard, reference_values
from .inputs import build_train_diagnostic_request


ROOT = Path(__file__).resolve().parents[2]


def audit_record(record, catalog):
    request = build_train_diagnostic_request(record, split="train", catalog=catalog)
    guard = ActionGuard(request)
    references = 0
    issues = []
    for index, (call, result) in enumerate(zip(record["label"]["tool_calls"], record["label"]["tool_results"])):
        schema = guard.tools[call["name"]].get("parameters", {})
        references += sum(1 for _ in reference_values(schema, call["arguments"]))
        decision = guard.check(call["name"], call["arguments"])
        if not decision["ok"]:
            issues.append({"call_index": index, "name": call["name"], "issues": decision["issues"],
                           "gold_business_success": result.get("ok") is True and result.get("done") is not False})
        guard.observe(call["name"], call["arguments"], result)
    return {"id": record["id"], "references": references, "issues": issues}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/agent-guard-audit")
    args = parser.parse_args(argv)
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.is_relative_to(data):
        parser.error("reports must be outside organizer data")
    source = data / "train/train.jsonl"
    catalog_source = data / "train/train_tools_catalog.json"
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    catalog = json.loads(catalog_source.read_text(encoding="utf-8"))
    rows = [audit_record(record, catalog) for record in records]
    summary = {"scope": "train gold-trace compatibility; not agent accuracy",
               "n_samples": len(rows), "n_references": sum(r["references"] for r in rows),
               "blocked_gold_calls": sum(len(r["issues"]) for r in rows),
               "blocked_successful_gold_calls": sum(i["gold_business_success"] for r in rows for i in r["issues"]),
               "blocked_unsuccessful_gold_calls": sum(not i["gold_business_success"] for r in rows for i in r["issues"]),
               "records_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "catalog_sha256": hashlib.sha256(catalog_source.read_bytes()).hexdigest()}
    output.mkdir(parents=True, exist_ok=True)
    (output / "samples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["blocked_successful_gold_calls"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
