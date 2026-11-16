"""Build the ID lookup policy (Q4, plans/agent/Q4_ID_SELECTION.md) from training-pool gold calls only.

A write tool with an ID argument goes into the policy when, in the pool's gold call sequences, every ID argument value
appeared in the result of an earlier read of the same app in at least ``--min-rate`` of its calls (at least
``--min-calls`` calls). The lookup tools named are the reads whose results most often held the ID (no required
parameters, so the controller can name them).

    python -B -m codes.evaluation.id_lookup_policy_build --output configs/id_lookup_policy_v1.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from .argument_policy_build import ROOT, sha


def build(records, pool, tools, min_rate, min_calls):
    """A call counts as looked up when every ID argument value appears in the result of an earlier same-app read."""
    calls, looked_up = collections.Counter(), collections.Counter()
    sources = collections.defaultdict(collections.Counter)
    for record in records:
        if record["id"] not in pool:
            continue
        label = record["label"]
        for i, call in enumerate(label["tool_calls"]):
            spec = tools.get(call["name"])
            keys = [k for k, v in (spec or {}).get("parameters", {}).get("properties", {}).items() if "x-ref" in v]
            if not spec or spec["kind"] != "write" or not keys:
                continue
            app = call["name"].split(".")[0]
            values = [call["arguments"][k] for k in keys if isinstance(call["arguments"].get(k), str)]
            reads = [(label["tool_calls"][j]["name"], json.dumps(label["tool_results"][j], ensure_ascii=False))
                     for j in range(i) if label["tool_calls"][j]["name"].split(".")[0] == app
                     and tools[label["tool_calls"][j]["name"]]["kind"] == "read"]
            calls[call["name"]] += 1
            found = [{n for n, text in reads if f'"{v}"' in text} for v in values]
            if values and all(found):
                looked_up[call["name"]] += 1
                for name in set().union(*found):
                    sources[call["name"]][name] += 1
    chosen, evidence = {}, {}
    for name, n in sorted(calls.items()):
        rate = looked_up[name] / n
        usable = [r for r, _ in sources[name].most_common(2)
                  if not tools[r]["parameters"].get("required")]       # reads the controller can name without arguments
        evidence[name] = {"calls": n, "looked_up": looked_up[name], "rate": round(rate, 3), "lookups": usable}
        if n >= min_calls and rate >= min_rate and usable:
            chosen[name] = {"lookup": usable[0], "lookups": usable, "calls": n, "looked_up": looked_up[name],
                            "rate": round(rate, 3)}
    return chosen, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--pool", type=Path, default=ROOT / "splits/train_ids.json")
    parser.add_argument("--min-rate", type=float, default=0.85)
    parser.add_argument("--min-calls", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("refusing to overwrite an existing file; choose a new versioned name")
    source = args.data_root / "train/train.jsonl"
    catalog_path = args.data_root / "train/train_tools_catalog.json"
    pool = set(json.loads(args.pool.read_text(encoding="utf-8"))["ids"])
    records = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    tools = {t["name"]: t for a in catalog["apps"] for t in a["tools"]}
    chosen, evidence = build(records, pool, tools, args.min_rate, args.min_calls)
    document = {"version": 1,
                "purpose": "write tools with an ID argument that gold calls only after a same-app read; built from training-pool gold only",
                "rule": {"min_rate": args.min_rate, "min_calls": args.min_calls},
                "provenance": {"dataset_sha256": sha(source), "catalog_sha256": sha(catalog_path),
                               "pool_sha256": sha(args.pool), "pool_size": len(pool)},
                "tools": chosen, "rule_evidence": evidence}
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(chosen)} tools of {len(evidence)} -> {args.output}")
    for name, e in chosen.items():
        print(f'  {name:32} {e["looked_up"]}/{e["calls"]} -> {e["lookups"]}')


if __name__ == "__main__":
    main()
