"""Build the optional-argument drop policy from training-pool gold calls only.

Validation and development IDs are excluded by construction: only IDs in
`splits/train_ids.json` are read. A key is dropped when it is optional in the
catalog schema, its tool appears in at least --min-calls training-pool gold calls,
and gold includes the key in fewer than --max-rate of those calls. The threshold
is fixed before any validation measurement (Nov 9: 5%, at least 10 calls).

--read-max-rate sets a separate threshold for tools whose catalog kind is "read".
Lookups cannot change app state, so dropping one of their filters cannot break the
state hash (v2, Nov 10: 30% for reads, writes unchanged at 5%).

    python -B -m codes.evaluation.argument_policy_build --output configs/argument_policy_v1.json
    python -B -m codes.evaluation.argument_policy_build --read-max-rate 0.3 --output configs/argument_policy_v2.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(records, pool_ids, catalog, *, max_rate, min_calls, read_max_rate=None):
    tools = {t["name"]: t for app in catalog["apps"] for t in app["tools"]}
    uses, has = defaultdict(int), defaultdict(lambda: defaultdict(int))
    for record in records:
        if record["id"] not in pool_ids:
            continue
        for call in record["label"]["tool_calls"]:
            uses[call["name"]] += 1
            for key in call["arguments"]:
                has[call["name"]][key] += 1
    drop, evidence = {}, []
    for name in sorted(tools):
        params = tools[name].get("parameters", {})
        required = set(params.get("required", ()))
        n = uses[name]
        if n < min_calls:
            continue
        for key in sorted(params.get("properties", {})):
            if key in required:
                continue
            rate = has[name][key] / n
            limit = read_max_rate if read_max_rate is not None and tools[name].get("kind") == "read" else max_rate
            if rate < limit:
                drop.setdefault(name, []).append(key)
                evidence.append({"tool": name, "key": key, "gold_calls_with_key": has[name][key], "gold_calls": n})
    return drop, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--pool", type=Path, default=ROOT / "splits/train_ids.json")
    parser.add_argument("--max-rate", type=float, default=0.05)
    parser.add_argument("--min-calls", type=int, default=10)
    parser.add_argument("--read-max-rate", type=float, help="separate threshold for read tools (default: --max-rate)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("refusing to overwrite an existing policy; choose a new versioned file")
    source = args.data_root / "train/train.jsonl"
    catalog_path = args.data_root / "train/train_tools_catalog.json"
    pool = set(json.loads(args.pool.read_text(encoding="utf-8"))["ids"])
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    drop, evidence = build(records, pool, catalog, max_rate=args.max_rate, min_calls=args.min_calls,
                           read_max_rate=args.read_max_rate)
    document = {"version": 1,
                "purpose": "drop optional arguments the label convention almost never uses; built from training-pool gold only",
                "rule": {"max_rate": args.max_rate, "min_calls": args.min_calls, "never_required_keys": True,
                         **({"read_max_rate": args.read_max_rate} if args.read_max_rate is not None else {})},
                "provenance": {"dataset_sha256": sha(source), "catalog_sha256": sha(catalog_path),
                               "pool_sha256": sha(args.pool), "pool_size": len(pool)},
                "drop": drop, "evidence": evidence}
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(len(v) for v in drop.values())} keys across {len(drop)} tools -> {args.output}")


if __name__ == "__main__":
    main()
