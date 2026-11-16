"""Build argument policy v3 (Q2, plans/agent/Q2_ARGUMENT_CONVENTIONS.md) from training-pool gold calls only.

Starting point is policy v2 (5% write / 30% read threshold). Two changes, each justified by pool counts printed into the file:

1. Write tools: drop a key that gold includes in under 10% of calls (v2: 5%). At 10% this adds one key,
   `ewallet.transfer.note` (gold has it in 2 of 29 calls). The threshold was fixed before looking at validation.
2. Two request-conditional rules (`keep_if_request`, `drop_if_request`; see codes/agent/argument_policy.py). A rule is
   written into the policy only if, on the training pool, it is right in at least `--min-precision` of the calls it fires on.
   - calendar.list_events date_from/date_to: v2 always drops them; gold keeps them (16% of calls) when the user asks about
     a day's schedule ("có lịch gì không", "xem lịch hôm nay"). keep_if the request matches the schedule-question pattern.
   - contacts.search query: gold keeps it in 88% of calls, but lists all contacts (no query) when the request is about
     e-mail, where the address is needed. drop_if the request mentions e-mail.
   The patterns were written from the pool examples; validation was never used to choose or tune them.

    python -B -m codes.evaluation.argument_policy_v3_build --exclude-rule drop_if_request:contacts.search --output configs/argument_policy_v3.json
    python -B -m codes.evaluation.argument_policy_v3_build --output configs/argument_policy_v3_contacts_email.json   # with the e-mail rule

The e-mail rule has 81% pool precision but was negative in the 200-case A/B (train_0508: with the full contact list the model asked a
clarification instead of acting), so the recommended v3 leaves it out; see plans/agent/Q2_ARGUMENT_CONVENTIONS.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import unicodedata

from .argument_policy_build import ROOT, build, sha

SCHEDULE_QUESTION = (r"(lịch gì|có lịch|xem lịch|coi lịch|kiểm tra lịch|check lịch|lịch của|lịch hôm"
                     r"|lịch (ngày|sáng|chiều|tối))")
EMAIL = r"(email|e-mail|\bmail\b|thư\b)"
RULES = (
    ("keep_if_request", "calendar.list_events", ["date_from", "date_to"], SCHEDULE_QUESTION, "date_from", True),
    ("drop_if_request", "contacts.search", ["query"], EMAIL, "query", False),
)


def rule_evidence(records, pool, tool, probe_key, pattern, key_is_good):
    """How the pattern splits the pool's gold calls of `tool`: fires, and how often firing is right."""
    rx = re.compile(pattern, re.IGNORECASE)
    fires = right = 0
    for record in records:
        if record["id"] not in pool:
            continue
        text = unicodedata.normalize("NFC", record["audio_text"])
        for call in record["label"]["tool_calls"]:
            if call["name"] == tool and rx.search(text):
                fires += 1
                has_key = probe_key in call["arguments"]
                right += has_key if key_is_good else (not has_key)
    return {"fires": fires, "right": right, "precision": round(right / fires, 3) if fires else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--pool", type=Path, default=ROOT / "splits/train_ids.json")
    parser.add_argument("--base", type=Path, default=ROOT / "configs/argument_policy_v2.json")
    parser.add_argument("--write-max-rate", type=float, default=0.10)
    parser.add_argument("--read-max-rate", type=float, default=0.3)
    parser.add_argument("--min-calls", type=int, default=10)
    parser.add_argument("--min-precision", type=float, default=0.75)
    parser.add_argument("--exclude-rule", action="append", default=[], metavar="FIELD:TOOL",
                        help="leave a rule out, e.g. drop_if_request:contacts.search (its evidence is still recorded)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("refusing to overwrite an existing policy; choose a new versioned file")
    source = args.data_root / "train/train.jsonl"
    catalog_path = args.data_root / "train/train_tools_catalog.json"
    pool = set(json.loads(args.pool.read_text(encoding="utf-8"))["ids"])
    records = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    base = json.loads(args.base.read_text(encoding="utf-8"))["drop"]
    drop, evidence = build(records, pool, catalog, max_rate=args.write_max_rate, min_calls=args.min_calls,
                           read_max_rate=args.read_max_rate)
    added = {t: [k for k in ks if k not in base.get(t, [])] for t, ks in drop.items()}
    added = {t: ks for t, ks in added.items() if ks}
    removed = {t: [k for k in ks if k not in drop.get(t, [])] for t, ks in base.items()}
    removed = {t: ks for t, ks in removed.items() if ks}
    if removed:
        parser.error(f"v3 would stop dropping keys that v2 drops: {removed}")
    document = {"version": 2,
                "purpose": "v2 plus a 10% write-tool threshold and two request-conditional rules; built from training-pool gold only",
                "rule": {"write_max_rate": args.write_max_rate, "read_max_rate": args.read_max_rate,
                         "min_calls": args.min_calls, "min_rule_precision": args.min_precision,
                         "never_required_keys": True},
                "provenance": {"base_policy": str(args.base.relative_to(ROOT)) if args.base.is_relative_to(ROOT) else str(args.base),
                               "dataset_sha256": sha(source), "catalog_sha256": sha(catalog_path),
                               "pool_sha256": sha(args.pool), "pool_size": len(pool)},
                "added_to_v2_drop": added,
                "drop": drop}
    rule_evidences = {}
    for field, tool, keys, pattern, probe, key_is_good in RULES:
        info = rule_evidence(records, pool, tool, probe, pattern, key_is_good)
        rule_evidences[f"{field}:{tool}"] = info
        if f"{field}:{tool}" in args.exclude_rule:
            document.setdefault("excluded_rules", []).append(f"{field}:{tool}")
        elif info["precision"] is not None and info["precision"] >= args.min_precision:
            document.setdefault(field, {})[tool] = {"keys": keys, "pattern": pattern}
        else:
            print(f"rule {field}:{tool} excluded: pool precision {info['precision']}")
    document["rule_evidence"] = rule_evidences
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"added to v2: {added}; rules: {json.dumps(rule_evidences)} -> {args.output}")


if __name__ == "__main__":
    main()
