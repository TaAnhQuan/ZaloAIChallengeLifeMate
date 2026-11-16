"""Offline check of the ID-row ranker on the training pool (Q4, plans/agent/Q4_ID_SELECTION.md). No GPU, no model.

For every gold write call with an ID argument that follows a same-app list lookup in the gold sequence, the rows the
model would have seen are the gold tool result of that lookup. The ranker sees the request text (gold text of the
training pool) and those rows, and is compared with the gold ID:

- coverage:   share of cases where the hint names rows (a clear match),
- precision:  share of hinted cases where the gold row is among the named rows,
- false alarm: share of cases where the consistency check would object to the gold ID.

Only the training pool (``splits/train_ids.json``) is read; validation never enters.

    python -B -m codes.evaluation.id_selection_eval [--output reports/id-selection/pool-eval.json]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from codes.agent.id_selection import CHECK_MARGIN, MIN_SCORE, matches, score_rows

ROOT = Path(__file__).resolve().parents[2]


def pool_cases(records, pool, tools):
    """(tool, sample id, request text, current_time, rows, gold ids of this call, call index) per ID-write call."""
    for record in records:
        if record["id"] not in pool:
            continue
        label = record["label"]
        for i, (call, _) in enumerate(zip(label["tool_calls"], label["tool_results"])):
            spec = tools.get(call["name"])
            if not spec or spec["kind"] != "write":
                continue
            keys = [k for k, v in spec["parameters"].get("properties", {}).items() if "x-ref" in v]
            if not keys:
                continue
            app = call["name"].split(".")[0]
            rows = []
            for j in range(i):
                prior = label["tool_calls"][j]
                if tools[prior["name"]]["kind"] == "read" and prior["name"].split(".")[0] == app:
                    for value in label["tool_results"][j].values():
                        if isinstance(value, list) and value and all(isinstance(x, dict) and isinstance(x.get("id"), str) for x in value):
                            rows = value
            gold = call["arguments"].get(keys[0])
            if len(rows) >= 2 and any(r["id"] == gold for r in rows):
                yield (call["name"], record["id"], record["audio_text"],
                       (record.get("context") or {}).get("current_time"), rows, gold, i)


def evaluate(records, pool, tools):
    stats = collections.defaultdict(lambda: collections.Counter())
    failures = []
    for tool, sid, text, now, rows, gold, _ in pool_cases(records, pool, tools):
        s = stats[tool]
        s["cases"] += 1
        found = matches(text, rows, now)
        if found:
            s["hinted"] += 1
            hit = any(rows[i]["id"] == gold for i, _, _ in found)
            s["hint_right"] += hit
            if not hit:
                failures.append({"tool": tool, "id": sid, "text": text, "gold": gold,
                                 "named": [(rows[i]["id"], round(sc, 2), c) for i, sc, c in found]})
        scores, _ = score_rows(text, rows, now)
        g = [r["id"] for r in rows].index(gold)
        best = max(range(len(rows)), key=lambda k: scores[k])
        if scores[best] >= MIN_SCORE and best != g and scores[best] - scores[g] >= CHECK_MARGIN:
            s["false_alarm"] += 1
    return stats, failures


def summarize(stats):
    total = collections.Counter()
    for s in stats.values():
        total.update(s)
    def rate(a, b):
        return round(total[a] / total[b], 3) if total[b] else None
    return {"cases": total["cases"], "hinted": total["hinted"], "coverage": rate("hinted", "cases"),
            "precision": rate("hint_right", "hinted"), "false_alarms": total["false_alarm"],
            "false_alarm_rate": rate("false_alarm", "cases")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--pool", type=Path, default=ROOT / "splits/train_ids.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show-failures", type=int, default=0)
    args = parser.parse_args(argv)
    pool = set(json.loads(args.pool.read_text(encoding="utf-8"))["ids"])
    records = [json.loads(line) for line in (args.data_root / "train/train.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    catalog = json.loads((args.data_root / "train/train_tools_catalog.json").read_text(encoding="utf-8"))
    tools = {t["name"]: t for a in catalog["apps"] for t in a["tools"]}
    stats, failures = evaluate(records, pool, tools)
    summary = summarize(stats)
    print(json.dumps(summary))
    for tool, s in sorted(stats.items(), key=lambda kv: -kv[1]["cases"]):
        print(f'{tool:32} cases={s["cases"]:3} hinted={s["hinted"]:3} right={s["hint_right"]:3} false_alarm={s["false_alarm"]:2}')
    for f in failures[:args.show_failures]:
        print(json.dumps(f, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "per_tool": {k: dict(v) for k, v in stats.items()}},
                                          ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
