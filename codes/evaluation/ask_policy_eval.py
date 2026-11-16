"""Offline check of the "referent unresolved" signal for asking instead of guessing (Q5, plans/agent/Q5_ASK_WHEN_UNRESOLVED.md).

No GPU, no model. For every decision point in the gold sequences - a gold `sys.ask_missing_info` (the agent should ask) or a gold
ID-write call (the agent should act) - look at the rows the earlier gold tool results listed and at the request text:

- ``no_rows``   nothing was listed before this point,
- ``matched``   some listed row shares a name/amount/date/superlative cue with the request (`id_selection.score_rows` >= MIN_SCORE),
- ``unresolved`` rows were listed but none matches the request.

The counts per (ask|act, state) show how well "unresolved" separates asks from acts. Training pool by default (gold text);
``--split val`` measures the validation records with the ASR transcripts (validation only measures, never selects a rule).

    python -B -m codes.evaluation.ask_policy_eval [--split pool|val] [--output FILE]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from codes.agent.id_selection import MIN_SCORE, _lists, score_rows

ROOT = Path(__file__).resolve().parents[2]
STATES = ("no_rows", "matched", "unresolved")


def state_of(request_text, rows, current_time=None, lexicon=None):
    """Referent state for a proposed ID-write given the rows listed so far (see module docstring)."""
    if not rows:
        return "no_rows", 0.0
    scores, _ = score_rows(request_text, rows, current_time, lexicon)
    best = max(scores)
    return ("matched" if best >= MIN_SCORE else "unresolved"), best


def points(record, tools, text=None):
    """(kind, tool, state, best score, call index) for each ask / ID-write call of one gold sequence."""
    label = record["label"]
    request = text if text is not None else record["audio_text"]
    now = (record.get("context") or {}).get("current_time")
    seen = []
    for i, (call, result) in enumerate(zip(label["tool_calls"], label["tool_results"])):
        name = call["name"]
        if name == "sys.ask_missing_info":
            state, best = state_of(request, seen, now)
            yield "ask", call["arguments"].get("tool_name", ""), state, best, i
        else:
            spec = tools.get(name)
            if spec and spec["kind"] == "write" and any("x-ref" in v for v in spec["parameters"].get("properties", {}).values()):
                state, best = state_of(request, seen, now)
                yield "act", name, state, best, i
        for _, rows in _lists(result):
            seen = seen + list(rows)


def evaluate(records, ids, tools, texts=None):
    table = collections.Counter()
    per_tool = collections.defaultdict(collections.Counter)
    detail = []
    for record in records:
        if record["id"] not in ids:
            continue
        text = texts.get(record["id"]) if texts else None
        for kind, tool, state, best, i in points(record, tools, text):
            table[(kind, state)] += 1
            per_tool[tool][(kind, state)] += 1
            detail.append({"id": record["id"], "kind": kind, "tool": tool, "state": state, "best": round(best, 2), "index": i})
    return table, per_tool, detail


def load(split):
    catalog = json.loads((ROOT / "data/train/train_tools_catalog.json").read_text(encoding="utf-8"))
    tools = {t["name"]: t for a in catalog["apps"] for t in a["tools"]}
    ids = set(json.loads((ROOT / f"splits/{'train' if split == 'pool' else 'val'}_ids.json").read_text(encoding="utf-8"))["ids"])
    records = [json.loads(line) for line in (ROOT / "data/train/train.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    texts = None
    if split == "val":
        texts = {}
        for line in (ROOT / "reports/validation-asr-small-run1-beam5/asr/recognized.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            texts[r["id"]] = next(c["text"] for c in r["clips"] if c["kind"] == "request")
    return records, ids, tools, texts


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("pool", "val"), default="pool")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    records, ids, tools, texts = load(args.split)
    table, per_tool, detail = evaluate(records, ids, tools, texts)
    print(f"split={args.split}  (kind, state): count")
    for kind in ("ask", "act"):
        row = {s: table[(kind, s)] for s in STATES}
        print(f"  {kind}: {row}")
    for tool, counter in sorted(per_tool.items(), key=lambda kv: -sum(v for (k, _), v in kv[1].items() if k == "ask")):
        asks = sum(v for (k, _), v in counter.items() if k == "ask")
        if asks < 3:
            continue
        print(f"  {tool:40s}", {f"{k}/{s}": v for (k, s), v in sorted(counter.items())})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"split": args.split, "detail": detail}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
