"""Train-only error analysis of saved validation predictions (development tool).

Classifies why each sample lost points, using the same matching rules as the
local scorer, and attributes lost local-score points to one primary cause per
sample. Reads gold labels from the train split, so it must never run on public
or private test, and its output must never reach prompts, examples or tuning
data selection by validation ID.

    python -B -m codes.evaluation.error_analysis \
        --run reports/validation-agent-v1/gold-report --traces reports/validation-agent-v1/qwen35-gold \
        [--compare reports/validation-agent-v1/asr-report] --output-dir reports/error-analysis-v1
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics

from .matching import catalog_tools, value_equal


ROOT = Path(__file__).resolve().parents[2]
ASK = "sys.ask_missing_info"
ISO_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?")

# Ordered: the first flag present on a failed sample is its primary cause.
PRIMARY_ORDER = (
    "acted_on_out_of_scope",   # gold [] but calls were made
    "no_action",               # gold non-empty, nothing submitted
    "missed_clarification",    # gold asks for missing info, agent did not ask
    "unneeded_clarification",  # agent asked, gold did not
    "wrong_clarification",     # both asked, arguments differ
    "argument_mismatch",       # right tool, wrong arguments
    "deadline_truncated",      # stopped by the time limit with gold calls missing
    "missing_call",            # a gold tool never called
    "extra_write",             # unmatched write call (changes state)
    "extra_read",              # unmatched read call (precision only)
    "state_only",              # all calls matched but state differs
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def kind_of(name, tools):
    return tools.get(name, {}).get("kind", "unknown")


def value_kind(key, left, right, schema):
    if schema.get("x-match") == "fuzzy":
        return "fuzzy_text"
    if type(left) is not type(right):
        return "type"
    if isinstance(left, str) and ISO_TIME.match(left) and ISO_TIME.match(right):
        return "datetime"
    if key == "id" or key.endswith("_id") or key.endswith("_ids"):
        return "id"
    if isinstance(left, (int, float)):
        return "number"
    if isinstance(left, (list, dict)):
        return "structured"
    return "value"


def argument_diff(predicted, gold, tool):
    """Return [(key, problem)] for one predicted/gold pair of the same tool."""
    props = tool.get("parameters", {}).get("properties", {})
    pa, ga = predicted.get("arguments", {}), gold.get("arguments", {})
    problems = []
    for key in sorted(set(pa) | set(ga)):
        if key not in pa:
            problems.append((key, "missing_key"))
        elif key not in ga:
            problems.append((key, "extra_key"))
        elif not value_equal(pa[key], ga[key], props.get(key, {})):
            problems.append((key, value_kind(key, pa[key], ga[key], props.get(key, {}))))
    return problems


def pair_same_tool(predicted, gold, unmatched_pred, unmatched_gold, tools):
    """Greedily pair leftover calls with the same tool, most-agreeing first."""
    candidates = []
    for p in unmatched_pred:
        for g in unmatched_gold:
            if predicted[p]["name"] == gold[g]["name"]:
                diff = argument_diff(predicted[p], gold[g], tools.get(gold[g]["name"], {}))
                candidates.append((len(diff), p, g, diff))
    pairs, used_p, used_g = [], set(), set()
    for _, p, g, diff in sorted(candidates):
        if p not in used_p and g not in used_g:
            pairs.append((p, g, diff))
            used_p.add(p)
            used_g.add(g)
    return pairs, [p for p in unmatched_pred if p not in used_p], [g for g in unmatched_gold if g not in used_g]


def analyse_sample(score, predicted, gold, tools, termination):
    flags = set()
    pairs, lone_pred, lone_gold = pair_same_tool(
        predicted, gold, score["unmatched_prediction_indices"], score["unmatched_gold_indices"], tools)
    pred_ask = any(c["name"] == ASK for c in predicted)
    gold_ask = any(c["name"] == ASK for c in gold)
    if not gold and predicted:
        flags.add("acted_on_out_of_scope")
    if gold and not predicted:
        flags.add("no_action")
    if gold_ask and not pred_ask:
        flags.add("missed_clarification")
    if pred_ask and not gold_ask:
        flags.add("unneeded_clarification")
    if any(gold[g]["name"] == ASK for _, g, _ in pairs):
        flags.add("wrong_clarification")
    if any(gold[g]["name"] != ASK for _, g, _ in pairs):
        flags.add("argument_mismatch")
    if termination == "deadline" and lone_gold:
        flags.add("deadline_truncated")
    if lone_gold:
        flags.add("missing_call")
    if any(kind_of(predicted[p]["name"], tools) == "write" for p in lone_pred):
        flags.add("extra_write")
    if any(kind_of(predicted[p]["name"], tools) == "read" for p in lone_pred):
        flags.add("extra_read")
    if not score["state_match"] and not score["unmatched_gold_indices"] and not score["unmatched_prediction_indices"]:
        flags.add("state_only")
    failed = score["sample_score"] < 1
    primary = next((f for f in PRIMARY_ORDER if f in flags), "unclassified") if failed else "success"
    return {"id": score["id"], "sample_score": score["sample_score"], "state_match": score["state_match"],
            "n_gold": len(gold), "n_predicted": len(predicted), "termination": termination,
            "primary": primary, "flags": sorted(flags),
            "argument_problems": [{"tool": gold[g]["name"], "key": k, "problem": prob,
                                   "predicted": predicted[p]["arguments"].get(k), "gold": gold[g]["arguments"].get(k)}
                                  for p, g, diff in pairs for k, prob in diff],
            "missing_tools": [gold[g]["name"] for g in lone_gold],
            "extra_tools": [predicted[p]["name"] for p in lone_pred]}


def gold_shape(gold):
    if not gold:
        return "no_call"
    if any(c["name"] == ASK for c in gold):
        return "clarification"
    return "single_call" if len(gold) == 1 else "multi_call"


def analyse(records, predictions, scores, tools, traces, generations):
    by_id = {r["id"]: r for r in records}
    preds = {p["id"]: p for p in predictions}
    rows = []
    for score in scores:
        sid = score["id"]
        gold = by_id[sid]["label"]["tool_calls"]
        row = analyse_sample(score, preds[sid]["tool_calls"], gold, tools, traces.get(sid, {}).get("termination_reason"))
        row["shape"] = gold_shape(gold)
        row["generations"] = generations.get(sid, [])
        rows.append(row)
    n = len(rows)
    lost = defaultdict(float)
    for row in rows:
        lost[row["primary"]] += 1 - row["sample_score"]
    flag_counts = Counter(f for row in rows if row["sample_score"] < 1 for f in row["flags"])
    problems = Counter((p["tool"], p["key"], p["problem"]) for row in rows for p in row["argument_problems"])
    problem_kinds = Counter(p["problem"] for row in rows for p in row["argument_problems"])
    missing = Counter(t for row in rows for t in row["missing_tools"])
    extra = Counter(t for row in rows for t in row["extra_tools"])
    shapes = defaultdict(list)
    for row in rows:
        shapes[row["shape"]].append(row)
    gens = [g for row in rows for g in row["generations"]]
    short = [g["seconds"] for g in gens if g.get("output_tokens", 99) <= 10]
    deadline_by_calls = defaultdict(lambda: [0, 0])
    for row in rows:
        bucket = str(min(row["n_gold"], 5)) + ("+" if row["n_gold"] >= 5 else "")
        deadline_by_calls[bucket][0] += 1
        deadline_by_calls[bucket][1] += row["termination"] == "deadline"
    return rows, {
        "n_samples": n,
        "local_score_100": 100 * statistics.mean(r["sample_score"] for r in rows),
        "points_lost_by_primary_cause": {k: round(100 * v / n, 2) for k, v in
                                         sorted(lost.items(), key=lambda kv: -kv[1]) if k != "success"},
        "samples_by_primary_cause": dict(Counter(r["primary"] for r in rows).most_common()),
        "flag_counts_among_failures": dict(flag_counts.most_common()),
        "by_shape": {k: {"n": len(v), "local_score_100": round(100 * statistics.mean(r["sample_score"] for r in v), 2),
                         "primary_causes": dict(Counter(r["primary"] for r in v).most_common())}
                     for k, v in sorted(shapes.items())},
        "argument_problem_kinds": dict(problem_kinds.most_common()),
        "top_argument_problems": [{"tool": t, "key": k, "problem": p, "count": c} for (t, k, p), c in problems.most_common(25)],
        "top_missing_tools": dict(missing.most_common(15)),
        "top_extra_tools": dict(extra.most_common(15)),
        "timing": {
            "generations": len(gens),
            "median_input_tokens": statistics.median(g["input_tokens"] for g in gens) if gens else None,
            "median_generation_seconds": statistics.median(g["seconds"] for g in gens) if gens else None,
            "median_seconds_when_output_le_10_tokens": statistics.median(short) if short else None,
            "deadline_rate_by_gold_calls": {k: {"n": v[0], "deadline": v[1]} for k, v in sorted(deadline_by_calls.items())},
        },
    }


def compare(base_scores, other_scores):
    other = {s["id"]: s for s in other_scores}
    buckets = Counter()
    lost = 0.0
    for s in base_scores:
        a, b = s["sample_score"], other[s["id"]]["sample_score"]
        buckets["both_full" if a == 1 and b == 1 else "base_only_full" if a == 1 else
                "other_only_full" if b == 1 else "neither_full"] += 1
        lost += a - b
    return {"buckets": dict(buckets), "mean_points_difference": round(100 * lost / len(base_scores), 2)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--run", type=Path, required=True, help="report dir with predictions.jsonl and score/samples.jsonl")
    parser.add_argument("--traces", type=Path, required=True, help="run dir with traces.jsonl and samples.jsonl")
    parser.add_argument("--compare", type=Path, help="second report dir (e.g. fresh ASR) to compare per sample")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.exists() or output.is_relative_to(data):
        parser.error("choose a new output directory outside organizer data")
    records = read_jsonl(data / "train/train.jsonl")
    tools = catalog_tools(json.loads((data / "train/train_tools_catalog.json").read_text(encoding="utf-8")))
    scores = read_jsonl(args.run / "score/samples.jsonl")
    predictions = read_jsonl(args.run / "predictions.jsonl")
    traces = {t["submission"]["id"] if t.get("submission") else None: t for t in read_jsonl(args.traces / "traces.jsonl")}
    generations = {s["id"]: s.get("generations", []) for s in read_jsonl(args.traces / "samples.jsonl")}
    rows, summary = analyse(records, predictions, scores, tools, traces, generations)
    if args.compare:
        summary["comparison"] = {"other_run": str(args.compare),
                                 **compare(scores, read_jsonl(args.compare / "score/samples.jsonl"))}
    summary["inputs"] = {"run": str(args.run), "traces": str(args.traces)}
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "samples.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "generations"},
                                                             ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("local_score_100", "points_lost_by_primary_cause")}, indent=2))


if __name__ == "__main__":
    main()
