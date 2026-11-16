"""Build ID-selection cues (Q4, plans/agent/Q4_ID_SELECTION.md) from the training pool only.

1. Category lexicon: request words that point at a row field value ("điện" -> bill type "electricity"), learned from
   pool cases where the gold ID's row had that value; kept only with enough support and precision.
2. Per-tool gate: the ranker is judged on 5 cross-fitted folds of the pool (the lexicon for a fold is learned without it),
   and a tool is enabled for hints and the consistency check only when, held out, its hints are right often enough and
   the check rarely objects to the gold ID.

    python -B -m codes.evaluation.id_selection_build --output configs/id_selection_v1.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from codes.agent.id_selection import STOP, fold, matches, score_rows, CHECK_MARGIN, MIN_SCORE, _fields

from .argument_policy_build import ROOT, sha
from .id_selection_eval import pool_cases

FOLDS = 5


def request_words(text):
    tokens = fold(text).split()
    words = {t for t in tokens if t not in STOP and len(t) > 1}
    words.update(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
    return words


def category_fields(rows):
    """{field: {value, ...}} for short string fields whose value differs between rows."""
    values = collections.defaultdict(set)
    for row in rows:
        for path, value in _fields(row):
            if isinstance(value, str) and 0 < len(value) <= 24 and not value[:2].isdigit():
                values[path.rsplit(".", 1)[-1]].add(value)
    return {k: v for k, v in values.items() if len(v) >= 2}


def learn_lexicon(cases, min_support=8, min_precision=0.9, min_lift=0.3, max_values=12):
    seen, good = collections.Counter(), collections.Counter()
    present, base_good = collections.Counter(), collections.Counter()
    distinct = collections.defaultdict(set)
    for tool, _, text, _, rows, gold, _ in cases:
        app = tool.split(".")[0]
        gold_row = next(r for r in rows if r["id"] == gold)
        gold_fields = {p.rsplit(".", 1)[-1]: v for p, v in _fields(gold_row)}
        words = request_words(text)
        for field, values in category_fields(rows).items():
            distinct[(app, field)].update(values)
            for value in values:
                present[(app, field, value)] += 1
                base_good[(app, field, value)] += gold_fields.get(field) == value
                for word in words:
                    seen[(app, field, value, word)] += 1
                    good[(app, field, value, word)] += gold_fields.get(field) == value
    lexicon = collections.defaultdict(list)
    for key, n in seen.items():
        app, field, value, word = key
        base = base_good[(app, field, value)] / present[(app, field, value)]
        # the word must add information: precision above the value's own base rate by a clear margin
        if (n >= min_support and good[key] / n >= min_precision and good[key] / n - base >= min_lift
                and len(distinct[(app, field)]) <= max_values):
            lexicon[(app, field, value)].append((word, n, good[key]))
    return {k: sorted(v, key=lambda x: -x[1])[:8] for k, v in lexicon.items()}


def as_lookup(lexicon):
    return {k: tuple(w for w, _, _ in v) for k, v in lexicon.items()}


def evaluate(cases, lexicon):
    stats = collections.defaultdict(collections.Counter)
    for tool, _, text, now, rows, gold, _ in cases:
        app, s = tool.split(".")[0], stats[tool]
        s["cases"] += 1
        found = matches(text, rows, now, lexicon, app)
        if found:
            s["hinted"] += 1
            s["right"] += any(rows[i]["id"] == gold for i, _, _ in found)
        scores, _ = score_rows(text, rows, now, lexicon, app)
        g = [r["id"] for r in rows].index(gold)
        best = max(range(len(rows)), key=lambda k: scores[k])
        if scores[best] >= MIN_SCORE and best != g and scores[best] - scores[g] >= CHECK_MARGIN:
            s["false_alarm"] += 1
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--pool", type=Path, default=ROOT / "splits/train_ids.json")
    parser.add_argument("--min-hinted", type=int, default=5)
    parser.add_argument("--min-precision", type=float, default=0.9, help="gate for the consistency check")
    parser.add_argument("--hint-precision", type=float, default=0.9, help="gate for hints (they do not bind the model)")
    parser.add_argument("--max-false-alarm", type=float, default=0.05)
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
    cases = list(pool_cases(records, pool, tools))
    order = {sid: i for i, sid in enumerate(sorted(pool))}
    held = collections.defaultdict(collections.Counter)
    for fold_index in range(FOLDS):
        train = [c for c in cases if order[c[1]] % FOLDS != fold_index]
        test = [c for c in cases if order[c[1]] % FOLDS == fold_index]
        for tool, s in evaluate(test, as_lookup(learn_lexicon(train))).items():
            held[tool].update(s)
    enabled, excluded = {}, {}
    for tool, s in sorted(held.items()):
        precision = s["right"] / s["hinted"] if s["hinted"] else None
        row = {"cases": s["cases"], "hinted": s["hinted"], "right": s["right"], "false_alarms": s["false_alarm"],
               "precision": round(precision, 3) if precision is not None else None}
        hint = s["hinted"] >= args.min_hinted and precision >= args.hint_precision
        check = (s["hinted"] >= args.min_hinted and precision >= args.min_precision
                 and s["false_alarm"] / s["cases"] <= args.max_false_alarm)
        row.update(hint=hint, check=check)
        (enabled if hint or check else excluded)[tool] = row
    lexicon = learn_lexicon(cases)
    totals = collections.Counter()
    for s in (held[t] for t in enabled):
        totals.update(s)
    document = {"version": 1,
                "purpose": "ID-row ranker gate and category lexicon, learned from training-pool gold only",
                "rule": {"folds": FOLDS, "min_hinted": args.min_hinted, "check_min_precision": args.min_precision,
                         "hint_min_precision": args.hint_precision, "lexicon_min_lift": 0.3,
                         "max_false_alarm_rate": args.max_false_alarm, "lexicon_min_support": 8,
                         "lexicon_min_precision": 0.9},
                "provenance": {"dataset_sha256": sha(source), "catalog_sha256": sha(catalog_path),
                               "pool_sha256": sha(args.pool), "pool_size": len(pool), "cases": len(cases)},
                "cross_fit_enabled_total": {**{k: totals[k] for k in ("cases", "hinted", "right", "false_alarm")},
                                            "coverage": round(totals["hinted"] / totals["cases"], 3) if totals["cases"] else None,
                                            "precision": round(totals["right"] / totals["hinted"], 3) if totals["hinted"] else None},
                "tools": enabled,
                "excluded_tools": excluded,
                "lexicon": [{"app": a, "field": f, "value": v, "words": [w for w, _, _ in ws],
                             "support": [[n, g] for _, n, g in ws]} for (a, f, v), ws in sorted(lexicon.items())]}
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document["cross_fit_enabled_total"]), f"enabled={len(enabled)} excluded={len(excluded)} "
          f"lexicon_entries={len(lexicon)} -> {args.output}")


if __name__ == "__main__":
    main()
