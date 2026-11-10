"""Metrics for a hypotheses file made by decode_manifest.py: raw / normalized WER, CER, critical-token error, slot
recoverability (needs the gold calls of data/train/train.jsonl, request clips only), per-sample table, n-best oracle.
  python -m training_code.asr_round2.score_hyp --hyp <hyp.jsonl> --name holdout --output-json <score.json> --output-md <score.md>
          [--expect-raw-wer 11.91 --tolerance 0.06]
Exit code 2 when --expect-raw-wer is given and the raw WER of all clips differs by more than the tolerance.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.asr_tools.asr_metrics import canonical_text, clip_metrics, slot_recovery  # noqa: E402
from training_code.asr_round2.common import load_gold_records, read_hyp, write_json  # noqa: E402

SUMS = ("raw_edits", "raw_words", "norm_edits", "norm_words", "cer_edits", "cer_chars", "crit_total", "crit_wrong")
SLOT_SUMS = ("literal_total", "literal_exact", "literal_fuzzy", "span_total", "span_ok")


def _rate(num, den):
    return None if not den else num / den


def aggregate(items: list[dict]) -> dict:
    t = {k: sum(i[k] for i in items) for k in SUMS}
    s = {k: sum(i.get(k, 0) for i in items) for k in SLOT_SUMS}
    return {"clips": len(items), **t, **s,
            "raw_wer": _rate(t["raw_edits"], t["raw_words"]), "norm_wer": _rate(t["norm_edits"], t["norm_words"]),
            "cer": _rate(t["cer_edits"], t["cer_chars"]), "crit_err": _rate(t["crit_wrong"], t["crit_total"]),
            "literal_exact_rate": _rate(s["literal_exact"], s["literal_total"]),
            "literal_fuzzy_rate": _rate(s["literal_fuzzy"], s["literal_total"]),
            "span_rate": _rate(s["span_ok"], s["span_total"])}


def score_rows(rows: list[dict], records: dict[str, dict]) -> dict:
    per_clip = []
    for row in rows:
        m = clip_metrics(row["ref"], row["hyp"])
        item = {"id": row["id"], "kind": row["kind"], "turn_index": row.get("turn_index"), **m}
        if row["kind"] == "request":
            calls = records[row["id"]]["label"]["tool_calls"]
            slots = slot_recovery(row["ref"], calls, row["hyp"])
            item.update({k: slots[k] for k in SLOT_SUMS})
            item["literal_detail"] = slots["literal_detail"]
        per_clip.append(item)
    out = {"sets": {"request": aggregate([i for i in per_clip if i["kind"] == "request"]),
                    "history": aggregate([i for i in per_clip if i["kind"] == "history"]),
                    "all": aggregate(per_clip)}}
    samples: dict[str, dict] = {}
    sample_keys = ("norm_edits", "norm_words", "raw_edits", "raw_words", "crit_wrong", "crit_total", "cer_edits", "cer_chars") + SLOT_SUMS
    for i in per_clip:
        s = samples.setdefault(i["id"], {"id": i["id"], **{k: 0 for k in sample_keys}})
        for k in sample_keys:
            s[k] += i.get(k, 0)
    out["per_sample"] = sorted(({**s, "norm_wer": _rate(s["norm_edits"], s["norm_words"])} for s in samples.values()),
                               key=lambda s: (-s["norm_edits"], s["id"]))
    by_key: dict[str, dict] = {}
    for i in per_clip:
        for d in i.get("literal_detail", []):
            k = by_key.setdefault(f'{d["tool"]}.{d["key"]}', {"total": 0, "exact": 0, "fuzzy": 0})
            k["total"] += 1
            k["exact"] += d["exact"]
            k["fuzzy"] += d["fuzzy"]
    out["slots_by_key"] = dict(sorted(by_key.items(), key=lambda kv: -kv[1]["total"]))
    nb = [r for r in rows if r.get("nbest")]
    if nb:
        out["nbest"] = score_nbest(nb, records)
    return out


def score_nbest(rows: list[dict], records: dict[str, dict]) -> dict:
    """Oracle: best candidate per clip (normalized and raw WER), and a slot counts when any candidate has it."""
    best_norm = best_raw = words_n = words_r = parity = 0
    slot_items = []
    for row in rows:
        metrics = [clip_metrics(row["ref"], cand) for cand in row["nbest"]]
        pick_n, pick_r = min(metrics, key=lambda m: m["norm_edits"]), min(metrics, key=lambda m: m["raw_edits"])
        best_norm += pick_n["norm_edits"]
        words_n += metrics[0]["norm_words"]
        best_raw += pick_r["raw_edits"]
        words_r += metrics[0]["raw_words"]
        parity += canonical_text(row["nbest"][0]) == canonical_text(row["hyp"])
        if row["kind"] == "request":
            slot_items.append(slot_recovery(row["ref"], records[row["id"]]["label"]["tool_calls"], row["nbest"]))
    s = {k: sum(i[k] for i in slot_items) for k in SLOT_SUMS}
    return {"clips": len(rows), "candidates": len(rows[0]["nbest"]), "oracle_norm_wer": _rate(best_norm, words_n),
            "oracle_raw_wer": _rate(best_raw, words_r), "top1_equals_pipeline": _rate(parity, len(rows)),
            "oracle_literal_exact_rate": _rate(s["literal_exact"], s["literal_total"]),
            "oracle_literal_fuzzy_rate": _rate(s["literal_fuzzy"], s["literal_total"]),
            "oracle_span_rate": _rate(s["span_ok"], s["span_total"]), **{f"oracle_{k}": v for k, v in s.items()}}


BOOT_METRICS = {"raw_wer": ("raw_edits", "raw_words"), "norm_wer": ("norm_edits", "norm_words"), "cer": ("cer_edits", "cer_chars"),
                "crit_err": ("crit_wrong", "crit_total"), "literal_exact_rate": ("literal_exact", "literal_total"),
                "literal_fuzzy_rate": ("literal_fuzzy", "literal_total"), "span_rate": ("span_ok", "span_total")}


def bootstrap_ci(per_sample: list[dict], resamples: int = 2000, seed: int = 0) -> dict:
    """95% intervals by resampling whole samples (not clips), so the clips of one sample stay together."""
    import random
    rng, n = random.Random(seed), len(per_sample)
    draws = {m: [] for m in BOOT_METRICS}
    for _ in range(resamples):
        pick = [per_sample[rng.randrange(n)] for _ in range(n)]
        for m, (num, den) in BOOT_METRICS.items():
            d = sum(p[den] for p in pick)
            if d:
                draws[m].append(sum(p[num] for p in pick) / d)
    out = {}
    for m, values in draws.items():
        values.sort()
        out[m] = None if len(values) < 20 else [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]
    return {"resamples": resamples, "seed": seed, "samples": n, "ci95": out}


def pct(x):
    return "-" if x is None else f"{100 * x:.2f}%"


def to_markdown(name: str, score: dict, worst: int = 15) -> str:
    lines = [f"# Scores: {name}", "", "| Clips | n | Raw WER | Normalized WER | CER | Critical-token error | Literal slots exact | "
             "Literal slots fuzzy | Number/time spans |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label in ("request", "history", "all"):
        a = score["sets"][label]
        lit = f'{pct(a["literal_exact_rate"])} ({a["literal_exact"]}/{a["literal_total"]})' if a["literal_total"] else "-"
        fuz = f'{pct(a["literal_fuzzy_rate"])} ({a["literal_fuzzy"]}/{a["literal_total"]})' if a["literal_total"] else "-"
        spn = f'{pct(a["span_rate"])} ({a["span_ok"]}/{a["span_total"]})' if a["span_total"] else "-"
        lines.append(f'| {label} | {a["clips"]} | {pct(a["raw_wer"])} | {pct(a["norm_wer"])} | {pct(a["cer"])} | '
                     f'{pct(a["crit_err"])} ({a["crit_wrong"]}/{a["crit_total"]}) | {lit} | {fuz} | {spn} |')
    lines += ["", f"## Worst {worst} samples (normalized edits)", "", "| Sample | Edits | Words | WER | Critical errors |",
              "|---|---:|---:|---:|---:|"]
    for s in score["per_sample"][:worst]:
        lines.append(f'| {s["id"]} | {s["norm_edits"]} | {s["norm_words"]} | {pct(s["norm_wer"])} | {s["crit_wrong"]}/{s["crit_total"]} |')
    if score["slots_by_key"]:
        lines += ["", "## Literal slots by tool argument (request clips)", "", "| Argument | Slots | Exact | Fuzzy |", "|---|---:|---:|---:|"]
        for key, v in list(score["slots_by_key"].items())[:12]:
            lines.append(f'| {key} | {v["total"]} | {pct(v["exact"] / v["total"])} | {pct(v["fuzzy"] / v["total"])} |')
    if "bootstrap" in score:
        b = score["bootstrap"]
        lines += ["", f'## 95% intervals (bootstrap over {b["samples"]} samples, {b["resamples"]} resamples, seed {b["seed"]})', "",
                  "| Metric | Estimate | 95% interval |", "|---|---:|---:|"]
        for metric, ci in b["ci95"].items():
            estimate = score["sets"]["all"].get(metric) if metric not in ("literal_exact_rate", "literal_fuzzy_rate", "span_rate") \
                else score["sets"]["request"].get(metric)
            lines.append(f'| {metric} | {pct(estimate)} | {"-" if ci is None else pct(ci[0]) + " to " + pct(ci[1])} |')
    if "nbest" in score:
        n = score["nbest"]
        lines += ["", f'## N-best oracle ({n["candidates"]} candidates, {n["clips"]} clips)', "",
                  f'- oracle normalized WER {pct(n["oracle_norm_wer"])}, oracle raw WER {pct(n["oracle_raw_wer"])}',
                  f'- oracle literal slots exact {pct(n["oracle_literal_exact_rate"])}, fuzzy {pct(n["oracle_literal_fuzzy_rate"])}, '
                  f'number/time spans {pct(n["oracle_span_rate"])}',
                  f'- candidate 0 equals the pipeline 1-best (canonical text) in {pct(n["top1_equals_pipeline"])} of clips']
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hyp", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--bootstrap", action="store_true", help="add 95%% intervals (sample-level bootstrap, seed 0)")
    parser.add_argument("--expect-raw-wer", type=float, default=None, help="percent, e.g. 13.20")
    parser.add_argument("--tolerance", type=float, default=0.06, help="allowed difference in percentage points")
    args = parser.parse_args(argv)
    rows = read_hyp(args.hyp)
    score = score_rows(rows, load_gold_records())
    score["name"] = name = args.name
    if args.bootstrap:
        score["bootstrap"] = bootstrap_ci(score["per_sample"])
    write_json(args.output_json, score)
    text = to_markdown(name, score)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(text, encoding="utf-8")
    print(text)
    if args.expect_raw_wer is not None:
        got = 100 * score["sets"]["all"]["raw_wer"]
        ok = abs(got - args.expect_raw_wer) <= args.tolerance
        print(f'REPRODUCTION {"OK" if ok else "MISMATCH"}: raw WER {got:.2f}% vs expected {args.expect_raw_wer:.2f}% '
              f'(tolerance {args.tolerance} points)')
        return 0 if ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
