"""Patched-transcript ablation (EXPERIMENTAL, train split only): replace only the tokens of one error category by gold.

Each ASR hypothesis is aligned to its gold request text on canonical tokens (spoken numbers, lowercase, no punctuation).
Gold tokens fall in one category:
  P1  number / clock / money / weekday tokens (`critical_mask`)
  P2  tokens of name/text slots (string tool arguments that occur verbatim in the gold transcript), if not already P1
  P3  every other gold token (insertions by the ASR count as P3 as well)
A variant patches a set of categories to gold and leaves the rest as the ASR wrote it:
  P0 nothing (control: only the canonical text style), P1, P2, P3, P1P2, ALL (= canonical gold request text).
The output is a JSONL of request texts for `benchmark.py --text-mode patched --allow-experimental`. History turns are not patched.
Gold text is used here, for diagnosis only; this module is never imported by the inference runner.
  python -m training_code.asr_round2.gold_patch --recognition reports/validation-asr-small-ft-beam5/asr/recognized.jsonl \
      --out-dir .runtime/asr-finetune/round2/patched
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.asr_tools.asr_metrics import _find, alignment, canonical_tokens, critical_mask, literal_slots  # noqa: E402
from training_code.asr_round2.common import load_gold_records, read_jsonl, write_json, write_jsonl  # noqa: E402

VARIANTS = {"P0": frozenset(), "P1": frozenset({"P1"}), "P2": frozenset({"P2"}), "P3": frozenset({"P3"}),
            "P1P2": frozenset({"P1", "P2"}), "ALL": frozenset({"P1", "P2", "P3"})}


def gold_categories(gold_text: str, tool_calls) -> tuple[list[str], list[str]]:
    """(gold canonical tokens, category of each token)."""
    tokens = canonical_tokens(gold_text)
    categories = ["P3"] * len(tokens)
    for slot in literal_slots(gold_text, tool_calls):
        start = _find(tokens, slot["tokens"])
        for i in range(start, start + len(slot["tokens"])):
            categories[i] = "P2"
    for i, critical in enumerate(critical_mask(tokens)):
        if critical:
            categories[i] = "P1"
    return tokens, categories


def patch_text(gold_text: str, tool_calls, hyp_text: str, patch: frozenset) -> str:
    """Canonical text of the hypothesis with the tokens of the categories in `patch` replaced by gold."""
    gold, categories = gold_categories(gold_text, tool_calls)
    hyp = canonical_tokens(hyp_text)
    out = []
    for op, i, j in alignment(gold, hyp):
        if op == "ok":
            out.append(hyp[j])
        elif op == "sub":
            out.append(gold[i] if categories[i] in patch else hyp[j])
        elif op == "del":                                   # the ASR missed a gold token
            if categories[i] in patch:
                out.append(gold[i])
        elif "P3" not in patch:                             # "ins": an extra ASR token counts as P3
            out.append(hyp[j])
    return " ".join(out)


def error_shares(records: dict, rows) -> dict:
    """How many gold tokens of each category the ASR got wrong (substituted or missed) over the request clips."""
    totals = {c: [0, 0] for c in ("P1", "P2", "P3")}
    inserted = 0
    for row in rows:
        record = records[row["id"]]
        gold, categories = gold_categories(record["audio_text"], record["label"]["tool_calls"])
        hyp = canonical_tokens(request_text(row))
        for op, i, j in alignment(gold, hyp):
            if i is not None:
                totals[categories[i]][0] += 1
                totals[categories[i]][1] += op != "ok"
            else:
                inserted += 1
    return {**{c: {"gold_tokens": n, "wrong": w} for c, (n, w) in totals.items()}, "inserted": inserted}


def request_text(row: dict) -> str:
    return next(c["text"] for c in row["clips"] if c.get("turn_index") is None)


def build(recognition: Path, out_dir: Path, data_root=None) -> dict:
    records = load_gold_records(data_root) if data_root else load_gold_records()
    rows = read_jsonl(recognition)
    out_dir = Path(out_dir)
    for name, patch in VARIANTS.items():
        write_jsonl(out_dir / f"patched_{name}.jsonl", [
            {"id": r["id"], "kind": "request", "turn_index": None,
             "text": patch_text(records[r["id"]]["audio_text"], records[r["id"]]["label"]["tool_calls"], request_text(r), patch)}
            for r in rows])
    stats = error_shares(records, rows)
    write_json(out_dir / "patch_stats.json", stats)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recognition", type=Path, required=True, help="asr/recognized.jsonl of a verified recognition run")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("choose a new or empty --out-dir")
    stats = build(args.recognition, args.out_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
