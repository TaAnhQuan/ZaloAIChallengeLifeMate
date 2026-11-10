"""Parser ceiling and false fixes on GOLD text only (no ASR involved): how many numeric/time arguments of the training
requests can the number parser derive from the human transcript, and does the module ever change a value the baseline
reading already had right? Train requests only; gold is used to score, never to infer.
  python -m training_code.asr_round2.parser_gold_check --ids-file .runtime/asr-finetune/data/train.jsonl --output reports/asr/round2/parser_gold_check.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.argument_recoverability import number_study, numeric_targets, pct  # noqa: E402
from training_code.asr_round2.common import R1_DATA, load_gold_records, read_jsonl  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=R1_DATA / "train.jsonl", help="manifest whose request clips are checked")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    records = load_gold_records()
    rows = [{"id": r["id"], "ref": r["text"], "hyp": r["text"]} for r in read_jsonl(args.manifest) if r["kind"] == "request"]
    all_targets = sum(len(numeric_targets(records[r["id"]]["label"]["tool_calls"])) for r in rows)
    study = number_study(rows, records)
    n = study["all"]
    lines = ["# Number/time parser on gold text (no ASR)", "", f"- request clips checked: {len(rows)}",
             f"- numeric or time arguments in the gold calls: {all_targets}",
             f"- derivable from the gold transcript by the parser (the ceiling): {pct(n['targets'], all_targets)}", "",
             "| Kind | Targets | Baseline reader top-1 | Module top-1 | False fixes (baseline right, module changed it) |",
             "|---|---:|---:|---:|---:|"]
    for label, c in [("all", n)] + sorted(study["by_kind"].items()):
        lines.append(f"| {label} | {c['targets']} | {pct(c['base_top'], c['targets'])} | {pct(c['mod_top'], c['targets'])} | "
                     f"{pct(c['false_fix_on_gold'], c['base_top_correct_on_gold'])} |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
