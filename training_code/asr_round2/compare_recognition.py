"""Compare two recognition outputs (asr/recognized.jsonl) clip by clip, and score the new one against the gold text.
Train split only (gold text is read for the report, never for inference).
  python -m training_code.asr_round2.compare_recognition --new <recognized.jsonl> --ref <recognized.jsonl> --output <report.md>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.asr_tools.asr_metrics import clip_metrics  # noqa: E402
from training_code.asr_round2.common import load_gold_records, read_jsonl  # noqa: E402


def clip_texts(path) -> dict[tuple, str]:
    out = {}
    for row in read_jsonl(path):
        for clip in row["clips"]:
            out[(row["id"], clip.get("turn_index"))] = clip["text"]
    return out


def gold_text(records, key) -> str:
    sid, turn = key
    return records[sid]["audio_text"] if turn is None else records[sid]["history"][turn]["audio_text"]


def compare(new: dict, ref: dict, records) -> dict:
    if set(new) != set(ref):
        raise ValueError(f"the two outputs cover different clips ({len(set(new) ^ set(ref))} differ)")
    different = [k for k in sorted(new, key=lambda k: (k[0], -1 if k[1] is None else k[1])) if new[k] != ref[k]]
    totals = {"raw_edits": 0, "raw_words": 0, "norm_edits": 0, "norm_words": 0}
    for key, text in new.items():
        m = clip_metrics(gold_text(records, key), text)
        for name in totals:
            totals[name] += m[name]
    return {"clips": len(new), "identical": len(new) - len(different), "different": different,
            "raw_wer": totals["raw_edits"] / totals["raw_words"], "norm_wer": totals["norm_edits"] / totals["norm_words"],
            **totals}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-raw-wer", type=float, default=None, help="percent; exit 2 if the raw WER differs by > 0.06")
    args = parser.parse_args(argv)
    new, ref, records = clip_texts(args.new), clip_texts(args.ref), load_gold_records()
    result = compare(new, ref, records)
    lines = ["# Recognition parity", "", f"- new: `{args.new}`", f"- reference: `{args.ref}`", "",
             f"- clips {result['clips']}: identical **{result['identical']}**, different **{len(result['different'])}**",
             f"- raw WER of the new output {100 * result['raw_wer']:.2f}% ({result['raw_edits']}/{result['raw_words']}), "
             f"normalized {100 * result['norm_wer']:.2f}%"]
    if result["different"]:
        lines += ["", "| Clip | Reference | New |", "|---|---|---|"]
        for key in result["different"][:30]:
            lines.append(f"| {key[0]} {key[1]} | {ref[key]} | {new[key]} |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    if args.expect_raw_wer is not None:
        ok = abs(100 * result["raw_wer"] - args.expect_raw_wer) <= 0.06
        print(f"WER CHECK {'OK' if ok else 'MISMATCH'}: {100 * result['raw_wer']:.2f}% vs expected {args.expect_raw_wer:.2f}%")
        return 0 if ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
